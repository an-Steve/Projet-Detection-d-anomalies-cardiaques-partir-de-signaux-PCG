"""Interface de démonstration Streamlit pour la classification de sons cardiaques (PCG).

Usage :
  streamlit run app.py
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

from pcg.compression import charger_modele_seul, fusionner_bn, quantifier_int8_poids

RACINE = Path(__file__).resolve().parent
MODELE_PT = RACINE / "models" / "meilleur_modele.pt"
EXEMPLE_WAV = RACINE / "exemples" / "exemple_synthetique.wav"

FS = 1000
BANDE = (20, 400)
DUREE = 2.5
N_FFT, PAS_FFT = 128, 32
N_MEL, N_MFCC = 26, 13


def pretraiter(x, fs_orig=2000):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs_orig != FS:
        x = resample_poly(x, FS, fs_orig)
    x = sosfiltfilt(butter(3, BANDE, btype="band", fs=FS, output="sos"), x)
    return (x - x.mean()) / (x.std() + 1e-10)


def decouper(x, duree=DUREE):
    fenetre, pas = int(duree * FS), int(duree * FS / 2)
    if len(x) < fenetre:
        x = np.resize(x, fenetre)
    debuts = list(range(0, len(x) - fenetre + 1, pas))
    if debuts[-1] + fenetre < len(x):
        debuts.append(len(x) - fenetre)
    return np.stack([x[d : d + fenetre] for d in debuts])


def _banc_mel():
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = np.floor((N_FFT + 1) * hz(np.linspace(0, mel(FS / 2), N_MEL + 2)) / FS).astype(int)
    fb = np.zeros((N_MEL, N_FFT // 2 + 1))
    for i in range(N_MEL):
        g, c, d = pts[i], pts[i + 1], pts[i + 2]
        if c > g:
            fb[i, g:c] = (np.arange(g, c) - g) / (c - g)
        if d > c:
            fb[i, c:d] = (d - np.arange(c, d)) / (d - c)
    return fb


FB_MEL = _banc_mel()
FEN_HANN = np.hanning(N_FFT)


def extraire_mfcc(fenetre):
    trames = np.lib.stride_tricks.sliding_window_view(fenetre, N_FFT)[::PAS_FFT]
    spec = np.abs(np.fft.rfft(trames * FEN_HANN)) ** 2
    energie = np.log(np.maximum(spec @ FB_MEL.T, 1e-10))
    return dct(energie, type=2, axis=1, norm="ortho")[:, :N_MFCC].T.astype(np.float32)


def normaliser_enreg(feats):
    c = feats - feats.mean(axis=(0, 2), keepdims=True)
    return c / np.sqrt((c**2).mean(axis=(0, 2), keepdims=True) + 1e-8)


def creer_exemple_synthetique(chemin):
    """Génère un signal PCG synthétique (S1/S2 à ~72 bpm, 2000 Hz, 10 s) pour test technique."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fs, duree = 2000, 10
    t = np.arange(fs * duree) / fs
    sig = 0.015 * np.random.default_rng(0).standard_normal(len(t))
    for k in range(12):
        t_s1 = 0.2 + k * 0.83
        t_s2 = t_s1 + 0.28
        sig += 0.6 * np.exp(-((t - t_s1) / 0.025) ** 2) * np.sin(2 * np.pi * 55 * (t - t_s1))
        sig += 0.4 * np.exp(-((t - t_s2) / 0.020) ** 2) * np.sin(2 * np.pi * 75 * (t - t_s2))
    wavfile.write(chemin, fs, np.int16(np.clip(sig, -1, 1) * 32767))


@st.cache_resource
def charger_modeles():
    modele_fp32, mu, sd, _ = charger_modele_seul(MODELE_PT)
    modele_int8, _ = quantifier_int8_poids(fusionner_bn(modele_fp32))
    return modele_fp32.eval(), modele_int8.eval(), np.asarray(mu, dtype=np.float32), np.asarray(sd, dtype=np.float32)


st.set_page_config(page_title="Dépistage PCG — TC-ResNet8", layout="wide")
st.title("Classification de sons cardiaques (PCG) — TC-ResNet8")
st.caption("Démonstration interactive : prétraitement léger, MFCC (13×75) et comparaison fp32 vs int8 embarqué.")

if not EXEMPLE_WAV.exists():
    creer_exemple_synthetique(EXEMPLE_WAV)

with st.sidebar:
    st.header("Paramètres")
    exemples_dispo = sorted((RACINE / "exemples").glob("*.wav"))
    noms_ex = [p.name for p in exemples_dispo]
    param_ex = st.query_params.get("exemple")
    idx_defaut = noms_ex.index(param_ex) if param_ex in noms_ex else (
        noms_ex.index("physionet_a0001_anormal.wav") if "physionet_a0001_anormal.wav" in noms_ex else 0
    )
    source = st.radio("Source audio (.wav)", ["Exemple du dossier exemples/", "Fichier téléversé"])
    fichier_up = None
    chemin_sel = None
    if source == "Fichier téléversé":
        fichier_up = st.file_uploader("Choisir un enregistrement PCG (.wav)", type=["wav"])
    else:
        nom_sel = st.selectbox("Choisir un fichier dans exemples/", noms_ex, index=idx_defaut)
        chemin_sel = RACINE / "exemples" / nom_sel
    seuil = st.slider("Seuil de décision (anormal si >= seuil)", 0.10, 0.90, 0.50, 0.05)

if source == "Fichier téléversé" and fichier_up is None:
    st.warning("Téléversez un fichier `.wav` dans la barre latérale ou sélectionnez un exemple.")
    st.stop()

contenu = fichier_up.read() if fichier_up is not None else chemin_sel.read_bytes()
st.audio(contenu, format="audio/wav")

fs, x_brut = wavfile.read(io.BytesIO(contenu))
x_filt = pretraiter(x_brut, fs)
fens = decouper(x_filt)
feats = normaliser_enreg(np.stack([extraire_mfcc(f) for f in fens]))

m_fp32, m_int8, mu, sd = charger_modeles()
X_t = torch.from_numpy((feats - mu) / sd).float()

with torch.no_grad():
    t0 = time.perf_counter()
    p_fp32 = torch.sigmoid(m_fp32(X_t)).numpy()
    dt_fp32 = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    p_int8 = torch.sigmoid(m_int8(X_t)).numpy()
    dt_int8 = (time.perf_counter() - t0) * 1000

score_fp32, score_int8 = float(p_fp32.mean()), float(p_int8.mean())
decision = "ANORMAL" if score_int8 >= seuil else "NORMAL"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Décision (int8)", decision)
c2.metric("Probabilité int8", f"{score_int8:.3f}", f"{score_int8 - score_fp32:+.4f} vs fp32")
c3.metric("Probabilité fp32", f"{score_fp32:.3f}", f"{dt_fp32:.1f} ms")
c4.metric("Fenêtres (2,5 s)", f"{len(fens)}", f"int8 : {dt_int8:.1f} ms")

col_g, col_d = st.columns(2)
with col_g:
    st.subheader("Signal PCG filtré (20–400 Hz, 1 000 Hz)")
    pas_aff = max(1, len(x_filt) // 2000)
    st.line_chart(pd.DataFrame({"Amplitude": x_filt[::pas_aff]}), height=230)

with col_d:
    st.subheader("Évolution des probabilités par fenêtre")
    df_p = pd.DataFrame(
        {
            "fp32": p_fp32,
            "int8": p_int8,
            "Moyenne cumulée (int8)": np.cumsum(p_int8) / np.arange(1, len(p_int8) + 1),
        }
    )
    st.line_chart(df_p, height=230)

st.subheader("Carte MFCC normalisée de la 1re fenêtre (13 coefficients × 75 instants)")
st.dataframe(pd.DataFrame(feats[0]).round(2), height=220)

st.divider()
st.caption("Projet Master 2 Ingénierie en Intelligence Artificielle (Université Paris 8) — ANTON NELCON Steve · MOULAI HACENE Rania · LIMACHE Adrien")
