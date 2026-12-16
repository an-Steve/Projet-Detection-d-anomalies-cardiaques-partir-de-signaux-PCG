"""Interface de démonstration Streamlit pour la classification de sons cardiaques (PCG).

Usage :
  streamlit run app.py
"""
import io
import time
from pathlib import Path

import altair as alt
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
FIG_COMP = RACINE / "results" / "figures" / "17_compression_synthese.png"
CSV_PROFIL = RACINE / "results" / "compression_profil.csv"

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
    return (
        modele_fp32.eval(),
        modele_int8.eval(),
        np.asarray(mu, dtype=np.float32),
        np.asarray(sd, dtype=np.float32),
    )


st.set_page_config(page_title="Dépistage PCG — TC-ResNet8", layout="wide")
st.title("Classification de sons cardiaques (PCG) — TC-ResNet8")
st.caption("Démonstration interactive : prétraitement léger, MFCC (13×75), comparaison fp32 vs int8 et synthèse compression/embarqué.")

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
    seuil = st.slider("Seuil de décision (anormal si ≥ seuil)", 0.10, 0.90, 0.50, 0.05)
    st.markdown("---")
    st.markdown(
        "**Modèle livré :** `TC-ResNet8`\n"
        "- Paramètres : `25 056`\n"
        "- Calcul : `0,43 M MACs / fenêtre`\n"
        "- Poids `int8` : `25,7 Ko` (vs `97,9 Ko` fp32)\n"
        "- Pic RAM activations : `1,7 Ko`"
    )

onglet_audio, onglet_comp = st.tabs(["Démonstration Audio (.wav)", "Compression & Embarqué (C99)"])

with onglet_audio:
    if source == "Fichier téléversé" and fichier_up is None:
        st.warning("Téléversez un fichier `.wav` dans la barre latérale ou sélectionnez un exemple.")
    else:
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
        marge = score_int8 - seuil

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Décision (int8)", decision, f"{marge:+.3f} vs seuil {seuil:.2f}")
        c2.metric("Probabilité int8", f"{score_int8:.3f}", f"{score_int8 - score_fp32:+.4f} vs fp32")
        c3.metric("Probabilité fp32", f"{score_fp32:.3f}", f"{dt_fp32:.1f} ms")
        c4.metric("Fenêtres (2,5 s)", f"{len(fens)}", f"int8 : {dt_int8:.1f} ms")

        st.progress(min(max(score_int8, 0.0), 1.0), text=f"Score d'anomalie int8 : {score_int8:.1%} (seuil à {seuil:.0%})")
        st.caption(
            "La quantification int8 (BatchNorm fusionnées, poids 8 bits) réduit la taille des poids d'un facteur ~4 "
            "tout en conservant une probabilité quasi identique à la version float32."
        )

        col_g, col_d = st.columns(2)
        with col_g:
            st.subheader("Signal PCG filtré (20–400 Hz, 1 000 Hz)")
            pas_aff = max(1, len(x_filt) // 2000)
            st.line_chart(pd.DataFrame({"Amplitude": x_filt[::pas_aff]}), height=220)
            st.caption(
                "Le filtre passe-bande 20–400 Hz isole les bruits cardiaques fondamentaux (S1/S2) et les souffles, "
                "tout en éliminant le bruit basse fréquence (< 20 Hz) et haute fréquence (> 400 Hz)."
            )

        with col_d:
            st.subheader("Évolution des probabilités par fenêtre")
            df_p = pd.DataFrame(
                {
                    "fp32": p_fp32,
                    "int8": p_int8,
                    "Moyenne cumulée (int8)": np.cumsum(p_int8) / np.arange(1, len(p_int8) + 1),
                }
            )
            st.line_chart(df_p, height=220)
            st.caption(
                "Chaque point correspond à une fenêtre de 2,5 s (recouvrement 50 %). La moyenne cumulée montre "
                "comment la décision converge au fil du signal (principe de la décision anticipée)."
            )

        st.subheader("Carte MFCC normalisée de la 1re fenêtre (13 coefficients × 75 instants)")
        mfcc0 = feats[0]
        df_hm = pd.DataFrame(
            [(c, t, float(mfcc0[c, t])) for c in range(mfcc0.shape[0]) for t in range(mfcc0.shape[1])],
            columns=["Coefficient MFCC", "Trame temporelle", "Valeur"],
        )
        chart_mfcc = (
            alt.Chart(df_hm)
            .mark_rect()
            .encode(
                x=alt.X("Trame temporelle:O", axis=alt.Axis(values=[0, 15, 30, 45, 60, 74])),
                y=alt.Y("Coefficient MFCC:O", sort="ascending"),
                color=alt.Color("Valeur:Q", scale=alt.Scale(scheme="redblue", domainMid=0)),
                tooltip=["Coefficient MFCC", "Trame temporelle", alt.Tooltip("Valeur:Q", format=".2f")],
            )
            .properties(height=230)
        )
        st.altair_chart(chart_mfcc, use_container_width=True)
        st.caption(
            "Les 13 coefficients cepstraux (MFCC) résument le spectre acoustique de la fenêtre de 2,5 s "
            "et servent de canaux d'entrée aux convolutions temporelles 1D de TC-ResNet8."
        )
        with st.expander("Voir les valeurs numériques MFCC"):
            st.dataframe(pd.DataFrame(mfcc0).round(2), height=200)

with onglet_comp:
    st.subheader("Comparatif des techniques de compression et adéquation embarquée")
    if FIG_COMP.exists():
        st.image(str(FIG_COMP), caption="A. Compromis taille/précision en LODO — B. Combinaisons élagage (torch.nn.utils.prune) + quantification")
    st.markdown(
        """
- **Meilleur résultat sans perte (`PTQ uniforme int8`)** : **0,636** de MAcc LODO (`+0,002` vs `fp32`), poids+échelles **25,7 Ko**, pic d'activations **1,7 Ko**.
- **Meilleur compromis global (`TC-ResNet6`)** : **0,641** de MAcc LODO, **10,5 Ko** en `int8` (`-57 %` de paramètres) et **0,29 M MACs** (`-33 %` de calcul).
- **Taille minimale (`TC-ResNet4 distillé` / `Mixte 3 bits`)** : **3,9 Ko** (`0,635` de MAcc, `p = 0,094`) ou **10,7 Ko** sans réentraînement (`0,632`).
- **Élagage + `int8` (`pcg/compression.py`)** : `L1 70 % + int8` réduit la taille compressée `zlib` à **12,8 Ko** (`-48,5 %` vs `int8`).
- **Déploiement C99 autonome (`embarque/`)** : `24 645` octets de poids `int8` + `1 648` octets d'échelles/biais en Flash, 4 tampons statiques sans `malloc`.
        """
    )
    if CSV_PROFIL.exists():
        df_prof = pd.read_csv(CSV_PROFIL).groupby("config", sort=False)[["parcimonie", "macs", "ko_brut", "ko_zlib", "mse_logits_synth"]].mean().round(4)
        st.dataframe(df_prof, use_container_width=True)

st.divider()
st.caption("Projet Master 2 Ingénierie en Intelligence Artificielle (Université Paris 8) — ANTON NELCON Steve · MOULAI HACENE Rania · LIMACHE Adrien")
