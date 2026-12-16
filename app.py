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
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt, welch

from pcg.compression import charger_modele_seul, fusionner_bn, quantifier_int8_poids

RACINE = Path(__file__).resolve().parent
MODELE_PT = RACINE / "models" / "meilleur_modele.pt"
EXEMPLE_WAV = RACINE / "exemples" / "exemple_synthetique.wav"
FIG_COMP = RACINE / "results" / "figures" / "17_compression_synthese.png"
CSV_PROFIL = RACINE / "results" / "compression_profil.csv"

DESCRIPTIONS_AUDIO = {
    "exemple_synthetique.wav": "Signal synthétique de test (10,0 s, ~72 bpm) : battements réguliers et très nets (« boum-ta » S1/S2) sur un léger souffle de fond uniforme.",
    "physionet_a0001_anormal.wav": "Enregistrement réel PhysioNet — base a (35,7 s, ~61 bpm, anormal) : battements S1/S2 sourds accompagnés de bruits parasites/frottements et d'un léger souffle entre les battements.",
    "physionet_a0002_anormal.wav": "Enregistrement réel PhysioNet — base a (20,8 s, ~78 bpm, anormal) : souffle cardiaque nettement audible (composante moyenne/haute fréquence marquée) se superposant aux battements S1/S2.",
    "physionet_a0006_anormal.wav": "Enregistrement réel PhysioNet — base a (20,8 s, ~79 bpm, anormal) : battements graves S1/S2 avec variations d'amplitude et bruits additionnels de basse fréquence entre les cycles.",
    "physionet_a0007_normal.wav": "Enregistrement réel PhysioNet — base a (35,7 s, ~61 bpm, normal) : rythme cardiaque régulier avec deux bruits S1/S2 (« boum-ta ») bien distincts et des silences propres entre les battements.",
    "physionet_a0014_anormal.wav": "Enregistrement réel PhysioNet — base a (35,7 s, ~55 bpm, anormal) : rythme lent avec bruits cardiaques étouffés et souffle prolongé entre S1 et S2.",
    "physionet_a0016_normal.wav": "Enregistrement réel PhysioNet — base a (30,8 s, ~61 bpm, normal) : battements S1/S2 réguliers et bien marqués, sans souffle pathologique audible.",
    "physionet_a0025_normal.wav": "Enregistrement réel PhysioNet — base a (31,1 s, ~63 bpm, normal) : rythme calme et régulier, bruits graves S1/S2 nets avec très peu de bruit de fond.",
    "physionet_b0002_normal.wav": "Enregistrement réel PhysioNet — base b (8,0 s, ~71 bpm, normal) : court extrait clinique au rythme régulier, bruits S1/S2 (« boum-ta ») clairs et bien séparés.",
    "physionet_c0001_anormal.wav": "Enregistrement réel PhysioNet — base c (22,7 s, anormal) : battements rapides/irréguliers avec bruits graves marqués entre les cycles cardiaques.",
    "physionet_d0001_normal.wav": "Enregistrement réel PhysioNet — base d (6,6 s, ~51 bpm, normal) : court extrait au rythme lent et régulier, bruits S1/S2 doux et distincts.",
}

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


def _wav_normalise(x_brut, fs):
    """Normalise l'amplitude pour une écoute confortable sans modifier le signal analysé."""
    x = np.asarray(x_brut, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x - x.mean()
    pic = np.max(np.abs(x))
    if pic > 0:
        x = 0.85 * x / pic
    buf = io.BytesIO()
    wavfile.write(buf, fs, np.int16(np.clip(x, -1.0, 1.0) * 32767))
    return buf.getvalue()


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


def afficher_pied_de_page(compact=False):
    """Affiche le bandeau de pied de page avec les auteurs et les liens du projet."""
    if not compact:
        st.divider()
    pad = "12px 16px" if compact else "16px 20px"
    m_top = "14px" if compact else "8px"
    st.markdown(
        f"""
        <div style="
            background: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 12px;
            padding: {pad};
            text-align: center;
            margin-top: {m_top};
            animation: fadeUp 0.5s ease-out both;
        ">
            <div style="font-size: 0.95rem; font-weight: 600; color: var(--text-color); margin-bottom: 8px;">
                Projet Master 2 Ingénierie en Intelligence Artificielle · Université Paris 8
            </div>
            <div style="display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px;">
                <span style="padding: 4px 12px; border-radius: 999px; border: 1px solid rgba(128, 128, 128, 0.3); font-size: 0.85rem; color: var(--text-color);">ANTON NELCON Steve</span>
                <span style="padding: 4px 12px; border-radius: 999px; border: 1px solid rgba(128, 128, 128, 0.3); font-size: 0.85rem; color: var(--text-color);">MOULAI HACENE Rania</span>
                <span style="padding: 4px 12px; border-radius: 999px; border: 1px solid rgba(128, 128, 128, 0.3); font-size: 0.85rem; color: var(--text-color);">LIMACHE Adrien</span>
            </div>
            <div style="display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; font-size: 0.85rem;">
                <a href="https://physionet.org/content/challenge-2016/1.0.0/" target="_blank" rel="noopener noreferrer" style="color: var(--primary-color); text-decoration: none; padding: 4px 12px; border-radius: 8px; border: 1px solid rgba(128, 128, 128, 0.25);">Base PhysioNet 2016 ↗</a>
                <a href="https://github.com/an-Steve/Projet-Detection-d-anomalies-cardiaques-partir-de-signaux-PCG" target="_blank" rel="noopener noreferrer" style="color: var(--primary-color); text-decoration: none; padding: 4px 12px; border-radius: 8px; border: 1px solid rgba(128, 128, 128, 0.25);">Dépôt GitHub ↗</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="Dépistage PCG — TC-ResNet8", layout="wide")
st.markdown(
    """
    <style>
    [data-testid='stToolbar'] {display: none;}
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseDot {
        0%, 100% { transform: scale(1); opacity: 0.9; }
        50% { transform: scale(1.25); opacity: 0.45; }
    }
    @keyframes ecgFlow {
        0% { stroke-dashoffset: 620; }
        100% { stroke-dashoffset: 0; }
    }
    [data-testid="stMetric"], [data-testid="stAlert"] {
        animation: fadeUp 0.45s ease-out both;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    }
    .pcg-pulse-line {
        stroke-dasharray: 240;
        animation: ecgFlow 2.6s linear infinite;
    }
    .pcg-hero-line {
        stroke-dasharray: 620;
        animation: ecgFlow 3.2s linear infinite;
    }
    .pcg-dot {
        transform-origin: center;
        animation: pulseDot 1.4s ease-in-out infinite;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "demarre" not in st.session_state:
    st.session_state["demarre"] = bool(st.query_params.get("exemple"))

if not st.session_state["demarre"]:
    st.markdown(
        """
        <style>
        [data-testid='stSidebar'] {display: none;}
        .main .block-container, [data-testid="stMainBlockContainer"] {
            padding-top: 1.2rem !important;
            padding-bottom: 1rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div style="text-align: center; padding: 4px 16px 6px 16px; animation: fadeUp 0.55s ease-out both;">
            <h1 style="font-size: 2.25rem; margin: 0 0 6px 0; color: var(--text-color);">
                Classification de sons cardiaques (PCG) — TC-ResNet8
            </h1>
            <p style="font-size: 1rem; opacity: 0.82; max-width: 700px; margin: 0 auto 14px auto;">
                Dépistage automatique Normal / Anormal · Base PhysioNet 2016 · Comparaison fp32 vs int8 &amp; Embarqué C99
            </p>
            <svg viewBox="0 0 600 110" style="width: 100%; max-width: 620px; height: 84px; display: block; margin: 0 auto 12px auto;" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <path class="pcg-hero-line"
                      d="M10 60 H240 L258 42 L274 78 L294 14 L314 96 L332 52 L350 64 H588"
                      stroke="#e63946" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
                <circle class="pcg-dot" cx="588" cy="64" r="5" fill="#e63946"/>
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, col_btn, _ = st.columns([2, 1.5, 2])
    with col_btn:
        if st.button("Accéder au démonstrateur →", type="primary", use_container_width=True):
            st.session_state["demarre"] = True
            st.rerun()
    afficher_pied_de_page(compact=True)
    st.stop()
st.markdown(
    """
    <div style="display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 2px;">
        <svg width="72" height="32" viewBox="0 0 120 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
            <path class="pcg-pulse-line" d="M2 22 H28 L36 14 L44 30 L54 4 L64 36 L72 20 L80 24 H118"
                  stroke="#e63946" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
            <circle class="pcg-dot" cx="114" cy="24" r="3.5" fill="#e63946"/>
        </svg>
        <h1 style="margin: 0; padding: 0; font-size: 2.1rem; line-height: 1.2;">Classification de sons cardiaques (PCG) — TC-ResNet8</h1>
        <svg width="72" height="32" viewBox="0 0 120 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
            <path class="pcg-pulse-line" d="M2 22 H28 L36 14 L44 30 L54 4 L64 36 L72 20 L80 24 H118"
                  stroke="#e63946" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
            <circle class="pcg-dot" cx="114" cy="24" r="3.5" fill="#e63946"/>
        </svg>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Démonstration interactive : prétraitement léger, MFCC (13×75), comparaison fp32 vs int8 et synthèse compression/embarqué.")

if not EXEMPLE_WAV.exists():
    creer_exemple_synthetique(EXEMPLE_WAV)

with st.sidebar:
    if st.button("← Page d'accueil", use_container_width=True):
        st.session_state["demarre"] = False
        st.rerun()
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
    with st.container(border=True):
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
        fs, x_brut = wavfile.read(io.BytesIO(contenu))
        st.audio(_wav_normalise(x_brut, fs), format="audio/wav")

        duree_s = len(x_brut) / fs
        if chemin_sel is not None and chemin_sel.name in DESCRIPTIONS_AUDIO:
            st.caption(f"🎧 **Ce que l'on entend :** {DESCRIPTIONS_AUDIO[chemin_sel.name]}")
        else:
            st.caption(
                f"🎧 **Ce que l'on entend :** enregistrement PCG ({duree_s:.1f} s, {fs} Hz) — "
                "écoutez la régularité des deux bruits S1/S2 (« boum-ta ») et l'éventuelle présence d'un souffle."
            )
        st.warning(
            "Note d'écoute : les bruits cardiaques se situent principalement entre 20 et 150 Hz (basses fréquences) ; "
            "ils s'entendent beaucoup mieux avec un casque ou des écouteurs que sur de petits haut-parleurs d'ordinateur portable."
        )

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

        if decision == "ANORMAL":
            st.error(f"**Verdict : ANORMAL** — Probabilité int8 de `{score_int8:.1%}` (supérieure ou égale au seuil de `{seuil:.0%}`).")
        else:
            st.success(f"**Verdict : NORMAL** — Probabilité int8 de `{score_int8:.1%}` (inférieure au seuil de `{seuil:.0%}`).")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Décision (int8)",
            decision,
            f"{marge:+.3f} vs seuil {seuil:.2f}",
            help="Verdict final du modèle quantifié int8 : ANORMAL si la probabilité moyenne est ≥ au seuil choisi, sinon NORMAL. L'écart au seuil est affiché dessous.",
            border=True,
        )
        c2.metric(
            "Probabilité int8",
            f"{score_int8:.3f}",
            f"{score_int8 - score_fp32:+.4f} vs fp32",
            help="Probabilité moyenne d'anomalie (de 0 à 1) calculée par le modèle compressé en 8 bits (int8), comparée à la version de référence fp32.",
            border=True,
        )
        c3.metric(
            "Probabilité fp32",
            f"{score_fp32:.3f}",
            f"{dt_fp32:.1f} ms",
            help="Probabilité moyenne d'anomalie (de 0 à 1) calculée par le modèle complet en 32 bits (fp32), avec son temps d'inférence.",
            border=True,
        )
        c4.metric(
            "Fenêtres (2,5 s)",
            f"{len(fens)}",
            f"int8 : {dt_int8:.1f} ms",
            help="Nombre de segments de 2,5 s découpés dans l'audio (recouvrement de 50 %, soit un pas de 1,25 s) et temps d'inférence total en int8.",
            border=True,
        )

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

        col_spec, col_env = st.columns(2)
        with col_spec:
            st.subheader("Spectre en fréquence (20–400 Hz)")
            freqs_w, psd_w = welch(x_filt, fs=FS, nperseg=min(512, len(x_filt)))
            masque_f = (freqs_w >= 20) & (freqs_w <= 400)
            psd_rel = psd_w[masque_f] / (psd_w[masque_f].max() + 1e-12)
            df_spec = pd.DataFrame({"Fréquence (Hz)": freqs_w[masque_f], "Énergie relative": psd_rel})
            chart_spec = (
                alt.Chart(df_spec)
                .mark_area(line={"color": "#1f77b4"}, color="#1f77b4", opacity=0.25)
                .encode(
                    x=alt.X("Fréquence (Hz):Q", scale=alt.Scale(domain=[20, 400])),
                    y=alt.Y("Énergie relative:Q", scale=alt.Scale(domain=[0, 1.05])),
                    tooltip=[alt.Tooltip("Fréquence (Hz):Q", format=".0f"), alt.Tooltip("Énergie relative:Q", format=".2f")],
                )
                .properties(height=220)
            )
            st.altair_chart(chart_spec, use_container_width=True)
            st.caption(
                "Les bruits normaux S1/S2 concentrent leur énergie entre 20 et 150 Hz ; "
                "un souffle ou bruit parasite ajoute de l'énergie au-delà de 150 Hz."
            )

        with col_env:
            st.subheader("Enveloppe des battements (10 premières s)")
            n_env = min(len(x_filt), 10 * FS)
            env = np.abs(hilbert(x_filt[:n_env]))
            env = np.convolve(env, np.ones(50) / 50, mode="same")
            pas_env = max(1, n_env // 1000)
            t_env = np.arange(0, n_env, pas_env) / FS
            df_env = pd.DataFrame({"Temps (s)": t_env, "Enveloppe": env[::pas_env]})
            chart_env = (
                alt.Chart(df_env)
                .mark_line(color="#d62728")
                .encode(
                    x=alt.X("Temps (s):Q"),
                    y=alt.Y("Enveloppe:Q"),
                    tooltip=[alt.Tooltip("Temps (s):Q", format=".2f"), alt.Tooltip("Enveloppe:Q", format=".2f")],
                )
                .properties(height=220)
            )
            st.altair_chart(chart_env, use_container_width=True)
            st.caption(
                "L'enveloppe lissée met en évidence la régularité des pics S1/S2 (« boum-ta ») "
                "et l'éventuelle activité acoustique entre deux battements."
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

afficher_pied_de_page()
