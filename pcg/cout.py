"""Coût des réseaux : taille, calcul, mémoire, temps d'inférence.   Usage : python -m pcg.cout

Mesure, pour TC-ResNet8 et les trois réseaux de comparaison, une fenêtre de 2,5 s (entrée 13 x 75) :
  - paramètres, taille du fichier de poids, taille théorique en fp32 et en int8 ;
  - MACs (pcg.modele.compter) et FLOPs (= 2 x MACs), recoupés avec torch.utils.flop_counter ;
  - mémoire d'activations : plus grand couple (entrée + sortie) d'une couche, en nombre de valeurs ;
  - temps d'inférence sur le CPU de cette machine (un seul thread, lot de 1) ;
  - temps du prétraitement (MFCC d'une fenêtre, filtrage d'un enregistrement), à comparer à celui du réseau.
Écrit results/cout_modeles.csv et results/figures/6_cout_deploiement.png.

Limite : le temps mesuré est celui d'un PC, pas d'une carte. Il sert à comparer les réseaux entre eux, pas à prédire la latence
sur microcontrôleur (colonne `ms_estime_m4` : estimation à partir des MACs, voir CYCLES_PAR_MAC).
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from .donnees import RACINE
from .mfcc import DUREE, FS, mfcc, pretraiter
from .modele import RESEAUX_BASE, compter

SORTIE = RACINE / "results" / "cout_modeles.csv"
ESSAIS, CHAUFFE = 500, 50
FREQ_M4_MHZ, CYCLES_PAR_MAC = 80, 4  # hypothèse grossière : Cortex-M4 à 80 MHz, ~4 cycles par MAC en int8 sans bibliothèque optimisée


def activations(modele):
    """Plus grand (entrée + sortie) d'une couche de calcul, en nombre de valeurs. Ne compte pas la durée de vie du raccourci
    résiduel : c'est un ordre de grandeur de la RAM d'activations, pas une valeur exacte."""
    tailles = []

    def hook(m, entree, sortie):
        s = sortie[0] if isinstance(sortie, tuple) else sortie
        tailles.append(entree[0].numel() + s.numel())

    hooks = [m.register_forward_hook(hook) for m in modele.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.LSTM, nn.Linear))]
    with torch.no_grad():
        modele.eval()(torch.zeros(1, 13, 75))
    for h in hooks:
        h.remove()
    return max(tailles)


def flops_torch(modele):
    """FLOPs comptés par PyTorch (convolutions et produits matriciels). Peut ignorer la LSTM : voir la colonne `flops_lstm_ignoree`."""
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        modele.eval()(torch.zeros(1, 13, 75))
    return fc.get_total_flops()


def chronometrer(f, essais=ESSAIS, chauffe=CHAUFFE):
    """(médiane, 95e centile) du temps de f() en millisecondes."""
    for _ in range(chauffe):
        f()
    t = []
    for _ in range(essais):
        d = time.perf_counter()
        f()
        t.append((time.perf_counter() - d) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


def mesurer():
    torch.set_num_threads(1)
    x = torch.randn(1, 13, 75)
    lignes = []
    for nom, cls in RESEAUX_BASE.items():
        m = cls().eval()
        params, macs = compter(m)
        flops = flops_torch(m)
        a = activations(m)
        with torch.no_grad():
            med, p95 = chronometrer(lambda: m(x))
        # fichier de poids : le modèle livré pour TC-ResNet8, un pli de comparaison pour les autres (contient aussi mu, sd, BatchNorm)
        fichier = next(iter((RACINE / "models").glob("meilleur_modele.pt" if nom == "tcresnet8" else f"comparaison/{nom}_lodo_a_g10.pt")), None)
        lot = torch.randn(64, 13, 75)
        with torch.no_grad():
            ms_lot = chronometrer(lambda: m(lot), essais=100, chauffe=10)[0] / 64  # lot de 64 : le surcoût de Python est partagé
        lignes.append(dict(
            modele=nom, params=params, ko_fp32=params * 4 / 1024, ko_int8=params / 1024,
            ko_fichier_pt=round(fichier.stat().st_size / 1024, 1) if fichier else float("nan"),
            m_macs=macs / 1e6, m_flops=2 * macs / 1e6, m_flops_torch=flops / 1e6,
            flops_lstm_ignoree=bool(nom == "deng"), ko_activations_int8=a / 1024,
            ms_cpu_med=med, ms_cpu_p95=p95, ms_cpu_par_fenetre_lot64=ms_lot,
            ms_estime_m4=macs * CYCLES_PAR_MAC / (FREQ_M4_MHZ * 1e3)))
    d = pd.DataFrame(lignes)

    # prétraitement : MFCC d'une fenêtre, et filtrage d'un enregistrement de 20 s à 2000 Hz (tel qu'il est dans la base)
    fenetre = np.random.randn(int(DUREE * FS))
    brut = np.random.randn(20 * 2000)
    mfcc_ms = chronometrer(lambda: mfcc(fenetre))[0]
    filtre_ms = chronometrer(lambda: pretraiter(brut), essais=50, chauffe=5)[0]
    d["ms_mfcc_fenetre"], d["ms_pretraitement_20s"] = mfcc_ms, filtre_ms
    d["part_mfcc_pct"] = 100 * mfcc_ms / (mfcc_ms + d.ms_cpu_med)

    # précision, pour rapprocher coût et qualité
    r = pd.read_csv(RACINE / "results" / "resultats.csv")
    r["modele"] = r["modele"].fillna("tcresnet8")
    for proto in ("lodo", "strat"):
        d[f"macc_{proto}"] = d.modele.map(r[r.protocole == proto].groupby("modele").macc_test.mean())
    d["macc_lodo_par_m_macs"] = d.macc_lodo / d.m_macs
    d.to_csv(SORTIE, index=False)
    return d


def figure(d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .figures import COULEURS, NOMS, enregistrer, hasard

    axes_def = [("m_macs", "Calcul (M MACs par fenêtre)"), ("ko_int8", "Taille des poids en int8 (Ko)"),
                ("ms_cpu_par_fenetre_lot64", "CPU 1 thread, ms/fenêtre (lot de 64)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (col, titre) in zip(axes, axes_def):
        for k in NOMS:
            ligne = d[d.modele == k].iloc[0]
            ax.scatter(ligne[col], ligne.macc_lodo, s=90, color=COULEURS[k], edgecolor="white", zorder=3)
            dessous = k == "deng"  # Deng et Noman sont presque au même endroit : une étiquette dessous, l'autre dessus
            ax.annotate(NOMS[k].split(" (")[0], (ligne[col], ligne.macc_lodo), textcoords="offset points",
                        xytext=(6, -13 if dessous else 5), fontsize=8.5)
        ax.set_xlabel(titre + " : moins = mieux")
        ax.set_xlim(0, d[col].max() * 1.3)
        hasard(ax)
    axes[0].set_ylabel("MAcc en LODO : plus = mieux")
    axes[0].set_ylim(0.48, 0.7)
    enregistrer(fig, "6_cout_deploiement")


if __name__ == "__main__":
    d = mesurer()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(d.round(3).T)
    figure(d)
    print(f"\nécrit : {SORTIE}")
