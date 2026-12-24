"""Figure 17 : synthèse des techniques de compression.   Usage : python -m pcg.figure_compression

Lit les CSV de results/ (aucune donnée PhysioNet nécessaire) et écrit results/figures/17_compression_synthese.png :
  A. MAcc en LODO selon la taille des poids. TC-ResNet6 et TC-ResNet4 distillé se comparent à la première série (0,642),
     toutes les autres configurations à la seconde (0,634), celle des poids sauvegardés.
  B. Taille des poids compressés par zlib.   C. MACs par fenêtre.
"""
import matplotlib.pyplot as plt
import pandas as pd

from .donnees import RACINE
from .figures import enregistrer

R = RACINE / "results"
CONFIGS = [("fp32", "fp32"), ("int8", "int8"), ("l1_50+int8", "L1 50 % + int8"), ("l1_70+int8", "L1 70 % + int8"),
           ("mixte_11ko", "mixte 11 Ko"), ("l1_50+mixte_11ko", "L1 50 % + mixte"),
           ("struct_30+int8", "filtres 30 % + int8"), ("struct_50+int8", "filtres 50 % + int8")]


def virgule(x, n):
    return f"{x:.{n}f}".replace(".", ",")


def points():
    """(nom, Ko, MAcc, couleur, marqueur, décalage du texte) de chaque configuration, et les deux références."""
    q = pd.read_csv(R / "optimisation_quantification.csv")
    prof = pd.read_csv(R / "profondeur_resultats.csv").set_index("modele").macc
    ko = pd.read_csv(R / "profondeur_cout.csv").set_index("modele").ko_int8
    dist = pd.read_csv(R / "distillation_resultats.csv").set_index("eleve").macc_dist
    d = pd.read_csv(R / "optimisation_decision.csv").groupby("normalisation").macc_anticipe.mean()
    int8 = pd.read_csv(R / "quantification.csv").int8_poids_activations.mean()
    fp32, m11, m9 = q[q.config == "fp32"], q[q.budget_ko == 11], q[q.budget_ko == 9]
    ko8 = q[(q.config == "uniforme") & (q.bits_moyens == 8)].ko.mean()
    pts = [("TC-ResNet8 fp32", fp32.ko.mean(), fp32.macc.mean(), "#8d8d8d", "s", (0, -16)),
           ("TC-ResNet8 int8", ko8, int8, "#1f5fbf", "o", (9, 3)),
           ("mixte, 3 bits", m11.ko.mean(), m11.macc.mean(), "#1f5fbf", "D", (9, -10)),
           ("mixte, 2,4 bits", m9.ko.mean(), m9.macc.mean(), "#1f5fbf", "d", (9, -4)),
           ("TC-ResNet6 int8", ko["tcresnet6"], prof["tcresnet6"], "#2a9d8f", "^", (0, 9)),
           ("TC-ResNet4\ndistillé int8", ko["tcresnet4"], dist["tcresnet4"], "#e08a1e", "*", (-6, -28)),
           ("décision anticipée (complète)", ko8, d["complète"], "#8e44ad", "v", (9, -4)),
           ("décision anticipée (causale)", ko8, d["causale"], "#c0392b", "v", (9, -4))]
    return pts, prof["tcresnet8"], fp32.macc.mean()


def figure():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw=dict(width_ratios=(2.1, 1, 0.8)))
    pts, serie1, serie2 = points()
    a.axhline(serie1, color="#2a9d8f", ls=":", lw=1.3, label=f"1re série ({virgule(serie1, 3)}) : référence de TC-ResNet6 et TC-ResNet4")
    a.axhline(serie2, color="#555", ls="--", lw=1.1, label=f"2e série ({virgule(serie2, 3)}) : référence des autres points")
    for nom, ko, macc, coul, marque, dec in pts:
        a.scatter(ko, macc, s=150 if marque == "*" else 70, color=coul, marker=marque, edgecolor="black", lw=0.8, zorder=3)
        a.annotate(nom, (ko, macc), dec, textcoords="offset points", fontsize=8.5, ha="center" if dec[0] == 0 else "left")
    a.set_xscale("log")
    a.minorticks_off()
    a.set_xticks([4, 8, 12, 25, 50, 100], ["4", "8", "12", "25", "50", "100"])
    a.set_xlim(3.2, 150)
    a.set_ylim(0.58, 0.655)
    a.set_yticks([0.58, 0.60, 0.62, 0.64], ["0,58", "0,60", "0,62", "0,64"])
    a.set_xlabel("taille des poids (Ko, échelle log)")
    a.set_ylabel("MAcc en LODO (18 exécutions)")
    a.set_title("A. Taille et précision", fontsize=10.5, fontweight="bold")
    a.legend(frameon=False, fontsize=8, loc="lower left")

    p = pd.read_csv(R / "compression_profil.csv").groupby("config")[["ko_zlib", "macs"]].mean().loc[[k for k, _ in CONFIGS]]
    y = range(len(CONFIGS))
    for ax, val, coul, n, titre in ((b, p.ko_zlib, "#1f5fbf", 1, "B. Taille compressée (Ko, zlib)"),
                                    (c, p.macs / 1e6, "#e08a1e", 2, "C. Calcul (M de MACs)")):
        ax.barh(y, val, color=coul, height=0.62)
        for i, v in enumerate(val):
            ax.text(v + val.max() * 0.02, i, virgule(v, n), va="center", fontsize=8.5)
        ax.set_xlim(0, val.max() * 1.2)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(titre, fontsize=10.5, fontweight="bold")
    b.set_yticks(y, [n for _, n in CONFIGS], fontsize=8.5)
    c.set_yticks([])
    enregistrer(fig, "17_compression_synthese")


if __name__ == "__main__":
    figure()
