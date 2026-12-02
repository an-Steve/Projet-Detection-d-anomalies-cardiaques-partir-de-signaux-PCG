"""Effet des poids d'équilibrage sur le modèle livré (train = bases b à f).   Usage : python -m pcg.equilibrage

Dans pcg/train.py, chaque enregistrement pèse 1 / (enregistrements de son groupe), le groupe étant (base, classe) et pesant 1 au total.
Ce script en tire, par base : le nombre de normaux et d'anormaux, le poids d'un enregistrement de chaque classe, et la part des anormaux
dans les données contre sa part dans la perte. Écrit results/equilibrage.csv et results/figures/11_equilibrage.png.
"""
import matplotlib.pyplot as plt
import pandas as pd

from .donnees import RACINE, lire

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def calculer():
    df = lire()
    df = df[df.base != "a"]  # la base a sert de validation pour le modèle livré
    n = df.groupby(["base", "label"]).size().unstack().rename(columns={-1: "normaux", 1: "anormaux"})
    n.loc["total b-f"] = n.sum()
    n["poids_normal"], n["poids_anormal"] = 1 / n.normaux, 1 / n.anormaux          # poids d'un enregistrement, groupe = 1
    n.loc["total b-f", ["poids_normal", "poids_anormal"]] = [None, None]
    n["rapport_anormal_normal"] = n.normaux / n.anormaux                             # poids d'un anormal / poids d'un normal
    n["pct_anormaux_donnees"] = 100 * n.anormaux / (n.normaux + n.anormaux)
    n["pct_anormaux_perte"] = 50.0                                                  # un groupe normal et un groupe anormal de même poids
    return n


def figure(n):
    b = n.drop("total b-f")
    fig, (g, d) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    x = range(len(n))
    g.bar([i - 0.2 for i in x], n.pct_anormaux_donnees, 0.4, label="part des anormaux dans les données", color="#9db8e0")
    g.bar([i + 0.2 for i in x], n.pct_anormaux_perte, 0.4, label="part des anormaux dans la perte (après poids)", color="#205fc0")
    g.set_xticks(list(x), [s.replace("total b-f", "total\nb à f") for s in n.index])
    g.set_ylabel("%"); g.set_ylim(0, 100); g.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.18), ncol=1)
    d.bar(b.index, b.rapport_anormal_normal, color=["#205fc0" if r > 1 else "#e08a1e" for r in b.rapport_anormal_normal])
    d.set_yscale("log"); d.axhline(1, color="#c0392b", ls="--", lw=1)
    d.set_ylabel("poids d'un anormal ÷ poids d'un normal"); d.set_title("Un enregistrement anormal compte combien de normaux ?", fontsize=9)
    for i, v in enumerate(b.rapport_anormal_normal):
        d.text(i, v * 1.1, f"×{v:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(RACINE / "results" / "figures" / "11_equilibrage.png", bbox_inches="tight")


if __name__ == "__main__":
    t = calculer()
    t.to_csv(RACINE / "results" / "equilibrage.csv")
    figure(t)
    print(t.round(4).to_string())
