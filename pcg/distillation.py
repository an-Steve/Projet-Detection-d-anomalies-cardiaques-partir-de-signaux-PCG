"""Distillation de TC-ResNet8 vers de plus petits TC-ResNet.   Usage : python -m pcg.distillation

Professeur : moyenne des logits de trois TC-ResNet8 (graines 10, 11, 12) déjà entraînés sur le même pli LODO, donc qui n'ont jamais
vu la base de test. Élèves : TC-ResNet4 (4 041 paramètres) et TC-ResNet6 (10 766 paramètres). L'élève apprend à la fois les vraies
étiquettes (poids alpha = 0,5) et les probabilités adoucies du professeur (température 2), voir pcg.train.ajuster. Hyperparamètres
fixés avant les essais, aucun réglage. À l'inférence, rien ne change : l'élève garde son coût.

Comparaison appariée avec le même élève entraîné sans distillation (results/profondeur/*.csv) : mêmes plis, mêmes graines.
Écrit results/distillation_resultats.csv et results/figures/14_distillation.png.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .donnees import RACINE
from .figures import enregistrer, hasard
from .train import metriques

R = RACINE / "results"
ELEVES = {"tcresnet4": "TC-ResNet4 (4 K paramètres)", "tcresnet6": "TC-ResNet6 (10,8 K paramètres)"}
BASES = "abcdef"


def professeur():
    """MAcc LODO du professeur (moyenne des trois graines, par enregistrement) et du TC-ResNet8 seul (mêmes 18 modèles)."""
    ens, seul = [], []
    for b in BASES:
        p = [pd.read_csv(R / "predictions" / f"lodo_{b}_g{g}.csv").set_index("id") for g in (10, 11, 12)]
        moyenne = sum(x.proba for x in p) / 3
        ens.append(metriques(p[0].label.loc[moyenne.index].to_numpy(), moyenne.to_numpy()))
        seul += [metriques(x.label.to_numpy(), x.proba.to_numpy()) for x in p]
    return pd.DataFrame(ens), pd.DataFrame(seul)


def comparer():
    lignes, tous = [], []
    for k in ELEVES:
        dist = pd.concat([pd.read_csv(f) for f in sorted((R / "distillation").glob(f"{k}_g*.csv"))])
        base = pd.read_csv(R / "profondeur" / f"{k}.csv")
        cle = ["pli", "graine"]
        m = base.merge(dist, on=cle, suffixes=("_base", "_dist"))
        assert len(m) == 18, (k, len(m))
        diff = m.macc_test_dist - m.macc_test_base
        par_base = m.groupby("pli")[["macc_test_base", "macc_test_dist"]].mean()
        d = par_base.macc_test_dist - par_base.macc_test_base
        lignes.append(dict(eleve=k, exec=len(m), params=int(dist.params.iloc[0]),
                           macc_base=m.macc_test_base.mean(), ecart_base=m.macc_test_base.std(),
                           macc_dist=m.macc_test_dist.mean(), ecart_dist=m.macc_test_dist.std(),
                           gain=diff.mean(), gain_ecart_type=diff.std(), exec_gagnees=int((diff > 0).sum()),
                           bases_gagnees=int((d > 0).sum()), p=wilcoxon(d).pvalue,
                           se_base=m.se_base.mean(), se_dist=m.se_dist.mean(), sp_base=m.sp_base.mean(), sp_dist=m.sp_dist.mean(),
                           auc_base=m.auc_base.mean(), auc_dist=m.auc_dist.mean()))
        tous.append(m.assign(eleve=k))
    return pd.DataFrame(lignes), pd.concat(tous)


def figure(t, m, ens, seul):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1, 1.6]))
    ax = axes[0]
    x = np.arange(len(t))
    ax.bar(x - 0.19, t.macc_base, 0.36, yerr=t.ecart_base, capsize=3, color="#8d8d8d", label="sans distillation")
    ax.bar(x + 0.19, t.macc_dist, 0.36, yerr=t.ecart_dist, capsize=3, color="#1f5fbf", label="avec distillation")
    ax.axhline(seul.macc.mean(), color="#e08a1e", ls=":", lw=1.5, label="TC-ResNet8 seul")
    ax.axhline(ens.macc.mean(), color="#2a9d8f", ls="--", lw=1.5, label="professeur (3 TC-ResNet8)")
    ax.set_xticks(x, [ELEVES[k].replace(" (", "\n(") for k in t.eleve], fontsize=8.5)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("MAcc en LODO")
    hasard(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax = axes[1]
    for j, k in enumerate(t.eleve):
        g = m[m.eleve == k].groupby("pli")[["macc_test_base", "macc_test_dist"]].mean()
        for i, (pli, r) in enumerate(g.iterrows()):
            ax.plot([i + 0.1 * j * 2 - 0.1] * 2, [r.macc_test_base, r.macc_test_dist], color="#bbb", lw=1, zorder=1)
            ax.scatter(i + 0.2 * j - 0.1, r.macc_test_base, color="#8d8d8d", s=28, zorder=2)
            ax.scatter(i + 0.2 * j - 0.1, r.macc_test_dist, color=["#1f5fbf", "#8e44ad"][j], s=28, zorder=2,
                       label=f"{ELEVES[k].split(' (')[0]} distillé" if i == 0 else None)
    ax.set_xticks(range(6), [f"base {b}" for b in BASES])
    ax.set_ylabel("MAcc (moyenne des graines)")
    hasard(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Par base : gris = sans distillation", fontsize=9)
    enregistrer(fig, "14_distillation")


if __name__ == "__main__":
    ens, seul = professeur()
    t, m = comparer()
    t["prof_macc"], t["tcresnet8_seul_macc"] = ens.macc.mean(), seul.macc.mean()
    t.to_csv(R / "distillation_resultats.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("professeur (ensemble de 3) :", ens.macc.mean().round(3), "| TC-ResNet8 seul (mêmes 18 modèles) :", seul.macc.mean().round(3))
    print(t.round(3).T)
    figure(t, m, ens, seul)
