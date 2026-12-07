"""Deux analyses qui appuient le choix de TC-ResNet8.   Usage : python -m pcg.analyse

  1. Où va le calcul : MACs et paramètres couche par couche (figure 7_calcul_par_couche.png, results/couches.csv).
  2. La différence de MAcc entre TC-ResNet8 et Deng / Noman est-elle plus que du hasard ? Test de Wilcoxon apparié (figure
     8_differences_appariees.png, results/tests_appaires.csv). Rubin est écarté : il n'a pas convergé (voir le rapport).

Unité statistique : la moyenne des 3 graines par base (LODO, n = 6, p minimal possible 0,031) ou par pli (plis aléatoires, n = 5),
car les graines d'une même base ou d'un même pli ne sont pas indépendantes. Avec deux comparaisons, p corrigé = 2 x p (Bonferroni).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon

from .donnees import RACINE
from .figures import COULEURS, NOMS, enregistrer, hasard
from .modele import RESEAUX_BASE, compter

RESULTATS = RACINE / "results"


def couches(modele):
    """Liste (type, forme de sortie, paramètres, MACs) de chaque couche de calcul, même convention que modele.compter."""
    lignes = []

    def hook(m, entree, sortie):
        if isinstance(m, nn.Conv1d):
            macs = sortie.shape[1] * sortie.shape[2] * m.in_channels * m.kernel_size[0]
        elif isinstance(m, nn.Conv2d):
            macs = sortie[0].numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.LSTM):
            macs = entree[0].shape[1] * (2 if m.bidirectional else 1) * 4 * m.hidden_size * (m.input_size + m.hidden_size)
        else:
            macs = m.in_features * m.out_features
        lignes.append(dict(type=type(m).__name__, params=sum(p.numel() for p in m.parameters()), macs=macs))

    hooks = [m.register_forward_hook(hook) for m in modele.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.LSTM, nn.Linear))]
    with torch.no_grad():
        modele.eval()(torch.zeros(1, 13, 75))
    for h in hooks:
        h.remove()
    return pd.DataFrame(lignes)


def calcul_par_couche():
    tout = []
    for nom, cls in RESEAUX_BASE.items():
        c = couches(cls())
        assert c.macs.sum() == compter(cls())[1], "le détail par couche doit retrouver le total de modele.compter"
        tout.append(c.assign(modele=nom, rang=range(1, len(c) + 1)))
    d = pd.concat(tout)
    d.to_csv(RESULTATS / "couches.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, k in zip(axes, NOMS):
        c = d[d.modele == k]
        ax.bar(c.rang, c.macs / 1e6, color=COULEURS[k])
        ax.set_title(f"{NOMS[k]}\ntotal {c.macs.sum() / 1e6:.2f} M MACs", fontsize=9.5)
        ax.set_xlabel("couche de calcul (de l'entrée à la sortie)")
        ax.set_xticks(c.rang)
    axes[0].set_ylabel("M MACs par couche")
    enregistrer(fig, "7_calcul_par_couche")
    return d


def bootstrap(diff, n=10000, graine=0):
    """Intervalle de confiance à 95 % de la moyenne de diff (rééchantillonnage avec remise)."""
    g = np.random.default_rng(graine)
    m = g.choice(diff, (n, len(diff))).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def tests_apparies():
    r = pd.read_csv(RESULTATS / "resultats.csv")
    r["modele"] = r["modele"].fillna("tcresnet8")
    lignes, diffs_base = [], {}
    for proto in ("lodo", "strat"):
        t = r[r.protocole == proto].pivot_table(index=["pli", "graine"], columns="modele", values="macc_test")
        for autre in ("deng", "noman", "rubin"):
            # unité = moyenne des 3 graines d'une base (LODO) ou d'un pli (plis aléatoires) : les graines ne sont pas indépendantes
            u = (t["tcresnet8"] - t[autre]).groupby(level="pli").mean()
            ic = bootstrap(u.to_numpy())
            p = wilcoxon(u).pvalue
            lignes.append(dict(protocole=proto, contre=autre, n_unites=len(u), gagnees=int((u > 0).sum()), diff_moyenne=u.mean(),
                               ic95_bas=ic[0], ic95_haut=ic[1], p_wilcoxon=p, p_bonferroni=min(1.0, 3 * p)))
            if proto == "lodo":
                diffs_base[autre] = u
    d = pd.DataFrame(lignes)
    d.to_csv(RESULTATS / "tests_appaires.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for j, (autre, s) in enumerate(diffs_base.items()):
        ax.scatter(s.to_numpy(), np.full(len(s), j) + np.linspace(-0.12, 0.12, len(s)), color=COULEURS[autre], s=45, zorder=3)
        ax.plot(s.mean(), j, marker="|", ms=26, color="#222", zorder=4)
    ax.axvline(0, color="#c0392b", ls="--", lw=1)
    ax.set_yticks(range(len(diffs_base)), [f"contre {NOMS[k].split(' (')[0]}" for k in diffs_base])
    ax.set_xlabel("MAcc TC-ResNet8 moins MAcc de l'autre réseau (une base = un point, LODO)\n< 0 : l'autre fait mieux  |  trait noir = moyenne", fontsize=9)
    ax.invert_yaxis()
    enregistrer(fig, "8_differences_appariees")
    return d


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 20)
    c = calcul_par_couche()
    print(c.groupby("modele").agg(couches=("macs", "size"), macs_M=("macs", lambda x: x.sum() / 1e6), params=("params", "sum")).round(3))
    print()
    print(tests_apparies().round(4).to_string(index=False))
