"""Profondeur du réseau et comparaison avec d'autres familles de modèles.   Usage : python -m pcg.profondeur [--cout]

Deux questions du cahier des charges :
  1. Que change la profondeur ? TC-ResNet à 1, 2, 3, 4 et 5 blocs résiduels (4, 6, 8, 10 et 12 couches : 2 couches par bloc,
     plus la convolution d'entrée et la couche linéaire), mêmes données, mêmes poids, même procédure d'entraînement.
  2. TC-ResNet8 tient-il face à d'autres familles ? Perceptron, convolutions 1D sans raccourcis, réseau récurrent (GRU),
     transformeur, et trois classifieurs classiques (régression logistique, SVM, forêt aléatoire), en plus des réseaux
     de la comparaison principale (Deng, Noman, Rubin).

Sans option : lit les résultats LODO (results/resultats.csv, results/profondeur/*.csv), écrit results/profondeur_resultats.csv,
results/profondeur_tests.csv et les figures 12 et 13. Avec --cout : mesure aussi le coût de chaque modèle (paramètres, MACs, mémoire,
latence) dans results/profondeur_cout.csv ; à lancer quand le CPU est libre, sinon les temps sont faussés.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from .classiques import fabriquer, preparer, resume
from .cout import activations, chronometrer, flops_torch
from .donnees import RACINE
from .figures import enregistrer, hasard
from .mfcc import DUREE, FS, mfcc, pretraiter
from .modele import RESEAUX, compter

R = RACINE / "results"
NOMS = {"tcresnet4": "TC-ResNet4", "tcresnet6": "TC-ResNet6", "tcresnet8": "TC-ResNet8", "tcresnet10": "TC-ResNet10",
        "tcresnet12": "TC-ResNet12", "cnn1d": "CNN 1D sans raccourcis", "mlp": "Perceptron", "gru": "GRU",
        "transformeur": "Transformeur", "deng": "Deng (CRNN)", "noman": "Noman (CNN 2D)", "rubin": "Rubin (CNN 2D)",
        "logistique": "Régression logistique", "svm": "SVM (noyau gaussien)", "foret": "Forêt aléatoire"}
FAMILLES = {"tcresnet": "TC-ResNet (1D, résiduel)", "cnn1d": "Convolutif 1D", "mlp": "Perceptron", "gru": "Récurrent",
            "transformeur": "Attention", "deng": "Convolutif + récurrent", "noman": "Convolutif 2D", "rubin": "Convolutif 2D",
            "logistique": "Classique", "svm": "Classique", "foret": "Classique"}
COULEURS = {"TC-ResNet (1D, résiduel)": "#1f5fbf", "Convolutif 1D": "#5b9bd5", "Perceptron": "#8d8d8d", "Récurrent": "#c0392b",
            "Attention": "#8e44ad", "Convolutif + récurrent": "#e08a1e", "Convolutif 2D": "#2a9d8f", "Classique": "#555555"}
# figure 13 : décalage (points) et alignement des noms, pour qu'ils ne se chevauchent pas ; par défaut à droite du point
DECALAGES = {
    "m_macs": {"tcresnet6": (-8, -3, "right"), "tcresnet8": (38, 8, "left"), "tcresnet10": (29, -3, "left"), "cnn1d": (8, 4, "left"),
               "deng": (-8, -9, "right"), "transformeur": (-8, -3, "right"), "tcresnet4": (-8, -3, "right"), "rubin": (8, -5, "left")},
    "ms_lot1": {"tcresnet6": (-8, -3, "right"), "tcresnet8": (38, 8, "left"), "tcresnet10": (29, -3, "left"), "cnn1d": (8, 4, "left"),
                "logistique": (-8, -3, "right"), "tcresnet4": (-8, -3, "right"), "transformeur": (-8, -3, "right"),
                "noman": (-8, -3, "right"), "foret": (-8, -3, "right")},
}
PROFONDEUR = ["tcresnet4", "tcresnet6", "tcresnet8", "tcresnet10", "tcresnet12"]
COUCHES = dict(zip(PROFONDEUR, (4, 6, 8, 10, 12)))
COLS = ["modele", "pli", "graine", "macc_test", "se", "sp", "auc"]


def famille(nom):
    return FAMILLES["tcresnet" if nom.startswith("tcresnet") else nom]


def charger():
    """Toutes les exécutions LODO : réseaux de la comparaison principale, profondeur, autres familles, classiques."""
    r = pd.read_csv(R / "resultats.csv")
    r["modele"] = r["modele"].fillna("tcresnet8")
    # Rubin n'a pas convergé avec le pas par défaut : on prend sa version à pas réduit (même choix que le reste du projet)
    r = r[(r.protocole == "lodo") & (r.variante.fillna("base") == r.modele.map({"rubin": "lr0.0003"}).fillna("base"))][COLS]
    autres = [pd.read_csv(f)[COLS] for f in sorted((R / "profondeur").glob("*.csv"))]
    return pd.concat([r, *autres], ignore_index=True)


def tableau(d):
    """Une ligne par modèle : MAcc LODO moyen (écart-type sur les exécutions), Se, Sp, AUC, et test apparié contre TC-ResNet8."""
    ordre = [k for k in NOMS if k in set(d.modele)]
    # MAcc moyen par base (moyenne des graines) : l'unité du test de Wilcoxon, comme dans pcg.analyse
    par_base = d.groupby(["modele", "pli"]).macc_test.mean().unstack(0)
    ref = par_base["tcresnet8"]
    lignes = []
    for k in ordre:
        g = d[d.modele == k]
        ligne = dict(modele=k, famille=famille(k), exec=len(g), macc=g.macc_test.mean(), ecart_type=g.macc_test.std(),
                     se=g.se.mean(), sp=g.sp.mean(), auc=g.auc.mean())
        if k != "tcresnet8" and len(par_base[k].dropna()) == 6:
            diff = (ref - par_base[k]).dropna()
            ligne.update(gain_tcresnet8=diff.mean(), bases_gagnees=int((diff > 0).sum()),
                         p=wilcoxon(diff).pvalue if (diff != 0).any() else 1.0)
        lignes.append(ligne)
    t = pd.DataFrame(lignes)
    n = t.p.notna().sum()
    t["p_corrige"] = (t.p * n).clip(upper=1)  # Bonferroni : toutes les comparaisons avec TC-ResNet8
    return t


def mesurer_cout():
    """Paramètres, MACs, FLOPs, mémoire d'activations et latence de chaque modèle, sur le CPU de cette machine, un seul thread."""
    torch.set_num_threads(1)
    x, lot = torch.randn(1, 13, 75), torch.randn(64, 13, 75)
    fenetre = np.random.randn(int(DUREE * FS))
    brut = np.random.randn(20 * 2000)
    mfcc_ms = chronometrer(lambda: mfcc(fenetre))[0]
    filtre_ms = chronometrer(lambda: pretraiter(brut), essais=50, chauffe=5)[0]
    lignes = []
    for nom, cls in RESEAUX.items():
        m = cls().eval()
        params, macs = compter(m)
        with torch.no_grad():
            med, p95 = chronometrer(lambda: m(x))
            ms_lot = chronometrer(lambda: m(lot), essais=100, chauffe=10)[0] / 64
        lignes.append(dict(modele=nom, params=params, ko_int8=params / 1024, m_macs=macs / 1e6, m_flops=2 * macs / 1e6,
                           flops_incomplets=nom in ("deng", "gru"), ko_activations_int8=activations(m) / 1024,
                           ms_lot1=med, ms_lot1_p95=p95, ms_lot64_par_fenetre=ms_lot))
        print(lignes[-1], flush=True)
    # classiques : ajustés une fois sur toutes les bases b à f ; le temps compte le résumé en 78 valeurs et la prédiction
    Xtr, ytr, w, *_ = preparer("tout")
    w1 = np.random.RandomState(10).choice(len(Xtr), 12000, replace=False)
    fenetre_x = np.random.randn(1, 13, 75)
    for nom in ("logistique", "svm", "foret"):
        i = w1 if nom == "svm" else slice(None)
        m = fabriquer(nom, 10).fit(Xtr[i], ytr[i], sample_weight=w[i])
        if nom == "foret":
            m.set_params(n_jobs=1)
            noeuds = sum(a.tree_.node_count for a in m.estimators_)
            params, macs = 3 * noeuds, len(m.estimators_) * 10  # (variable, seuil, valeur) par noeud ; 10 comparaisons au plus par arbre
        elif nom == "svm":
            params, macs = m.support_vectors_.size + m.dual_coef_.size, m.support_vectors_.size  # un produit par valeur de chaque vecteur
        else:
            params, macs = m.coef_.size + 1, m.coef_.size
        f = (lambda: m.predict(resume(fenetre_x))) if nom != "svm" else (lambda: m.decision_function(resume(fenetre_x)))
        med, p95 = chronometrer(f, essais=200, chauffe=20)
        lignes.append(dict(modele=nom, params=params, ko_int8=params / 1024, m_macs=macs / 1e6, m_flops=2 * macs / 1e6,
                           flops_incomplets=False, ko_activations_int8=float("nan"), ms_lot1=med, ms_lot1_p95=p95,
                           ms_lot64_par_fenetre=float("nan")))
        print(lignes[-1], flush=True)
    d = pd.DataFrame(lignes)
    d["ms_mfcc_fenetre"], d["ms_pretraitement_20s"] = mfcc_ms, filtre_ms
    # un enregistrement moyen = 56 591 fenêtres / 3 240 enregistrements ; filtrage + MFCC et réseau pour chaque fenêtre
    n_fen = 56591 / 3240
    d["ms_enregistrement"] = filtre_ms + n_fen * (mfcc_ms + d.ms_lot1)
    d.to_csv(R / "profondeur_cout.csv", index=False)
    # une seule série de temps pour tout le projet : les quatre réseaux de la comparaison principale reprennent ces mesures
    # (les temps d'un PC varient d'une séance à l'autre, il ne faut pas en mélanger plusieurs)
    f = R / "cout_modeles.csv"
    base = pd.read_csv(f).set_index("modele")
    mesures = d.set_index("modele")
    for col_base, col in [("ms_cpu_med", "ms_lot1"), ("ms_cpu_p95", "ms_lot1_p95"), ("ms_cpu_par_fenetre_lot64", "ms_lot64_par_fenetre")]:
        base[col_base] = mesures.loc[base.index, col]
    base["ms_mfcc_fenetre"], base["ms_pretraitement_20s"] = mfcc_ms, filtre_ms
    base["part_mfcc_pct"] = 100 * mfcc_ms / (mfcc_ms + base.ms_cpu_med)
    base.reset_index().to_csv(f, index=False)
    return d


def figures(t, c):
    import matplotlib.pyplot as plt

    d = t.merge(c, on="modele")
    # 12 : profondeur
    p = d[d.modele.isin(PROFONDEUR)].assign(couches=lambda x: x.modele.map(COUCHES)).sort_values("couches")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].errorbar(p.couches, p.macc, yerr=p.ecart_type, marker="o", color="#1f5fbf", capsize=3)
    hasard(axes[0])
    axes[0].set_ylim(0.45, 0.75)
    axes[0].set_ylabel("MAcc en LODO")
    axes[1].plot(p.couches, p.params / 1e3, marker="o", color="#2a9d8f", label="paramètres (K)")
    axes[1].plot(p.couches, p.m_macs * 100, marker="s", color="#e08a1e", label="MACs (x 10 K)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_ylabel("coût par fenêtre")
    axes[2].plot(p.couches, p.ms_lot1, marker="o", color="#c0392b", label="lot de 1")
    axes[2].plot(p.couches, p.ms_lot64_par_fenetre, marker="s", color="#8e44ad", label="lot de 64 (par fenêtre)")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].set_ylabel("latence CPU (ms)")
    for ax in axes:
        ax.set_xlabel("nombre de couches de TC-ResNet")
        ax.set_xticks(p.couches)
    enregistrer(fig, "12_profondeur")
    # 13 : familles
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (col, titre) in zip(axes, [("m_macs", "Calcul (M MACs par fenêtre, échelle log)"), ("ms_lot1", "Latence CPU, lot de 1 (ms, échelle log)")]):
        for _, r in d.iterrows():
            ax.scatter(r[col], r.macc, s=70, color=COULEURS[r.famille], edgecolor="white", zorder=3)
            dx, dy, cote = DECALAGES[col].get(r.modele, (8, -3, "left"))
            ax.annotate(NOMS[r.modele], (r[col], r.macc), textcoords="offset points", xytext=(dx, dy), ha=cote, fontsize=9,
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if dx > 20 else None)
        ax.set_xscale("log")
        ax.set_xlabel(titre)
        ax.set_xlim(d[col].min() * 0.6, d[col].max() * (40 if col == "m_macs" else 1.6))
        hasard(ax)
    axes[0].set_ylabel("MAcc en LODO")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=col, label=f) for f, col in COULEURS.items()],
               frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    enregistrer(fig, "13_familles")


if __name__ == "__main__":
    d = charger()
    t = tableau(d)
    t.to_csv(R / "profondeur_resultats.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(3))
    if "--cout" in sys.argv:
        c = mesurer_cout()
    elif (R / "profondeur_cout.csv").exists():
        c = pd.read_csv(R / "profondeur_cout.csv")
    else:
        sys.exit("pas de results/profondeur_cout.csv : lancer avec --cout quand les entraînements sont finis")
    figures(t, c)
    print(t.merge(c, on="modele")[["modele", "params", "m_macs", "ms_lot1", "ms_lot64_par_fenetre", "ms_enregistrement", "macc"]].round(3))
