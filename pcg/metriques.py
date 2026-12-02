"""Métriques complémentaires de TC-ResNet8 en LODO : matrice de confusion, AUPRC, intervalles de confiance, et test des fenêtres.

Usage : python -m pcg.metriques      (après avoir relancé les 18 entraînements LODO avec sauvegarde des prédictions)

Lit results/predictions/lodo_<base>_g<graine>.csv (probabilité par enregistrement, graines 10-12) et results/fenetres_runs.csv.
Écrit results/metriques_lodo.csv, results/metriques_globales.csv, results/fenetres_final.csv et results/figures/10_confusion_ic.png.

Intervalle de confiance : bootstrap sur les enregistrements (1 000 tirages, tirage stratifié par classe dans chaque base) ; pour chaque tirage,
le MAcc de chaque base est la moyenne des 3 graines, puis la moyenne des 6 bases. L'IC ne couvre donc que l'échantillon d'enregistrements,
pas le choix des bases ni celui de la graine (voir le ± des tableaux).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .donnees import RACINE

RES = RACINE / "results"
BASES, GRAINES, B = "abcdef", (10, 11, 12), 1000


def lire_predictions():
    """{base: tableau (graine, enregistrement) de probabilités, étiquettes} ; mêmes enregistrements pour les 3 graines."""
    out = {}
    for b in BASES:
        d = [pd.read_csv(RES / "predictions" / f"lodo_{b}_g{g}.csv").set_index("id") for g in GRAINES]
        y = (d[0].label == 1).to_numpy()
        out[b] = (np.stack([x.loc[d[0].index, "proba"].to_numpy() for x in d]), y)
    return out


def macc(p, y, seuil=0.5):
    pred = p >= seuil
    se, sp = pred[y].mean(), (~pred[~y]).mean()
    return (se + sp) / 2, se, sp


def par_base(pred):
    lignes = []
    for b, (P, y) in pred.items():
        m = np.array([macc(p, y) for p in P])  # (graines, 3)
        tp = np.array([(p >= .5)[y].sum() for p in P]).mean()
        tn = np.array([(p < .5)[~y].sum() for p in P]).mean()
        lignes.append(dict(base=b, enregistrements=len(y), anormaux=int(y.sum()), macc=m[:, 0].mean(), se=m[:, 1].mean(), sp=m[:, 2].mean(),
                           auc=np.mean([roc_auc_score(y, p) for p in P]), auprc=np.mean([average_precision_score(y, p) for p in P]),
                           prevalence=y.mean(), TP=tp, FN=y.sum() - tp, TN=tn, FP=(~y).sum() - tn))
    return pd.DataFrame(lignes)


def bootstrap(pred, rng):
    """IC 95 % du MAcc de chaque base et du MAcc moyen des 6 bases."""
    par = {b: [] for b in pred}
    for _ in range(B):
        for b, (P, y) in pred.items():
            i1, i0 = np.flatnonzero(y), np.flatnonzero(~y)
            idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
            par[b].append(np.mean([macc(p[idx], y[idx])[0] for p in P]))
    par = {b: np.array(v) for b, v in par.items()}
    moy = np.mean([par[b] for b in par], axis=0)
    ic = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    return {b: ic(v) for b, v in par.items()}, ic(moy)


def fenetres():
    """Test des durées de fenêtre sur le modèle final : LODO, 6 bases, graines 10 et 11."""
    fichier = RES / "fenetres_runs.csv"  # une ligne par exécution (fenêtre, base de test, graine)
    if not fichier.exists():
        return None
    d = pd.read_csv(fichier)
    d = d[d.graine.isin([10, 11])]
    ref = d[d.fenetre_s == 2.5].set_index(["pli", "graine"]).macc_test
    lignes = []
    for w, g in d.groupby("fenetre_s"):
        g = g.set_index(["pli", "graine"])
        diff = (g.macc_test - ref).dropna()
        lignes.append(dict(fenetre_s=w, n=len(g), macc=g.macc_test.mean(), se=g.se.mean(), sp=g.sp.mean(), auc=g.auc.mean(),
                           ecart_vs_2_5=diff.mean() if w != 2.5 else float("nan"),
                           erreur_std=diff.std() / np.sqrt(len(diff)) if w != 2.5 and len(diff) > 1 else float("nan"),
                           macs_rel={2.5: 1.0, 3.0: 1.2, 5.0: 2.0}.get(w, float("nan"))))
    return pd.DataFrame(lignes)


def figure(t, ic_base, ic_tot, tot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1, 1.5]))
    c = np.array([[tot["TN"], tot["FP"]], [tot["FN"], tot["TP"]]])
    cn = c / c.sum(axis=1, keepdims=True)
    ax[0].imshow(cn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, f"{c[i, j]:.0f}\n({cn[i, j]:.0%})", ha="center", va="center", color="white" if cn[i, j] > .5 else "black", fontsize=11)
    ax[0].set_xticks([0, 1], ["prédit\nnormal", "prédit\nanormal"])
    ax[0].set_yticks([0, 1], ["vrai normal", "vrai anormal"])
    ax[0].set_title("Matrice de confusion (6 bases cumulées,\nmoyenne des 3 graines)", fontsize=10)
    x = np.arange(len(t))
    m = t.macc.to_numpy()
    lo = m - np.array([ic_base[b][0] for b in t.base])
    hi = np.array([ic_base[b][1] for b in t.base]) - m
    ax[1].bar(x, m, yerr=[lo, hi], color="#1F5FBF", capsize=4, width=.6)
    ax[1].axhline(.5, color="red", lw=1)
    ax[1].set_xticks(x, [f"{b}\n(n={n})" for b, n in zip(t.base, t.enregistrements)])
    ax[1].set_ylim(.3, 1)
    ax[1].set_ylabel("MAcc (IC 95 % bootstrap)")
    ax[1].set_title("MAcc par base de test", fontsize=10)
    for s in ("top", "right"):
        ax[0].spines[s].set_visible(False) if False else ax[1].spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "10_confusion_ic.png", dpi=170)


if __name__ == "__main__":
    pred = lire_predictions()
    t = par_base(pred)
    ic_base, ic_tot = bootstrap(pred, np.random.default_rng(0))
    t["ic_bas"], t["ic_haut"] = [ic_base[b][0] for b in t.base], [ic_base[b][1] for b in t.base]
    t.to_csv(RES / "metriques_lodo.csv", index=False)
    tot = t[["TP", "FN", "TN", "FP"]].sum()
    y_all = np.concatenate([y for _, y in pred.values()])
    P_all = np.concatenate([P.mean(axis=0) for P, _ in pred.values()])
    glob_ = dict(macc_moyen_bases=t.macc.mean(), ic_bas=ic_tot[0], ic_haut=ic_tot[1], macc_pondere=np.average(t.macc, weights=t.enregistrements),
                 se_cumule=tot.TP / (tot.TP + tot.FN), sp_cumule=tot.TN / (tot.TN + tot.FP), auc_moyen=t.auc.mean(), auprc_moyen=t.auprc.mean(),
                 prevalence_globale=y_all.mean(), auprc_cumule_moy_graines=average_precision_score(y_all, P_all), **tot.to_dict())
    pd.Series(glob_).to_csv(RES / "metriques_globales.csv", header=False)
    f = fenetres()
    if f is not None:
        f.to_csv(RES / "fenetres_final.csv", index=False)
        print(f.round(3).to_string())
    figure(t, ic_base, ic_tot, tot)
    print(t.round(3).to_string())
    print({k: round(float(v), 3) for k, v in glob_.items()})
