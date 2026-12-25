"""Ablation, choix de la largeur et prédiction de la base d'origine.

Usage : python -m pcg.ablation [--processus 6]     entraînements LODO -> results/ablation_runs.csv et ablation_resume.csv
        python -m pcg.ablation --base              prédiction de la base -> results/prediction_base.csv

Ablation : on retire un élément à la fois de la configuration complète (largeur x0,5, graines 0, 1, 2). Le modèle de départ
n'a ni normalisation par enregistrement, ni poids par base, ni validation sur une base entière (graines 10, 11, 12).
Largeur : configuration complète, canaux x0,375, x0,5 et x0,625 du réseau d'origine.
Un calcul interrompu reprend où il s'est arrêté : les exécutions déjà dans ablation_runs.csv ne sont pas refaites.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .donnees import RACINE, lire, plis
from .mfcc import dossier

R = RACINE / "results"
RUNS = R / "ablation_runs.csv"
LARGEURS = {"x0,375": (6, 9, 12, 18), "x0,5": (8, 12, 16, 24), "x0,625": (10, 15, 20, 30)}
COMPLETE = dict(largeur="x0,5", norm=True, poids_base=True, val_base=True, poids_enreg=True, graines=(0, 1, 2))
CONFIGS = {
    "complète": COMPLETE,
    "sans normalisation par enregistrement": COMPLETE | dict(norm=False),
    "sans poids par base": COMPLETE | dict(poids_base=False),
    "sans validation par base entière": COMPLETE | dict(val_base=False),
    "sans poids par enregistrement": COMPLETE | dict(poids_enreg=False),
    "modèle de départ": COMPLETE | dict(norm=False, poids_base=False, val_base=False, graines=(10, 11, 12)),
    "largeur x0,375": COMPLETE | dict(largeur="x0,375"),
    "largeur x0,625": COMPLETE | dict(largeur="x0,625"),
}


def executer(nom, base, graine, fils=2):
    """Entraîne une configuration sur un pli LODO et renvoie une ligne de résultats."""
    import torch
    from sklearn.model_selection import train_test_split

    from . import modele as reseaux
    from .train import DEV, ajuster, evaluer, normaliser_enregistrements

    torch.set_num_threads(fils)
    c = CONFIGS[nom]
    reseaux.CANAUX_LONGS = LARGEURS[c["largeur"]]  # propre à ce processus
    torch.manual_seed(graine)
    feats = np.load(dossier() / "features.npy")
    fen = pd.read_csv(dossier() / "fenetres.csv")
    label = fen.drop_duplicates("id").set_index("id").label
    df = lire()
    ids = plis(df)[f"lodo_{base}"]
    if not c["val_base"]:  # validation : 15 % des enregistrements hors test, tirés au hasard
        reste = df[df.base != base]
        tr, va = train_test_split(reste.id, test_size=0.15, stratify=reste.strate, random_state=42)
        ids = dict(train=set(tr), val=set(va), test=ids["test"])
    if c["norm"]:
        feats = normaliser_enregistrements(feats, fen.id.to_numpy())
    m = {k: fen.id.isin(v).to_numpy() for k, v in ids.items()}
    mu = feats[m["train"]].mean(axis=(0, 2), keepdims=True)
    sd = feats[m["train"]].std(axis=(0, 2), keepdims=True)
    X = {k: torch.from_numpy((feats[v] - mu) / sd).float().to(DEV) for k, v in m.items()}
    del feats
    t = fen[m["train"]]
    w = 1.0 / t.groupby("id").id.transform("size") if c["poids_enreg"] else pd.Series(1.0, index=t.index)
    groupe = t.base + t.label.astype(str) if c["poids_base"] else t.label.astype(str)
    w = torch.from_numpy((w / w.groupby(groupe).transform("sum")).to_numpy()).float().to(DEV)
    y = torch.from_numpy((t.label == 1).to_numpy(np.float32)).to(DEV)
    net, val = ajuster(X["train"], y, w, X["val"], fen.id[m["val"]].to_numpy(), label, "tcresnet8")
    r = evaluer(net, X["test"], fen.id[m["test"]].to_numpy(), label)[0]
    return dict(config=nom, base=base, graine=graine, params=sum(p.numel() for p in net.parameters()), macc_val=val, **r)


def resumer(d):
    """MAcc moyen par configuration et écart apparié (mêmes bases, mêmes graines) avec la configuration complète."""
    ref = d[d.config == "complète"].set_index(["base", "graine"]).macc
    lignes = []
    for nom in CONFIGS:
        g = d[d.config == nom].set_index(["base", "graine"])
        e = (g.macc - ref).dropna()
        paire = len(e) > 1 and nom != "complète"
        lignes.append(dict(config=nom, params=g.params.iloc[0], executions=len(g), macc=g.macc.mean(), ecart_type=g.macc.std(),
                           ecart=e.mean() if paire else np.nan, erreur_std=e.std() / len(e) ** 0.5 if paire else np.nan))
    return pd.DataFrame(lignes)


def prediction_base():
    """Devine la base d'origine d'un enregistrement avec une forêt aléatoire (5 plis, hasard : 1/6)."""
    from scipy.stats import kurtosis, skew
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    feats, fen = np.load(dossier() / "features.npy"), pd.read_csv(dossier() / "fenetres.csv")
    niveau, forme, bases = [], [], []
    haut = np.triu_indices(13, 1)
    for _, g in fen.groupby("id"):
        x = feats[g.index].transpose(1, 0, 2).reshape(13, -1)  # 13 coefficients x tous les instants de l'enregistrement
        niveau.append(np.r_[x.mean(1), x.std(1)])
        forme.append(np.r_[skew(x, axis=1), kurtosis(x, axis=1), np.corrcoef(x)[haut]])
        bases.append(g.base.iloc[0])
    lignes = []
    for nom, X in [("moyenne et écart-type, MFCC bruts", niveau), ("forme de la distribution", forme)]:
        p = cross_val_predict(RandomForestClassifier(300, random_state=0, n_jobs=-1), np.array(X), bases,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0))
        lignes.append(dict(descripteurs=nom, exactitude_equilibree=balanced_accuracy_score(bases, p), exactitude=accuracy_score(bases, p)))
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--processus", type=int, default=6)
    a.add_argument("--base", action="store_true", help="prédiction de la base d'origine seulement")
    args = a.parse_args()
    if args.base:
        t = prediction_base()
        t.to_csv(R / "prediction_base.csv", index=False)
        print(t.round(3).to_string())
        raise SystemExit
    d = pd.read_csv(RUNS) if RUNS.exists() else pd.DataFrame(columns=["config", "base", "graine"])
    faits = set(zip(d.config, d.base, d.graine))
    taches = [(n, b, g) for n, c in CONFIGS.items() for g in c["graines"] for b in "abcdef" if (n, b, g) not in faits]
    with ProcessPoolExecutor(args.processus) as pool:
        for i, f in enumerate(as_completed([pool.submit(executer, *t) for t in taches]), 1):
            d = pd.concat([d, pd.DataFrame([f.result()])], ignore_index=True)
            d.to_csv(RUNS, index=False)
            print(f"{i}/{len(taches)} terminé", flush=True)
    t = resumer(d)
    t.to_csv(R / "ablation_resume.csv", index=False)
    print(t.round(3).to_string())
