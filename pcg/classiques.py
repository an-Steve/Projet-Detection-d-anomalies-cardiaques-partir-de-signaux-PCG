"""Classifieurs classiques (pas de réseau de neurones) sur les mêmes fenêtres, en LODO.   Usage : python -m pcg.classiques

Chaque fenêtre MFCC (13 x 75) est résumée par 78 valeurs : pour chaque coefficient, moyenne, écart-type, quantiles 10/50/90 %
et variation moyenne d'un instant à l'autre.
Trois classifieurs : régression logistique, SVM à noyau gaussien, forêt aléatoire. Mêmes données, mêmes normalisations,
mêmes poids par fenêtre, mêmes plis LODO et même décision par enregistrement (moyenne des fenêtres, seuil 0,5) que les réseaux.
Différences : pas d'arrêt anticipé (donc pas de validation), et aucun réglage (hyperparamètres par défaut de scikit-learn,
sauf les limites de la forêt). Le SVM est entraîné sur 12 000 fenêtres tirées au hasard, car son coût croît avec le carré
du nombre d'exemples.

Écrit results/profondeur/classiques.csv (une ligne par pli et par graine).
"""
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .donnees import RACINE, lire, plis
from .mfcc import DUREE, dossier
from .train import metriques, normaliser_enregistrements

SORTIE = RACINE / "results" / "profondeur" / "classiques.csv"
GRAINES = (10, 11, 12)
SVM_MAX = 12000


def resume(X):
    """(fenêtres, 13, 75) -> (fenêtres, 78) : pour chaque coefficient, moyenne, écart-type, trois quantiles (10, 50, 90 %)
    et variation moyenne d'un instant à l'autre."""
    q = np.percentile(X, [10, 50, 90], axis=2)  # (3, fenêtres, 13)
    return np.concatenate([X.mean(axis=2), X.std(axis=2), *q, np.abs(np.diff(X, axis=2)).mean(axis=2)], axis=1)


def fabriquer(nom, graine):
    if nom == "logistique":
        return LogisticRegression(max_iter=2000)
    if nom == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale")
    return RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=20, n_jobs=2, random_state=graine)


def probabilites(modele, nom, X):
    return expit(modele.decision_function(X)) if nom == "svm" else modele.predict_proba(X)[:, 1]


def preparer(pli):
    """Mêmes étapes que pcg.train.entrainer, puis résumé en 78 valeurs : (Xtr, ytr, wtr, Xte, idte, label)."""
    feats = np.load(dossier(DUREE) / "features.npy")
    fen = pd.read_csv(dossier(DUREE) / "fenetres.csv")
    label = fen.drop_duplicates("id").set_index("id").label
    ids_pli = plis(lire())[pli]
    feats = normaliser_enregistrements(feats, fen.id.to_numpy())

    def partie(nom):
        m = fen.id.isin(ids_pli[nom]).to_numpy()
        return feats[m], fen.id[m].to_numpy(), fen.label[m].to_numpy(), fen.base[m].to_numpy()

    Xtr, idtr, ytr, btr = partie("train")
    mu, sd = Xtr.mean(axis=(0, 2), keepdims=True), Xtr.std(axis=(0, 2), keepdims=True)
    Xte, idte, _, _ = partie("test")
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    n_fen = pd.Series(idtr).map(pd.Series(idtr).value_counts()).to_numpy()
    w = 1.0 / n_fen
    w = w / pd.Series(w).groupby(np.char.add(btr.astype(str), ytr.astype(str))).transform("sum").to_numpy()
    w = w * len(w) / w.sum()  # poids moyen = 1 : sans cela C et la régularisation n'ont plus le même sens
    return resume(Xtr), (ytr == 1).astype(int), w, resume(Xte), idte, label


def evaluer_lodo():
    lignes = []
    for pli in [f"lodo_{b}" for b in "abcdef"]:
        Xtr, ytr, w, Xte, idte, label = preparer(pli)
        for nom in ("logistique", "svm", "foret"):
            for graine in (GRAINES if nom == "foret" else GRAINES[:1]):
                X, y, poids = Xtr, ytr, w
                if nom == "svm":  # sous-échantillon fixe (même tirage pour tous les plis de la même graine)
                    i = np.random.RandomState(graine).choice(len(Xtr), min(SVM_MAX, len(Xtr)), replace=False)
                    X, y, poids = Xtr[i], ytr[i], w[i]
                m = fabriquer(nom, graine).fit(X, y, sample_weight=poids)
                p = pd.Series(probabilites(m, nom, Xte)).groupby(idte).mean()
                r = metriques(label[p.index].to_numpy(), p.to_numpy())
                lignes.append(dict(modele=nom, protocole="lodo", pli=pli, graine=graine, macc_test=r["macc"], se=r["se"], sp=r["sp"], auc=r["auc"]))
                print(lignes[-1], flush=True)
    d = pd.DataFrame(lignes)
    SORTIE.parent.mkdir(exist_ok=True)
    d.to_csv(SORTIE, index=False)
    return d


if __name__ == "__main__":
    d = evaluer_lodo()
    print(d.groupby("modele")[["macc_test", "se", "sp", "auc"]].mean().round(3))
