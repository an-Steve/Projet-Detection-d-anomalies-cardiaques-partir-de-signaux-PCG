"""Seuil de décision choisi sur la validation, sans réentraînement.   Usage : python -m pcg.seuil

Recharge les 18 modèles LODO (models/comparaison/lodo_<base>_g<graine>.pt, graines 10-12) et compare sur la base de test :
  - le seuil fixe de 0,5 (référence) ;
  - le seuil qui donne le meilleur MAcc sur la base de validation du pli (à égalité, le plus proche de 0,5) ;
  - le meilleur seuil possible sur la base de test. Il utilise les étiquettes du test : c'est une borne haute, pas un résultat.

La base de validation a déjà servi à l'arrêt anticipé. Écrit results/seuil_validation.csv (une ligne par exécution).
"""
import numpy as np
import pandas as pd
import torch

from .donnees import RACINE, lire, plis
from .mfcc import dossier
from .train import DEV, MODELES, SEUIL, charger, evaluer, macc, normaliser_enregistrements

BASES, GRAINES = "abcdef", (10, 11, 12)


def meilleur_seuil(y, p):
    """Seuil de MAcc maximal parmi 0,5 et les milieux entre probabilités voisines ; à égalité, le plus proche de 0,5."""
    v = np.unique(p)
    candidats = np.append((v[1:] + v[:-1]) / 2, SEUIL)
    scores = np.array([macc(y, np.where(p >= s, 1, -1))[0] for s in candidats])
    ex_aequo = candidats[np.isclose(scores, scores.max())]
    return float(ex_aequo[np.argmin(np.abs(ex_aequo - SEUIL))])


def comparer():
    fen = pd.read_csv(dossier() / "fenetres.csv")
    label = fen.drop_duplicates("id").set_index("id").label
    feats = normaliser_enregistrements(np.load(dossier() / "features.npy"), fen.id.to_numpy())
    df = lire()
    base_de, tous = df.set_index("id").base, plis(df)
    lignes = []
    for b in BASES:
        for g in GRAINES:
            modele, mu, sd, _ = charger(MODELES / "comparaison" / f"lodo_{b}_g{g}.pt")
            p = {}
            for partie in ("val", "test"):
                m = fen.id.isin(tous[f"lodo_{b}"][partie]).to_numpy()
                X = torch.from_numpy((feats[m] - mu) / sd).float().to(DEV)
                p[partie] = evaluer(modele, X, fen.id[m].to_numpy(), label)[1]
            yv, yt = (label[p[k].index].to_numpy() for k in ("val", "test"))
            pv, pt = p["val"].to_numpy(), p["test"].to_numpy()
            ligne = dict(base=b, validation=base_de[p["val"].index[0]], graine=g)
            for nom, s in (("fixe", SEUIL), ("val", meilleur_seuil(yv, pv)), ("oracle", meilleur_seuil(yt, pt))):
                m_, se, sp = macc(yt, np.where(pt >= s, 1, -1))
                ligne |= {f"seuil_{nom}": s, f"macc_{nom}": m_, f"se_{nom}": se, f"sp_{nom}": sp}
            lignes.append(ligne)
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    t = comparer()
    t.to_csv(RACINE / "results" / "seuil_validation.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(t.groupby("base").mean(numeric_only=True).drop(columns="graine").round(3))
    print(t.drop(columns=["base", "validation", "graine"]).mean().round(3).to_string())
    for nom in ("val", "oracle"):
        d = t[f"macc_{nom}"] - t.macc_fixe
        print(f"{nom} - fixe : {d.mean():+.3f} ± {d.sem():.3f} (erreur standard), pire {d.min():+.3f}, meilleure {d.max():+.3f}, "
              f"{(d > 0).sum()} exécutions meilleures, {(d < 0).sum()} moins bonnes")
