"""Recherche des copies exactes dans la base PhysioNet, par somme MD5 du fichier .wav.

Usage : python -m pcg.doublons [dossier de la base]   (par défaut : la base décompressée dans data/)

Compare les dossiers training-a à training-f et validation. Écrit results/doublons.csv.
Limite : seules les copies exactes sont trouvées, pas deux enregistrements différents d'un même patient.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

from .donnees import BASE, RACINE

SORTIE = RACINE / "results" / "doublons.csv"


def sommes(base):
    """Une ligne par fichier .wav : dossier, nom et somme MD5."""
    lignes = [dict(dossier=d.name, fichier=f.name, md5=hashlib.md5(f.read_bytes()).hexdigest())
              for d in [*sorted(base.glob("training-?")), base / "validation"] for f in sorted(d.glob("*.wav"))]
    if not lignes:
        raise FileNotFoundError(f"aucun fichier .wav dans {base}")
    return pd.DataFrame(lignes)


def resumer(t):
    train, val = t[t.dossier != "validation"], t[t.dossier == "validation"]
    return dict(fichiers=len(t), contenus_distincts=t.md5.nunique(), fichiers_entrainement=len(train),
                doublons_dans_entrainement=len(train) - train.md5.nunique(), fichiers_validation=len(val),
                validation_copies_entrainement=int(val.md5.isin(train.md5).sum()))


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE
    if base is None:
        raise SystemExit("base introuvable : la décompresser dans data/ ou donner son chemin")
    r = resumer(sommes(base))
    pd.DataFrame(r.items(), columns=["mesure", "valeur"]).to_csv(SORTIE, index=False)
    print(*(f"{k} : {v}" for k, v in r.items()), sep="\n")
