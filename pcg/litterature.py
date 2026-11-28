"""Comparaison avec les articles de la liste de références.   Usage : python -m pcg.litterature

Seuls figurent les articles dont on a lu le texte et qui donnent une information utilisable (score, protocole, taille, coût).
Les chiffres sont recopiés tels quels des articles (source indiquée pour chaque ligne). Écrit results/litterature.csv et la
figure 9_litterature.png.

Un score n'a de sens que pour un protocole donné. Trois familles, de la plus facile à la plus difficile :
  - découpage interne aléatoire : les enregistrements d'une même base (et parfois d'un même patient) sont dans le train et le test ;
  - test caché du challenge : deux bases (g, i) jamais vues, mais des enregistrements des autres bases dans le train ;
  - inter-bases (LODO) : la base de test entière est absente du train.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .donnees import RACINE
from .figures import enregistrer

RESULTATS = RACINE / "results"
ALEA, CACHE, LODO = "Découpage interne aléatoire", "Test caché du challenge", "Inter-bases (LODO)"

# (référence, protocole, MAcc, sensibilité, spécificité, paramètres, remarque / source)
LIGNES = [
    ("Potes 2016 (AdaBoost + CNN)", CACHE, 0.8602, 0.9424, 0.7781, None, "1er du challenge ; segmentation du cycle + deux classifieurs (CinC 2016, tab. 3 de Clifford)"),
    ("Rubin 2017 (CNN, MFCC)", CACHE, 0.8399, 0.7278, 0.9521, 12.4e6, "8e ; paramètres calculés d'après l'architecture décrite (11 520 -> 1024 -> 512), non donnés dans l'article"),
    ("Nilanon 2016 (CNN, spectrogramme)", CACHE, 0.813, 0.735, 0.892, None, "20 % aléatoire du test caché, fenêtres de 5 s"),
    ("Langley 2016 (entropie d'ondelettes)", CACHE, 0.77, 0.98, None, None, "un seul descripteur et un seuil ; Sp 0,56 (résumé) ou 0,58 (tableau)"),
    ("Challenge : algorithme d'exemple", CACHE, 0.7057, 0.6545, 0.7569, None, "segmentation + régression logistique (Clifford 2016)"),
    ("Noman 2019 (2D-CNN, MFCC)", ALEA, 0.8882, 0.8608, 0.9155, None, "préprint arXiv 1810.11573 ; test local, découpage « orienté sujet » ; paramètres non donnés"),
    ("Nilanon 2016 (CNN), 5 plis", ALEA, 0.885, 0.810, 0.960, None, "validation croisée stratifiée par base, classe et qualité du signal"),
    ("Cette étude : TC-ResNet8, 5 plis", ALEA, 0.818, 0.779, 0.856, 25056, "5 plis aléatoires, 3 graines"),
    ("Nilanon 2016 (CNN), découpages B", LODO, 0.766, None, None, None, "moyenne de 0,843 / 0,772 / 0,683 : inter-bases partiel (30 % des bases b à e dans la validation)"),
    ("Challenge : algorithme d'exemple, LODO", LODO, 0.59, None, None, None, "0,59 ± 0,15 (de 0,47 sur la base b à 0,86 sur la base c ; Clifford 2016)"),
    ("Cette étude : TC-ResNet8, LODO", LODO, 0.642, 0.687, 0.597, 25056, "6 bases, 3 graines ; écart-type entre bases 0,086"),
]
LODO_PAR_BASE = {"b": (0.47, 0.621), "c": (0.86, 0.804)}  # (algorithme d'exemple du challenge, TC-ResNet8) ; seules b et c sont publiées


def figure(d):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[2.3, 1]))
    y, ticks, noms, bandes = 0, [], [], []
    for proto in (CACHE, ALEA, LODO):
        debut = y
        for r in d[d.protocole == proto].itertuples():
            nous = r.reference.startswith("Cette étude")
            ax.scatter(r.macc, y, s=70, color="#1f5fbf" if nous else "#8d8d8d", zorder=3, edgecolor="white")
            ax.text(r.macc + 0.01, y, f"{r.macc:.2f}", va="center", fontsize=8)
            ticks.append(y)
            noms.append(r.reference)
            y += 1
        bandes.append((debut - 0.5, y - 0.5, proto))
        y += 1
    for i, (a, b, nom) in enumerate(bandes):
        if i > 0:  # fond blanc : un simple trait sépare les groupes
            ax.axhline(a - 0.5, color="#bfbfbf", lw=0.8)
        ax.text(0.455, a + 0.05, nom.upper(), va="top", ha="left", fontsize=7.5, color="#777", fontweight="bold")
    ax.set_yticks(ticks, noms, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0.5, color="#c0392b", ls="--", lw=1)
    ax.set_xlim(0.45, 0.95)
    ax.set_xlabel("MAcc = (sensibilité + spécificité) / 2 : on ne compare qu'à l'intérieur d'une même bande")
    ax.set_title("Scores publiés selon le protocole", fontsize=10.5)

    for i, (b, (ref, nous)) in enumerate(LODO_PAR_BASE.items()):
        ax2.bar(i - 0.2, ref, 0.38, color="#8d8d8d", label="algorithme d'exemple" if i == 0 else None)
        ax2.bar(i + 0.2, nous, 0.38, color="#1f5fbf", label="TC-ResNet8" if i == 0 else None)
        for dx, v in ((-0.2, ref), (0.2, nous)):
            ax2.text(i + dx, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5)
    ax2.set_xticks(range(2), [f"base {b}" for b in LODO_PAR_BASE])
    ax2.set_ylim(0.4, 0.95)
    ax2.axhline(0.5, color="#c0392b", ls="--", lw=1)
    ax2.set_title("LODO : seules les bases b et c\nsont publiées par le challenge", fontsize=10.5)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    enregistrer(fig, "9_litterature")


if __name__ == "__main__":
    d = pd.DataFrame(LIGNES, columns=["reference", "protocole", "macc", "se", "sp", "params", "remarque"])
    d.to_csv(RESULTATS / "litterature.csv", index=False)
    figure(d)
    print(d[["reference", "protocole", "macc", "se", "sp", "params"]].to_string(index=False))
