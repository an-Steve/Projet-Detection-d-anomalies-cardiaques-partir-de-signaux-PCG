"""Deux optimisations de TC-ResNet8 sans réentraînement.   Usage : python -m pcg.optimisation

Recharge les 18 modèles LODO (models/comparaison/lodo_<base>_g<graine>.pt, graines 10-12) et mesure :

  1. Quantification MIXTE des poids. On compare, à taille de fichier égale, la même largeur de bits pour toutes les couches
     (8, 6, 4, 3, 2) et une allocation par couche (8, 6, 4, 3 ou 2 bits) qui donne moins de bits aux couches les moins sensibles.
     Sensibilité d'une couche à b bits = erreur quadratique moyenne du score de sortie quand seule cette couche est quantifiée,
     mesurée sur 512 fenêtres d'entraînement : aucune étiquette, aucune donnée de test. Allocation gloutonne : on retire des bits là où
     l'erreur ajoutée par octet gagné est la plus faible, jusqu'à entrer dans le budget en Ko.
  2. Décision ANTICIPÉE sur un enregistrement. Un enregistrement compte en moyenne 17,5 fenêtres, traitées dans l'ordre. On s'arrête
     dès que, après au moins kmin fenêtres, la moyenne courante des probabilités s'écarte de 0,5 d'au moins une marge. Kmin et marge sont
     choisis sur la base de VALIDATION (le moins de fenêtres possible avec au plus 0,01 de MAcc perdu), puis appliqués au test.
     Deux normalisations des MFCC : "complète" (statistiques de l'enregistrement entier, comme à l'entraînement : borne haute, pas
     déployable en flux) et "causale" (statistiques des seules fenêtres déjà vues ; le filtre reste non causal).

Limite : quantification simulée (pas de noyaux entiers) ; les temps sont estimés à partir des mesures de results/profondeur_cout.csv.
Écrit results/optimisation_quantification.csv, results/optimisation_decision.csv et les figures 15 et 16.
"""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .donnees import lire, plis
from .figures import enregistrer, hasard
from .mfcc import dossier
from .quantification import fusionner_bn
from .train import MODELES, RACINE, charger, evaluer, macc, normaliser_enregistrements

R = RACINE / "results"
BASES, GRAINES, N_CALIB = "abcdef", (10, 11, 12), 512
NIVEAUX = (8, 6, 4, 3, 2)               # largeurs de bits possibles pour les poids
BUDGETS_KO = (20, 16, 13, 11, 10, 9, 8.5, 8)  # budgets de taille testés pour l'allocation mixte (en dessous de 7,6 Ko, même 2 bits partout ne tient plus)
KMIN, MARGES = (1, 2, 3, 4), np.round(np.arange(0, 0.32, 0.02), 2)


# ---------- 1. quantification mixte ----------
def couches(m):
    return [(nom, c) for nom, c in m.named_modules() if isinstance(c, (nn.Conv1d, nn.Linear))]


def quantifier(m, bits):
    """Copie de m (BN fusionnés) dont chaque couche i a ses poids arrondis sur `bits[i]` bits (symétrique, une échelle par canal de sortie)."""
    q = copy.deepcopy(m)
    for (nom, c), b in zip(couches(q), bits):
        if b >= 32:
            continue
        w, qmax = c.weight.data, 2 ** (b - 1) - 1
        echelle = w.abs().flatten(1).amax(1).clamp_min(1e-12) / qmax
        forme = (-1,) + (1,) * (w.dim() - 1)
        c.weight.data = torch.round(w / echelle.view(forme)).clamp(-qmax, qmax) * echelle.view(forme)
    return q


def octets(m, bits):
    """Taille du fichier : poids sur `bits[i]` bits, plus une échelle et un biais float32 par canal de sortie."""
    return sum(c.weight.numel() * b / 8 + 8 * c.weight.shape[0] for (_, c), b in zip(couches(m), bits))


def allouer(m, erreur, budget):
    """Glouton : part de 8 bits partout, puis retire des bits à la couche dont l'erreur ajoutée par octet gagné est la plus faible."""
    bits = [NIVEAUX[0]] * len(erreur)
    while octets(m, bits) > budget:
        meilleur = None
        for i, b in enumerate(bits):
            k = NIVEAUX.index(b)
            if k + 1 < len(NIVEAUX):
                gain = (b - NIVEAUX[k + 1]) * couches(m)[i][1].weight.numel() / 8
                cout = (erreur[i][NIVEAUX[k + 1]] - erreur[i][b]) / gain
                if meilleur is None or cout < meilleur[0]:
                    meilleur = (cout, i, NIVEAUX[k + 1])
        if meilleur is None:
            break
        bits[meilleur[1]] = meilleur[2]
    return bits


def sensibilites(m, X):
    """erreur[i][b] : erreur quadratique moyenne du score quand seule la couche i est quantifiée sur b bits."""
    with torch.no_grad():
        ref = m(X)
        n = len(couches(m))
        return [{b: float(((quantifier(m, [b if j == i else 32 for j in range(n)])(X) - ref) ** 2).mean()) for b in NIVEAUX} for i in range(n)]


def quantification_mixte():
    fen = pd.read_csv(dossier() / "fenetres.csv")
    label = fen.drop_duplicates("id").set_index("id").label
    feats = normaliser_enregistrements(np.load(dossier() / "features.npy"), fen.id.to_numpy())
    tous = plis(lire())
    lignes = []
    for b in BASES:
        ids = tous[f"lodo_{b}"]
        m_test, m_train = fen.id.isin(ids["test"]).to_numpy(), fen.id.isin(ids["train"]).to_numpy()
        for g in GRAINES:
            modele, mu, sd, _ = charger(MODELES / "comparaison" / f"lodo_{b}_g{g}.pt")
            norm = lambda X: torch.from_numpy((X - mu) / sd).float()
            Xte, idte = norm(feats[m_test]), fen.id[m_test].to_numpy()
            Xcal = norm(feats[m_train][np.random.default_rng(g).choice(m_train.sum(), N_CALIB, replace=False)])
            f = fusionner_bn(modele)
            n = len(couches(f))
            erreur = sensibilites(f, Xcal)

            def noter(nom, bits, budget=np.nan):
                lignes.append(dict(base=b, graine=g, config=nom, budget_ko=budget, ko=octets(f, bits) / 1024,
                                   bits_moyens=sum(c.weight.numel() * x for (_, c), x in zip(couches(f), bits)) / sum(c.weight.numel() for _, c in couches(f)),
                                   bits=" ".join(map(str, bits)), macc=evaluer(quantifier(f, bits), Xte, idte, label)[0]["macc"]))

            noter("fp32", [32] * n)
            for bu in NIVEAUX:
                noter("uniforme", [bu] * n)
            for budget in BUDGETS_KO:
                noter("mixte", allouer(f, erreur, budget * 1024), budget)
            print(f"base {b} graine {g} : fait", flush=True)
    return pd.DataFrame(lignes)


# ---------- 2. décision anticipée ----------
def normaliser_causal(feats, ids):
    """Comme normaliser_enregistrements, mais la fenêtre k n'utilise que les statistiques des fenêtres 1..k de son enregistrement."""
    n = pd.Series(ids).groupby(ids).cumcount().to_numpy()[:, None] + 1
    moy = pd.DataFrame(feats.mean(axis=2)).groupby(ids).cumsum().to_numpy() / n
    c = feats - moy[:, :, None]
    ech = pd.DataFrame((c ** 2).mean(axis=2)).groupby(ids).cumsum().to_numpy() / n
    return c / np.sqrt(ech + 1e-8)[:, :, None]


def arret(p, kmin, marge):
    """(décision 1/-1, nombre de fenêtres utilisées) pour la suite de probabilités p d'un enregistrement."""
    moyenne = np.cumsum(p) / np.arange(1, len(p) + 1)
    sur = np.nonzero((np.abs(moyenne - 0.5) >= marge) & (np.arange(1, len(p) + 1) >= kmin))[0]
    k = sur[0] if len(sur) else len(p) - 1
    return (1 if moyenne[k] >= 0.5 else -1), k + 1


def evaluer_regle(suites, y, kmin, marge):
    sorties = [arret(p, kmin, marge) for p in suites]
    pred, k = np.array([s[0] for s in sorties]), np.array([s[1] for s in sorties])
    return macc(y, pred)[0], k.mean()


def decision_anticipee():
    fen = pd.read_csv(dossier() / "fenetres.csv")
    ids_tous = fen.id.to_numpy()
    label = fen.drop_duplicates("id").set_index("id").label
    brut = np.load(dossier() / "features.npy")
    variantes = {"complète": normaliser_enregistrements(brut, ids_tous), "causale": normaliser_causal(brut, ids_tous)}
    tous = plis(lire())
    lignes, courbes = [], []
    for b in BASES:
        ids = tous[f"lodo_{b}"]
        for g in GRAINES:
            modele, mu, sd, _ = charger(MODELES / "comparaison" / f"lodo_{b}_g{g}.pt")
            modele = modele.cpu()
            for nom_norm, feats in variantes.items():
                suites = {}
                for partie in ("val", "test"):
                    m = fen.id.isin(ids[partie]).to_numpy()
                    X = torch.from_numpy((feats[m] - mu) / sd).float()
                    with torch.no_grad():
                        p = torch.sigmoid(modele(X)).numpy()
                    s = pd.Series(p).groupby(ids_tous[m], sort=False)
                    cles = list(s.groups)
                    suites[partie] = ([s.get_group(c).to_numpy() for c in cles], label[cles].to_numpy())
                # choix de la règle sur la validation : le moins de fenêtres avec au plus 0,01 de MAcc perdu
                complet_val = evaluer_regle(*suites["val"][:1], suites["val"][1], 99, 9)[0]
                candidats = [(evaluer_regle(suites["val"][0], suites["val"][1], k, mg), k, mg) for k in KMIN for mg in MARGES]
                ok = [(fen_, k, mg) for (m_, fen_), k, mg in candidats if m_ >= complet_val - 0.01]
                _, k_ch, mg_ch = min(ok) if ok else (0, 99, 9)
                macc_test_complet, n_complet = evaluer_regle(*suites["test"][:1], suites["test"][1], 99, 9)
                macc_ch, n_ch = evaluer_regle(*suites["test"][:1], suites["test"][1], k_ch, mg_ch)
                lignes.append(dict(base=b, graine=g, normalisation=nom_norm, kmin=k_ch, marge=mg_ch, macc_complet=macc_test_complet,
                                   fenetres_completes=n_complet, macc_anticipe=macc_ch, fenetres_anticipe=n_ch))
                for k in (2, 3):
                    for mg in MARGES:
                        mc, nf = evaluer_regle(*suites["test"][:1], suites["test"][1], k, mg)
                        courbes.append(dict(base=b, graine=g, normalisation=nom_norm, kmin=k, marge=mg, macc=mc, fenetres=nf))
            print(f"base {b} graine {g} : fait", flush=True)
    return pd.DataFrame(lignes), pd.DataFrame(courbes)


# ---------- figures ----------
def figure_quantification(t):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ref = t[t.config == "fp32"].macc.mean()
    ax.axhline(ref, color="#333", ls=":", lw=1.2, label=f"fp32 ({ref:.3f})")
    for cfg, col, mk in (("uniforme", "#8d8d8d", "s"), ("mixte", "#1f5fbf", "o")):
        g = t[t.config == cfg].groupby("budget_ko" if cfg == "mixte" else "bits_moyens").agg(ko=("ko", "mean"), macc=("macc", "mean"))
        g = g.sort_values("ko")
        ax.plot(g.ko, g.macc, marker=mk, color=col, label="même largeur partout" if cfg == "uniforme" else "allocation mixte par sensibilité")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([8, 10, 12, 16, 20, 25], ["8", "10", "12", "16", "20", "25"])
    ax.set_xlabel("taille du fichier de poids (Ko, échelle log)")
    ax.set_ylabel("MAcc en LODO (18 modèles)")
    ax.set_ylim(0.45, 0.68)
    hasard(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    enregistrer(fig, "15_quantification_mixte")


def figure_decision(c, d):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for nom, col in (("complète", "#8d8d8d"), ("causale", "#1f5fbf")):
        g = c[(c.normalisation == nom) & (c.kmin == 3)].groupby("marge").agg(macc=("macc", "mean"), fenetres=("fenetres", "mean"))
        ax.plot(g.fenetres, g.macc, marker="o", ms=3.5, color=col, label=f"normalisation {nom} (kmin = 3)")
        r = d[d.normalisation == nom]
        ax.scatter(r.fenetres_anticipe.mean(), r.macc_anticipe.mean(), s=90, marker="*", color=col, edgecolor="black", zorder=4)
        ax.scatter(r.fenetres_completes.mean(), r.macc_complet.mean(), s=45, marker="s", color=col, edgecolor="black", zorder=4)
    ax.set_xlabel("nombre moyen de fenêtres calculées par enregistrement")
    ax.set_ylabel("MAcc en LODO (18 modèles)")
    ax.set_ylim(0.5, 0.68)
    hasard(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("étoile : règle choisie sur la validation ; carré : toutes les fenêtres", fontsize=9)
    enregistrer(fig, "16_decision_anticipee")


if __name__ == "__main__":
    torch.set_num_threads(4)
    t = quantification_mixte()
    t.to_csv(R / "optimisation_quantification.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    t["groupe"] = np.where(t.config == "mixte", "mixte " + t.budget_ko.astype(str), np.where(t.config == "uniforme", "uniforme " + t.bits_moyens.round(0).astype(int).astype(str), "fp32"))
    print(t.groupby("groupe").agg(ko=("ko", "mean"), bits=("bits_moyens", "mean"), macc=("macc", "mean"), ecart=("macc", "std")).round(3))
    t = t.drop(columns="groupe")
    figure_quantification(t)
    d, c = decision_anticipee()
    d.to_csv(R / "optimisation_decision.csv", index=False)
    c.to_csv(R / "optimisation_decision_courbes.csv", index=False)
    print(d.groupby("normalisation")[["macc_complet", "fenetres_completes", "macc_anticipe", "fenetres_anticipe"]].mean().round(3))
    print("exécutions sans règle valide (retour au calcul complet) :", (d.kmin == 99).groupby(d.normalisation).sum().to_dict())
    figure_decision(c, d)
