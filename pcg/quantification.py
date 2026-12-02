"""Quantification int8 de TC-ResNet8 après entraînement : taille réelle et perte de précision mesurées.   Usage : python -m pcg.quantification

Ne réentraîne rien : recharge les 18 modèles LODO (6 bases x graines 10-12, models/comparaison/lodo_<base>_g<graine>.pt) et, pour chacun :
  1. fusionne chaque BatchNorm dans la convolution qui la précède (ce que ferait un déploiement embarqué) ;
  2. quantifie les poids en int8, symétrique, une échelle par canal de sortie ("poids int8") ;
  3. en plus, quantifie les entrées de chaque convolution / couche linéaire en int8, échelle par tenseur fixée sur 512 fenêtres
     du train (percentile 99,9 de |x|) ("poids + activations int8").
Puis évalue le MAcc par enregistrement sur la base de test, avec le même protocole que l'entraînement, et compare au modèle fp32.

Limite : quantification SIMULÉE (valeurs arrondies sur la grille int8 puis recalculées en float32), pas de noyaux entiers. Elle donne la perte de
précision attendue et la vraie taille du fichier int8, pas la latence sur carte.
Écrit results/quantification.csv (une ligne par exécution), results/quantification_resume.csv et models/tcresnet8_int8.pt (modèle livré).
"""
import copy
import io

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .donnees import lire, plis
from .mfcc import dossier
from .train import DEV, MODELES, RACINE, charger, evaluer, normaliser_enregistrements

BASES, GRAINES, N_CALIB = "abcdef", (10, 11, 12), 512
SORTIE = RACINE / "results" / "quantification.csv"
RESUME = RACINE / "results" / "quantification_resume.csv"


def fusionner_bn(modele):
    """Copie du modèle où chaque (Conv1d, BatchNorm1d) consécutifs devient une seule Conv1d avec biais."""
    m = copy.deepcopy(modele).cpu().eval()
    for conteneur in [x for x in m.modules() if isinstance(x, nn.Sequential)]:
        noms = list(conteneur._modules)
        for a, b in zip(noms, noms[1:]):
            conv, bn = conteneur._modules[a], conteneur._modules[b]
            if isinstance(conv, nn.Conv1d) and isinstance(bn, nn.BatchNorm1d):
                f = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                nouveau = nn.Conv1d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=True)
                nouveau.weight.data = conv.weight.data * f[:, None, None]
                nouveau.bias.data = bn.bias - bn.running_mean * f
                conteneur._modules[a], conteneur._modules[b] = nouveau, nn.Identity()
    return m


def quantifier_poids(m):
    """Remplace chaque poids par sa version int8 (échelle par canal de sortie). Renvoie {nom: (int8, échelles)} pour mesurer la taille."""
    paquet = {}
    for nom, c in m.named_modules():
        if isinstance(c, (nn.Conv1d, nn.Linear)):
            w = c.weight.data
            echelle = w.abs().flatten(1).amax(1).clamp_min(1e-12) / 127
            forme = (-1,) + (1,) * (w.dim() - 1)
            q = torch.round(w / echelle.view(forme)).clamp(-127, 127)
            c.weight.data = q * echelle.view(forme)
            paquet[nom] = (q.to(torch.int8), echelle.float(), c.bias.data.float())
    return paquet


def quantifier_activations(m, X_calib):
    """Quantifie en int8 (symétrique, par tenseur) l'entrée de chaque Conv1d / Linear ; échelles fixées sur X_calib."""
    couches = [c for c in m.modules() if isinstance(c, (nn.Conv1d, nn.Linear))]
    maxi = {}
    hooks = [c.register_forward_pre_hook(lambda c, e: maxi.__setitem__(c, max(maxi.get(c, 0.0), float(np.percentile(e[0].abs().numpy(), 99.9)))))
             for c in couches]
    with torch.no_grad():
        m(X_calib)
    for h in hooks:
        h.remove()

    def fake(c, e):
        s = max(maxi[c], 1e-8) / 127
        return (torch.round(e[0] / s).clamp(-127, 127) * s,)

    for c in couches:
        c.register_forward_pre_hook(fake)
    return m


def taille_int8(paquet):
    """Octets du fichier int8 réel : poids int8 + échelles et biais en float32."""
    tampon = io.BytesIO()
    torch.save(paquet, tampon)
    return tampon.tell()


def mesurer():
    fen = pd.read_csv(dossier() / "fenetres.csv")
    label = fen.drop_duplicates("id").set_index("id").label
    feats_brut = np.load(dossier() / "features.npy")
    feats = normaliser_enregistrements(feats_brut, fen.id.to_numpy())
    tous = plis(lire())
    lignes = []
    for b in BASES:
        ids = tous[f"lodo_{b}"]
        m_test, m_train = fen.id.isin(ids["test"]).to_numpy(), fen.id.isin(ids["train"]).to_numpy()
        for g in GRAINES:
            fichier = MODELES / "comparaison" / f"lodo_{b}_g{g}.pt"
            modele, mu, sd, res = charger(fichier)
            norm = lambda X: torch.from_numpy((X - mu) / sd).float()  # CPU : la quantification simulée tourne sur CPU
            Xte, idte = norm(feats[m_test]), fen.id[m_test].to_numpy()
            rng = np.random.default_rng(g)
            Xcal = norm(feats[m_train][rng.choice(m_train.sum(), N_CALIB, replace=False)])

            fp32 = fusionner_bn(modele)
            ligne = dict(base=b, graine=g)
            ligne["fp32"] = evaluer(modele.cpu(), Xte, idte, label)[0]["macc"]
            ligne["fp32_bn_fusionne"] = evaluer(fp32, Xte, idte, label)[0]["macc"]
            w8 = fusionner_bn(modele)
            paquet = quantifier_poids(w8)
            ligne["int8_poids"] = evaluer(w8, Xte, idte, label)[0]["macc"]
            wa8 = quantifier_activations(copy.deepcopy(w8), Xcal)
            ligne["int8_poids_activations"] = evaluer(wa8, Xte, idte, label)[0]["macc"]
            ligne["octets_int8"] = taille_int8(paquet)
            ligne["macc_enregistre"] = res["macc_test"]
            lignes.append(ligne)
            print(f"base {b} graine {g} : fp32 {ligne['fp32']:.3f}  poids int8 {ligne['int8_poids']:.3f}  "
                  f"poids+activations int8 {ligne['int8_poids_activations']:.3f}", flush=True)
    return pd.DataFrame(lignes)


def exporter_livre():
    """Écrit models/tcresnet8_int8.pt : le modèle livré, BN fusionnés, poids int8 réels (+ mu, sd)."""
    modele, mu, sd, _ = charger(MODELES / "meilleur_modele.pt")
    m = fusionner_bn(modele)
    paquet = quantifier_poids(m)
    torch.save(dict(couches=paquet, mu=torch.from_numpy(mu), sd=torch.from_numpy(sd)), MODELES / "tcresnet8_int8.pt")
    return (MODELES / "tcresnet8_int8.pt").stat().st_size


if __name__ == "__main__":
    torch.set_num_threads(1)
    t = mesurer()
    t.to_csv(SORTIE, index=False)
    n = len(t)
    lignes = []
    for col in ("fp32", "fp32_bn_fusionne", "int8_poids", "int8_poids_activations"):
        d = t[col] - t["fp32"]
        lignes.append(dict(variante=col, macc_lodo=t[col].mean(), ecart_type=t[col].std(), ecart_vs_fp32=d.mean(),
                           erreur_std_ecart=d.std() / np.sqrt(n), pire_ecart=d.min(), n=n))
    r = pd.DataFrame(lignes)
    taille = exporter_livre()
    r["octets_fichier_int8_lodo"] = [np.nan, np.nan, t.octets_int8.mean(), t.octets_int8.mean()]
    r.to_csv(RESUME, index=False)
    print(r.round(4).to_string(index=False))
    print(f"fichier int8 réel du modèle livré : {taille} octets ({taille / 1024:.1f} Ko)")
