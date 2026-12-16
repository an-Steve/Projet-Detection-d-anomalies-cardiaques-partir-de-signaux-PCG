"""Élagage (pruning) avec torch.nn.utils.prune et combinaisons de techniques de compression.

Usage :
  python -m pcg.compression --profil        # fonctionne sans data/ sur les modèles .pt existants
  python -m pcg.compression                 # évaluation LODO complète (nécessite data/ et data/mfcc_2.5/)

Techniques combinées :
  1. Élagage non structuré global L1 (torch.nn.utils.prune.global_unstructured)
  2. Élagage structuré de filtres (torch.nn.utils.prune.ln_structured sur les convolutions internes des blocs)
  3. Quantification uniforme int8 (poids + activations)
  4. Quantification mixte 2-8 bits par sensibilité
  5. Décision anticipée sur les probabilités du modèle compressé

Écrit results/compression_profil.csv (toujours) et, si data/ est disponible,
results/compression_combinee.csv et results/compression_resume.csv.
"""
import argparse
import copy
import io
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from .modele import Bloc, TCResNet8, compter

RACINE = Path(__file__).resolve().parent.parent
MODELES = RACINE / "models"
RESULTATS = RACINE / "results"
BASES, GRAINES, N_CALIB = "abcdef", (10, 11, 12), 512
NIVEAUX = (8, 6, 4, 3, 2)
KMIN, MARGES = (1, 2, 3, 4), np.round(np.arange(0, 0.32, 0.02), 2)


# ---------- utilitaires autonomes (sans dépendance à data/) ----------
def fusionner_bn(modele):
    """Copie du modèle où chaque (Conv1d, BatchNorm1d) consécutifs devient une seule Conv1d avec biais."""
    m = copy.deepcopy(modele).cpu().eval()
    for conteneur in [x for x in m.modules() if isinstance(x, nn.Sequential)]:
        noms = list(conteneur._modules)
        for a, b in zip(noms, noms[1:]):
            conv, bn = conteneur._modules[a], conteneur._modules[b]
            if isinstance(conv, nn.Conv1d) and isinstance(bn, nn.BatchNorm1d):
                f = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                nouveau = nn.Conv1d(
                    conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=True
                )
                nouveau.weight.data = conv.weight.data * f[:, None, None]
                nouveau.bias.data = bn.bias - bn.running_mean * f
                conteneur._modules[a], conteneur._modules[b] = nouveau, nn.Identity()
    return m


def charger_modele_seul(chemin):
    """Charge un checkpoint TCResNet8 (.pt) sans importer pcg.donnees."""
    ckpt = torch.load(chemin, map_location="cpu", weights_only=False)
    modele = TCResNet8()
    modele.load_state_dict(ckpt["etat"])
    modele.eval()
    return modele, ckpt["mu"], ckpt["sd"], ckpt.get("resultat", {})


def couches_elagables(m):
    """Liste des (nom, module) Conv1d et Linear."""
    return [(nom, c) for nom, c in m.named_modules() if isinstance(c, (nn.Conv1d, nn.Linear))]


def taux_parcimonie(m):
    """Fraction globale de poids exactement nuls dans les couches Conv1d et Linear."""
    tot, nuls = 0, 0
    for _, c in couches_elagables(m):
        w = c.weight.data
        tot += w.numel()
        nuls += int((w == 0).sum().item())
    return nuls / tot if tot else 0.0


def elaguer_l1_global(modele, taux):
    """Élagage non structuré global par magnitude L1 via torch.nn.utils.prune, puis suppression des masques."""
    m = copy.deepcopy(modele).cpu().eval()
    if taux <= 0:
        return m
    parametres = [(c, "weight") for _, c in couches_elagables(m)]
    prune.global_unstructured(parametres, pruning_method=prune.L1Unstructured, amount=float(taux))
    for c, nom_p in parametres:
        prune.remove(c, nom_p)
    return m


def elaguer_structure_blocs(modele, taux):
    """Élagage structuré de filtres (dim=0, norme L1) sur la première convolution de chaque Bloc résiduel.

    Élaguer les canaux de sortie de bloc.conv[0] préserve exactement les dimensions des additions résiduelles.
    """
    m = copy.deepcopy(modele).cpu().eval()
    if taux <= 0:
        return m
    for mod in m.modules():
        if isinstance(mod, Bloc):
            conv0 = mod.conv[0]
            if isinstance(conv0, nn.Conv1d):
                prune.ln_structured(conv0, name="weight", amount=float(taux), n=1, dim=0)
                prune.remove(conv0, "weight")
    return m


def macs_actifs(modele_fusionne):
    """Estime les MACs actifs en tenant compte des filtres de sortie entièrement nuls dans les blocs."""
    _, macs_ref = compter(TCResNet8())
    # Dans TCResNet8 (entrée 13 x 75), chaque bloc réduit T : 75 -> 38 -> 19 -> 10
    longueurs = [38, 19, 10]
    economie = 0
    idx = 0
    for mod in modele_fusionne.modules():
        if isinstance(mod, Bloc):
            c0 = mod.conv[0]
            c1 = mod.conv[3]
            if isinstance(c0, nn.Conv1d) and isinstance(c1, nn.Conv1d):
                filtres_nuls = int((c0.weight.data.abs().flatten(1).sum(dim=1) == 0).sum().item())
                t_out = longueurs[idx]
                economie += filtres_nuls * (c0.in_channels * c0.kernel_size[0] * t_out)
                economie += filtres_nuls * (c1.out_channels * c1.kernel_size[0] * t_out)
            idx += 1
    return max(0, macs_ref - economie)


def quantifier_int8_poids(m):
    """Quantifie en int8 (symétrique, par canal de sortie) les poids non nuls ; les zéros restent exacts."""
    q_m = copy.deepcopy(m)
    paquet = {}
    for nom, c in couches_elagables(q_m):
        w = c.weight.data
        echelle = w.abs().flatten(1).amax(1).clamp_min(1e-12) / 127
        forme = (-1,) + (1,) * (w.dim() - 1)
        q = torch.round(w / echelle.view(forme)).clamp(-127, 127)
        c.weight.data = q * echelle.view(forme)
        b = c.bias.data.float() if c.bias is not None else torch.zeros(w.shape[0])
        paquet[nom] = (q.to(torch.int8), echelle.float(), b)
    return q_m, paquet


def quantifier_activations(m, X_calib):
    """Quantifie en int8 (symétrique, par tenseur) l'entrée de chaque Conv1d / Linear sur X_calib."""
    couches_c = [c for _, c in couches_elagables(m)]
    maxi = {}
    hooks = [
        c.register_forward_pre_hook(
            lambda c, e: maxi.__setitem__(c, max(maxi.get(c, 0.0), float(np.percentile(e[0].abs().numpy(), 99.9))))
        )
        for c in couches_c
    ]
    with torch.no_grad():
        m(X_calib)
    for h in hooks:
        h.remove()

    def fake(c, e):
        s = max(maxi[c], 1e-8) / 127
        return (torch.round(e[0] / s).clamp(-127, 127) * s,)

    for c in couches_c:
        c.register_forward_pre_hook(fake)
    return m


def quantifier_mixte_modele(m, bits):
    """Quantifie les poids de chaque couche selon `bits` (2 à 8 bits)."""
    q = copy.deepcopy(m)
    for (_, c), b in zip(couches_elagables(q), bits):
        if b >= 32:
            continue
        w, qmax = c.weight.data, 2 ** (b - 1) - 1
        echelle = w.abs().flatten(1).amax(1).clamp_min(1e-12) / qmax
        forme = (-1,) + (1,) * (w.dim() - 1)
        c.weight.data = torch.round(w / echelle.view(forme)).clamp(-qmax, qmax) * echelle.view(forme)
    return q


def octets_mixtes(m, bits):
    return sum(c.weight.numel() * b / 8 + 8 * c.weight.shape[0] for (_, c), b in zip(couches_elagables(m), bits))


def sensibilites_couches(m, X):
    with torch.no_grad():
        ref = m(X)
        n = len(couches_elagables(m))
        return [
            {b: float(((quantifier_mixte_modele(m, [b if j == i else 32 for j in range(n)])(X) - ref) ** 2).mean()) for b in NIVEAUX}
            for i in range(n)
        ]


def allouer_bits(m, erreur, budget_octets):
    bits = [NIVEAUX[0]] * len(erreur)
    liste_c = couches_elagables(m)
    while octets_mixtes(m, bits) > budget_octets:
        meilleur = None
        for i, b in enumerate(bits):
            k = NIVEAUX.index(b)
            if k + 1 < len(NIVEAUX):
                gain = (b - NIVEAUX[k + 1]) * liste_c[i][1].weight.numel() / 8
                cout = (erreur[i][NIVEAUX[k + 1]] - erreur[i][b]) / gain
                if meilleur is None or cout < meilleur[0]:
                    meilleur = (cout, i, NIVEAUX[k + 1])
        if meilleur is None:
            break
        bits[meilleur[1]] = meilleur[2]
    return bits


def taille_paquet_octets(paquet):
    """Taille brute (torch.save) et taille compressée zlib des poids int8."""
    tampon = io.BytesIO()
    torch.save(paquet, tampon)
    brut = tampon.tell()
    # Charge utile embarquée brute : poids int8 + échelles fp32 + biais fp32
    charge = b"".join(q.numpy().tobytes() + s.numpy().tobytes() + b.numpy().tobytes() for q, s, b in paquet.values())
    compresse = len(zlib.compress(charge, level=9))
    return brut, len(charge), compresse


# ---------- profilage sans données PhysioNet ----------
def profiler_modeles():
    """Mesure parcimonie, taille réelle, MACs actifs et écart de logits sur les modèles existants."""
    chemins = sorted((MODELES / "comparaison").glob("lodo_*_g*.pt"))
    if not chemins:
        chemins = [MODELES / "meilleur_modele.pt"]

    rng = np.random.default_rng(42)
    X_synth = torch.from_numpy(rng.standard_normal((128, 13, 75)).astype(np.float32))

    configs = [
        ("fp32", "aucun", 0.0, "fp32"),
        ("int8", "aucun", 0.0, "int8"),
        ("mixte_11ko", "aucun", 0.0, "mixte_11"),
        ("l1_30", "l1", 0.30, "fp32"),
        ("l1_50", "l1", 0.50, "fp32"),
        ("l1_70", "l1", 0.70, "fp32"),
        ("l1_50+int8", "l1", 0.50, "int8"),
        ("l1_70+int8", "l1", 0.70, "int8"),
        ("l1_50+mixte_11ko", "l1", 0.50, "mixte_11"),
        ("struct_30", "struct", 0.30, "fp32"),
        ("struct_30+int8", "struct", 0.30, "int8"),
        ("struct_50+int8", "struct", 0.50, "int8"),
    ]

    lignes = []
    for chemin in chemins:
        modele, _, _, _ = charger_modele_seul(chemin)
        base_f = fusionner_bn(modele)
        with torch.no_grad():
            ref = base_f(X_synth)

        for nom_cfg, type_p, taux, type_q in configs:
            m = copy.deepcopy(base_f)
            if type_p == "l1":
                m = elaguer_l1_global(m, taux)
            elif type_p == "struct":
                m = elaguer_structure_blocs(m, taux)

            parcimonie = taux_parcimonie(m)
            macs = macs_actifs(m)

            if type_q == "fp32":
                taille_brut = sum(c.weight.numel() * 4 + (c.bias.numel() * 4 if c.bias is not None else 0) for _, c in couches_elagables(m))
                taille_zlib = len(zlib.compress(b"".join(c.weight.data.numpy().tobytes() for _, c in couches_elagables(m)), level=9))
                m_q = m
            elif type_q == "int8":
                m_q, paquet = quantifier_int8_poids(m)
                _, taille_brut, taille_zlib = taille_paquet_octets(paquet)
                m_q = quantifier_activations(m_q, X_synth)
            else:
                err = sensibilites_couches(m, X_synth)
                bits = allouer_bits(m, err, 11 * 1024)
                m_q = quantifier_mixte_modele(m, bits)
                taille_brut = int(octets_mixtes(m, bits))
                taille_zlib = taille_brut  # poids déjà packés sous-octet

            with torch.no_grad():
                mse_logits = float(((m_q(X_synth) - ref) ** 2).mean())

            lignes.append(
                dict(
                    modele=chemin.stem,
                    config=nom_cfg,
                    parcimonie=parcimonie,
                    macs=macs,
                    ko_brut=taille_brut / 1024,
                    ko_zlib=taille_zlib / 1024,
                    mse_logits_synth=mse_logits,
                )
            )
    df = pd.DataFrame(lignes)
    RESULTATS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTATS / "compression_profil.csv", index=False)
    return df


# ---------- évaluation LODO complète (nécessite data/) ----------
def evaluer_lodo():
    """Évalue pruning + quantification + décision anticipée en LODO sur les 18 modèles."""
    from .donnees import lire, plis
    from .mfcc import dossier
    from .optimisation import arret, evaluer_regle, normaliser_causal
    from .train import charger, evaluer, normaliser_enregistrements

    fen = pd.read_csv(dossier() / "fenetres.csv")
    ids_tous = fen.id.to_numpy()
    label = fen.drop_duplicates("id").set_index("id").label
    brut = np.load(dossier() / "features.npy")
    feats_comp = normaliser_enregistrements(brut, ids_tous)
    feats_caus = normaliser_causal(brut, ids_tous)
    tous = plis(lire())

    configs = [
        ("fp32", "aucun", 0.0, "fp32", False),
        ("int8", "aucun", 0.0, "int8", False),
        ("l1_30", "l1", 0.30, "fp32", False),
        ("l1_50", "l1", 0.50, "fp32", False),
        ("l1_70", "l1", 0.70, "fp32", False),
        ("l1_50+int8", "l1", 0.50, "int8", False),
        ("l1_70+int8", "l1", 0.70, "int8", False),
        ("l1_50+mixte_11ko", "l1", 0.50, "mixte_11", False),
        ("struct_30", "struct", 0.30, "fp32", False),
        ("struct_30+int8", "struct", 0.30, "int8", False),
        ("int8+anticipee", "aucun", 0.0, "int8", True),
        ("mixte_11ko+anticipee", "aucun", 0.0, "mixte_11", True),
        ("l1_50+int8+anticipee", "l1", 0.50, "int8", True),
        ("l1_50+mixte_11ko+anticipee", "l1", 0.50, "mixte_11", True),
    ]

    lignes = []
    for b in BASES:
        ids = tous[f"lodo_{b}"]
        m_test, m_val, m_train = (
            fen.id.isin(ids["test"]).to_numpy(),
            fen.id.isin(ids["val"]).to_numpy(),
            fen.id.isin(ids["train"]).to_numpy(),
        )
        for g in GRAINES:
            modele, mu, sd, _ = charger(MODELES / "comparaison" / f"lodo_{b}_g{g}.pt")
            norm = lambda X: torch.from_numpy((X - mu) / sd).float()
            Xte, idte = norm(feats_comp[m_test]), ids_tous[m_test]
            Xva, idva = norm(feats_comp[m_val]), ids_tous[m_val]
            Xcal = norm(feats_comp[m_train][np.random.default_rng(g).choice(m_train.sum(), N_CALIB, replace=False)])
            base_f = fusionner_bn(modele)

            for nom_cfg, type_p, taux, type_q, use_early in configs:
                m = copy.deepcopy(base_f)
                if type_p == "l1":
                    m = elaguer_l1_global(m, taux)
                elif type_p == "struct":
                    m = elaguer_structure_blocs(m, taux)

                parcimonie = taux_parcimonie(m)
                macs = macs_actifs(m)

                if type_q == "int8":
                    m, paquet = quantifier_int8_poids(m)
                    _, ko_brut, ko_zlib = taille_paquet_octets(paquet)
                    m = quantifier_activations(m, Xcal)
                elif type_q == "mixte_11":
                    err = sensibilites_couches(m, Xcal)
                    bits = allouer_bits(m, err, 11 * 1024)
                    m = quantifier_mixte_modele(m, bits)
                    ko_brut = octets_mixtes(m, bits)
                    ko_zlib = ko_brut
                else:
                    ko_brut = sum(c.weight.numel() * 4 + (c.bias.numel() * 4 if c.bias is not None else 0) for _, c in couches_elagables(m))
                    ko_zlib = len(zlib.compress(b"".join(c.weight.data.numpy().tobytes() for _, c in couches_elagables(m)), level=9))

                if not use_early:
                    res_m, _ = evaluer(m, Xte, idte, label)
                    fen_moy = len(Xte) / len(set(idte))
                    macc_val, se_val, sp_val, auc_val = res_m["macc"], res_m["se"], res_m["sp"], res_m["auc"]
                else:
                    def suites(X, ids_arr):
                        with torch.no_grad():
                            p = torch.sigmoid(m(X)).numpy()
                        s = pd.Series(p).groupby(ids_arr, sort=False)
                        cles = list(s.groups)
                        return [s.get_group(c).to_numpy() for c in cles], label[cles].to_numpy()

                    sv, yv = suites(Xva, idva)
                    st, yt = suites(Xte, idte)
                    complet_val = evaluer_regle(sv, yv, 99, 9)[0]
                    cands = [(evaluer_regle(sv, yv, k, mg), k, mg) for k in KMIN for mg in MARGES]
                    ok = [(f_, k, mg) for (m_, f_), k, mg in cands if m_ >= complet_val - 0.01]
                    _, k_ch, mg_ch = min(ok) if ok else (0, 99, 9)
                    macc_val, fen_moy = evaluer_regle(st, yt, k_ch, mg_ch)
                    se_val, sp_val, auc_val = np.nan, np.nan, np.nan

                lignes.append(
                    dict(
                        base=b,
                        graine=g,
                        config=nom_cfg,
                        parcimonie=parcimonie,
                        macs=macs,
                        ko_brut=ko_brut / 1024,
                        ko_zlib=ko_zlib / 1024,
                        fenetres=fen_moy,
                        macc=macc_val,
                        se=se_val,
                        sp=sp_val,
                        auc=auc_val,
                    )
                )
            print(f"compression LODO base {b} graine {g} : fait", flush=True)

    df = pd.DataFrame(lignes)
    df.to_csv(RESULTATS / "compression_combinee.csv", index=False)
    resume = df.groupby("config", sort=False).agg(
        parcimonie=("parcimonie", "mean"),
        macs=("macs", "mean"),
        ko_brut=("ko_brut", "mean"),
        ko_zlib=("ko_zlib", "mean"),
        fenetres=("fenetres", "mean"),
        macc=("macc", "mean"),
        ecart=("macc", "std"),
    )
    resume["delta_macc"] = resume["macc"] - resume.loc["fp32", "macc"]
    resume.to_csv(RESULTATS / "compression_resume.csv")
    return df, resume


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Élagage et combinaisons de compression sur TC-ResNet8")
    parser.add_argument("--profil", action="store_true", help="Profilage sans data/ sur les poids .pt existants")
    args = parser.parse_args()

    torch.set_num_threads(2)
    if args.profil:
        df_p = profiler_modeles()
        print(df_p.groupby("config", sort=False)[["parcimonie", "macs", "ko_brut", "ko_zlib", "mse_logits_synth"]].mean().round(4))
    else:
        _, res = evaluer_lodo()
        print(res.round(4).to_string())
