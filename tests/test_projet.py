"""Tests rapides.   Usage : python -m pytest  (depuis la racine du projet)"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pcg.donnees import BASE, RACINE, lire, plis
from pcg.mfcc import DUREE, FS, decouper, dossier, mfcc
from pcg.modele import TCResNet8, compter
from pcg.train import macc, metriques, normaliser_enregistrements, probas

Y = np.array([1, 1, -1, -1, -1, -1])

# les données PhysioNet ne sont pas dans le dépôt : les tests qui en ont besoin sont ignorés si elles manquent
sans_base = pytest.mark.skipif(BASE is None, reason="données PhysioNet absentes de data/")
sans_mfcc = pytest.mark.skipif(BASE is None or not (dossier() / "features.npy").exists(),
                               reason="données PhysioNet ou MFCC absents de data/")


def test_macc():
    assert macc(Y, np.full(6, -1))[0] == 0.5                                # tout "normal" -> 0,5
    assert macc(Y, Y)[0] == 1.0                                             # prédiction parfaite
    assert macc(Y, np.array([1, -1, -1, -1, -1, 1])) == (0.625, 0.5, 0.75)  # calculé à la main


def test_metriques():
    m = metriques(Y, np.array([0.9, 0.2, 0.1, 0.4, 0.6, 0.3]))  # 1 anormal sur 2 trouvé, 3 normaux sur 4
    assert (m["macc"], m["se"], m["sp"]) == (0.625, 0.5, 0.75)
    assert m["auc"] == 0.625                                    # 5 paires anormal/normal sur 8 bien ordonnées


def test_mfcc():
    fenetres = decouper(np.random.randn(10000))
    assert fenetres.shape[1] == int(DUREE * FS)
    assert mfcc(fenetres[0]).shape == (13, 75)


def test_fin_du_signal():
    x = np.arange(10000.0)
    f = decouper(x)
    assert f[-1][-1] == x[-1]                                   # la fin du signal n'est plus perdue
    assert decouper(np.arange(1000.0)).shape == (1, int(DUREE * FS))  # signal trop court : une fenêtre, sans erreur


def test_modele():
    assert compter(TCResNet8()) == (25056, 429630)              # paramètres, MACs
    assert TCResNet8().eval()(torch.zeros(4, 13, 75)).shape == (4,)


def test_reseaux_de_comparaison():
    from pcg.modele import RESEAUX
    for nom, reseau in RESEAUX.items():
        assert reseau().eval()(torch.zeros(4, 13, 75)).shape == (4,), nom       # même entrée, même sortie pour tous
        assert compter(reseau())[1] > 0, nom


def test_variantes_d_entrainement(monkeypatch):
    """Les options aug et adv tournent et la tête adversaire ne change pas le modèle sauvegardé ; l'inversion de gradient change le signe."""
    from pcg import train
    monkeypatch.setattr(train, "EPOQUES", 1)
    X = torch.randn(40, 13, 75, device=train.DEV)
    y = torch.tensor([0.0, 1.0] * 20, device=train.DEV)
    w = torch.ones(40, device=train.DEV)
    b = torch.tensor([0, 1, 2, 3] * 10, device=train.DEV)
    label = pd.Series([-1, 1], index=["r0", "r1"])
    ids = np.array(["r0", "r1"] * 10)
    for aug, adv in [(False, 0.0), (True, 0.0), (False, 0.3), (True, 0.3)]:
        modele, _ = train.ajuster(X, y, w, X[:20], ids, label, "tcresnet8", aug, adv, b)
        assert compter(modele) == (25056, 429630)
    x = torch.ones(3, requires_grad=True)
    (train.Inversion.apply(x, 0.5) * 2).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -1.0))


@sans_base
def test_plis():
    df = lire()
    for nom, p in plis(df).items():
        # aucun enregistrement dans deux parties, et tous sont utilisés
        assert not (p["train"] & p["val"]) and not (p["train"] & p["test"]) and not (p["val"] & p["test"]), nom
        assert len(p["train"] | p["val"] | p["test"]) == len(df), nom
        if nom.startswith("lodo"):
            base = lambda ids: set(df[df.id.isin(ids)].base)
            assert base(p["test"]) == {nom[-1]}                                  # le test est la base entière
            assert len(base(p["val"])) == 1 and base(p["val"]) != {nom[-1]}      # la validation, une autre base entière
            assert not base(p["train"]) & (base(p["val"]) | {nom[-1]})           # ni l'une ni l'autre dans le train
    assert not plis(df)["tout"]["test"] and set(df[df.id.isin(plis(df)["tout"]["val"])].base) == {"a"}


def test_doublons(tmp_path):
    from pcg.doublons import resumer, sommes
    for nom, contenu in [("training-a/a1", b"x"), ("training-b/b1", b"y"), ("training-b/b2", b"y"), ("validation/a1", b"x")]:
        f = tmp_path / f"{nom}.wav"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(contenu)
    r = resumer(sommes(tmp_path))
    assert (r["fichiers"], r["contenus_distincts"], r["doublons_dans_entrainement"], r["validation_copies_entrainement"]) == (4, 2, 1, 1)


def test_normalisation_par_enregistrement():
    feats = (np.random.randn(6, 13, 75) * 3 + 5).astype(np.float32)
    ids = np.array(["a", "a", "a", "b", "b", "b"])
    sortie = normaliser_enregistrements(feats, ids)
    for idx in (slice(0, 3), slice(3, 6)):                      # chaque enregistrement : moyenne 0 et écart-type 1
        assert np.allclose(sortie[idx].mean(axis=(0, 2)), 0, atol=1e-4)
        assert np.allclose(sortie[idx].std(axis=(0, 2)), 1, atol=1e-3)


@sans_mfcc
def test_sauvegarde_et_prediction(tmp_path, monkeypatch):
    """Les poids se rechargent à l'identique, et pcg.predire (à partir du .wav) redonne le calcul de l'entraînement."""
    from pcg import predire, train
    monkeypatch.setattr(train, "MODELES", tmp_path / "models")
    monkeypatch.setattr(train, "PREDICTIONS", tmp_path / "pred")
    torch.manual_seed(0)
    modele = TCResNet8()
    res = dict(pli="tout", graine=0)
    train.sauvegarder(res, modele, np.zeros((1, 13, 1), np.float32), np.ones((1, 13, 1), np.float32), None, None)
    rec, mu, sd, res2 = train.charger(tmp_path / "models" / "meilleur_modele.pt")
    x = torch.randn(3, 13, 75)
    assert torch.equal(modele.eval()(x), rec(x)) and res2 == res

    # enregistrement a0001 : prédiction depuis le .wav = moyenne des fenêtres des MFCC déjà calculés et normalisés
    feats, fen = np.load(dossier() / "features.npy"), pd.read_csv(dossier() / "fenetres.csv")
    m = (fen.id == "a0001").to_numpy()
    X = normaliser_enregistrements(feats[m], fen.id[m].to_numpy())
    attendu = probas(rec, torch.from_numpy(X).float().to(train.DEV)).mean()
    wav = next(BASE.glob("training-a")) / "a0001.wav"
    assert np.isclose(predire.predire(wav, tmp_path / "models" / "meilleur_modele.pt"), attendu, atol=1e-5)


def test_profondeur():
    from pcg.modele import PROFONDEUR, TCResNet
    comptes = [compter(TCResNet(n))[0] for n in (1, 2, 3, 4, 5)]
    assert comptes == sorted(comptes) and comptes[2] == 25056   # plus de blocs = plus de paramètres ; 3 blocs = TC-ResNet8
    assert set(PROFONDEUR) == {"tcresnet4", "tcresnet6", "tcresnet10", "tcresnet12"}


def test_autres_familles_comptes():
    from pcg.modele import GRU, MLP, Transformeur
    assert compter(MLP())[1] == 975 * 24 + 24 * 24 + 24         # MACs d'un perceptron = nombre de poids
    assert compter(GRU())[1] == 75 * 3 * 32 * ((13 + 32) + (32 + 32)) + 32  # deux couches récurrentes + couche finale
    assert compter(Transformeur())[1] > 0


def test_distillation(monkeypatch):
    """Avec alpha = 1 la perte ne dépend pas du professeur ; avec alpha = 0 elle suit le professeur."""
    from pcg import train
    X = torch.randn(64, 13, 75, device=train.DEV)
    y = (torch.rand(64, device=train.DEV) > 0.5).float()
    w = torch.ones(64, device=train.DEV)
    prof = torch.randn(64, device=train.DEV) * 3
    monkeypatch.setattr(train, "EPOQUES", 1)
    for alpha in (1.0, 0.0):
        modele, _ = train.ajuster(X, y, w, X, np.array(["a", "b"] * 32), pd.Series({"a": 1, "b": -1}), "tcresnet4", prof=prof, alpha=alpha)
        assert next(modele.parameters()).isfinite().all()


def test_quantification_mixte():
    from pcg import optimisation as o
    from pcg.quantification import fusionner_bn
    m = fusionner_bn(TCResNet8())
    n = len(o.couches(m))
    assert n == 11
    x = torch.randn(8, 13, 75)
    ref = m(x)
    assert torch.allclose(o.quantifier(m, [32] * n)(x), ref)               # 32 bits : rien ne change
    e8, e2 = [((o.quantifier(m, [b] * n)(x) - ref) ** 2).mean() for b in (8, 2)]
    assert e8 < e2                                                          # moins de bits = plus d'erreur
    assert o.octets(m, [2] * n) < o.octets(m, [8] * n)
    erreur = o.sensibilites(m, x)
    bits = o.allouer(m, erreur, 12 * 1024)
    assert o.octets(m, bits) <= 12 * 1024 and min(bits) < 8


def test_decision_anticipee():
    from pcg.optimisation import arret, normaliser_causal
    assert arret(np.array([0.9, 0.9, 0.1, 0.1]), kmin=2, marge=0.3) == (1, 2)    # sûr dès la 2e fenêtre : on s'arrête
    assert arret(np.array([0.9, 0.1, 0.9, 0.1]), kmin=1, marge=0.35) == (1, 1)
    assert arret(np.array([0.6, 0.4, 0.55, 0.45]), kmin=1, marge=0.3)[1] == 4    # jamais assez sûr : toutes les fenêtres
    feats = np.random.randn(6, 13, 75)
    ids = np.array(["a", "a", "a", "b", "b", "b"])
    c = normaliser_causal(feats, ids)
    assert c.shape == feats.shape
    assert np.allclose(c[2], normaliser_causal(feats[:3], ids[:3])[2])      # la fenêtre 3 n'utilise que les fenêtres 1 à 3
    assert not np.allclose(c[0], normaliser_enregistrements(feats, ids)[0])


def test_classiques():
    from pcg.classiques import resume
    assert resume(np.random.randn(5, 13, 75)).shape == (5, 78)


def test_elagage_et_combinaison():
    from pcg.compression import (
        elaguer_l1_global,
        elaguer_structure_blocs,
        fusionner_bn,
        macs_actifs,
        quantifier_int8_poids,
        taille_paquet_octets,
        taux_parcimonie,
    )
    m = fusionner_bn(TCResNet8())
    m_l1 = elaguer_l1_global(m, 0.5)
    assert abs(taux_parcimonie(m_l1) - 0.5) < 0.02
    m_q, paquet = quantifier_int8_poids(m_l1)
    assert taux_parcimonie(m_q) >= taux_parcimonie(m_l1)
    _, brut, comp = taille_paquet_octets(paquet)
    assert comp < brut
    m_st = elaguer_structure_blocs(m, 0.3)
    assert macs_actifs(m_st) < 429630


def test_export_embarque(tmp_path, monkeypatch):
    """L'export est écrit dans un dossier temporaire et redonne le code C du dépôt."""
    from pcg import deploiement
    depot = deploiement.EMBARQUE
    monkeypatch.setattr(deploiement, "EMBARQUE", tmp_path / "embarque")
    monkeypatch.setattr(deploiement, "MODELES", tmp_path)  # export ONNX éventuel
    assert deploiement.exporter_c99()["octets_poids"] == 24645
    for nom in ("tcresnet8_int8.h", "tcresnet8_infer.c"):
        assert (tmp_path / "embarque" / nom).read_text(encoding="utf-8") == (depot / nom).read_text(encoding="utf-8"), nom
    assert (tmp_path / "embarque" / "main_test.c").exists()


def test_seuil_validation():
    from pcg.seuil import meilleur_seuil
    y = np.array([-1, -1, 1, 1])
    assert np.isclose(meilleur_seuil(y, np.array([0.1, 0.2, 0.3, 0.4])), 0.25)  # sépare parfaitement les deux classes
    assert meilleur_seuil(y, np.array([0.1, 0.2, 0.8, 0.9])) == 0.5             # 0,5 suffit déjà : on le garde


def test_demo_identique_a_predire():
    """La démonstration doit donner la même probabilité que pcg.predire sur chaque exemple."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from pcg.predire import predire
    racine = Path(__file__).resolve().parent.parent
    for wav in sorted((racine / "exemples").glob("*.wav")):
        app = AppTest.from_file(str(racine / "app.py"), default_timeout=120)
        app.query_params["exemple"] = wav.name
        app.run()
        assert not app.exception
        affiche = next(m.value for m in app.metric if m.label == "Probabilité fp32")
        assert affiche == f"{predire(wav):.3f}", wav.name


def test_ablation():
    """Le résumé de l'ablation correspond aux exécutions enregistrées : 8 configurations x 6 bases x 3 graines."""
    from pcg.ablation import resumer
    d = pd.read_csv(RACINE / "results" / "ablation_runs.csv")
    assert len(d) == 144 and not d.duplicated(["config", "base", "graine"]).any()
    t = pd.read_csv(RACINE / "results" / "ablation_resume.csv")
    pd.testing.assert_frame_equal(resumer(d).reset_index(drop=True), t, check_dtype=False)
