"""MAcc en LODO de l'élagage L1 à 30 % suivi de la quantification int8.   Usage : python scripts/elagage_30_int8.py   (nécessite data/)

Écrit results/compression_l1_30_int8.csv et contrôle les scores int8 avec results/quantification.csv.
"""
import sys

sys.path.insert(0, '.')
import numpy as np, pandas as pd, torch
from pcg.compression import *
from pcg.donnees import lire, plis
from pcg.mfcc import dossier
from pcg.train import charger, evaluer, normaliser_enregistrements
torch.set_num_threads(2)
fen = pd.read_csv(dossier() / 'fenetres.csv')
ids = fen.id.to_numpy()
label = fen.drop_duplicates('id').set_index('id').label
F = normaliser_enregistrements(np.load(dossier() / 'features.npy'), ids)
P = plis(lire())
L = []

for b in BASES:
    te = fen.id.isin(P[f'lodo_{b}']['test']).to_numpy()
    tr = fen.id.isin(P[f'lodo_{b}']['train']).to_numpy()
    for g in GRAINES:
        m, mu, sd, _ = charger(MODELES / 'comparaison' / f'lodo_{b}_g{g}.pt')
        n = lambda X: torch.from_numpy((X - mu) / sd).float()
        cal = n(F[tr][np.random.default_rng(g).choice(tr.sum(), N_CALIB, replace=False)])
        for c, t in (('int8', 0), ('l1_30+int8', 0.3)):
            q, pq = quantifier_int8_poids(elaguer_l1_global(fusionner_bn(m), t))
            z = taille_paquet_octets(pq)
            r, _ = evaluer(quantifier_activations(q, cal), n(F[te]), ids[te], label)
            L.append(dict(base=b, graine=g, config=c, ko_zlib=z[2] / 1024, **r))

d = pd.DataFrame(L)
d.to_csv('results/compression_l1_30_int8.csv', index=False)
print(d.groupby('config')[['macc', 'se', 'sp', 'auc', 'ko_zlib']].mean().round(4))
p = d.pivot(index=['base', 'graine'], columns='config', values='macc')
ref = pd.read_csv('results/quantification.csv').set_index(['base', 'graine'])
print('controle int8', (p.int8 - ref.int8_poids_activations).abs().max())
e = p['l1_30+int8'] - ref.fp32
from scipy.stats import wilcoxon
print(e.mean(), e.std() / 18 ** 0.5, e.min(), e.max(), (e < 0).sum(), wilcoxon(e).pvalue)
print(e.groupby('base').mean())
