# Classification de sons cardiaques (PCG) avec un petit réseau
> Formation : Master 2 Ingénierie en Intelligence Artificielle - Université Paris 8  | Module : Optimisation des modèles
>

## Membres du groupe

<table>
  <tr>
    <th colspan="3" align="center">Membres du groupe</th>
  </tr>
  <tr>
    <td align="center">ANTON NELCON Steve</td>
    <td align="center">MOULAI HACENE Rania</td>
    <td align="center">LIMACHE Adrien</td>
  </tr>
</table>

## Présentation du projet

Les maladies cardiovasculaires sont la première cause de mortalité dans le monde.
Le phonocardiogramme (PCG) enregistre les vibrations sonores produites par l'activité
mécanique du cœur : c'est un moyen de dépistage non invasif, très peu coûteux, qui
nécessite seulement un capteur simple (microphone ou piézoélectrique). Il est donc bien
adapté à un dispositif portable et autonome pouvant servir de premier filtre avant
orientation vers un cardiologue, notamment dans les zones à ressources médicales limitées.

Ce projet vise à classer des enregistrements PCG en **normal / anormal** avec un modèle
suffisamment léger pour tourner sur une cible embarquée à faibles ressources
(microcontrôleur de type ARM Cortex-M, ESP32, Raspberry Pi Pico ou Raspberry Pi).

## Données

Base **PhysioNet/CinC Challenge 2016** (Clifford et al., *Classification of normal/abnormal
heart sound recordings*, Computing in Cardiology 2016) : 3 240 enregistrements répartis en 6 bases (a à f).

**Lien du téléchargement** : https://physionet.org/content/challenge-2016/1.0.0/
(à décompresser dans `data/`)

## Objectifs
1. **Modèle léger dès la conception** : choisir une architecture économe en paramètres
   et en calcul, et optimiser le prétraitement (filtrage, fenêtrage, MFCC) pour limiter
   le coût en amont.
2. **Compression et déploiement embarqué** : appliquer des techniques de compression
   (quantification, pruning, distillation, factorisation à faible rang), mesurer leur impact
   sur la précision, la mémoire et la latence, puis comparer aux travaux de l'état de l'art.

## Pipeline
Données PhysioNet → Prétraitement et segmentation → Modèle léger → Comparaison avec d'autres modèles
→ Compression → Déploiement embarqué

## Métrique
Modified Accuracy : **MAcc = (sensibilité + spécificité) / 2**, métrique officielle du
challenge. Le meilleur score du challenge avoisine 0,86. On rapporte aussi l'AUC.

## Utilisation

```bash
pip install -r requirements.txt
python -m pcg.mfcc                              # calcule les MFCC (une seule fois)
python -m pcg.train --pli lodo_b                # entraîne et teste sur un pli
python -m pcg.train --modele deng --pli lodo_b  # autre réseau (rubin, noman, deng)
python -m pcg.train --pli tout                  # modèle final -> models/meilleur_modele.pt
python -m pcg.rapport                           # tableaux de résultats -> results/rapport_*.csv
python -m pcg.figures                           # schémas -> results/figures/
python -m pcg.predire fichier.wav               # normal ou anormal pour un enregistrement
python -m pytest                                # tests
```

Plis possibles : `strat_0` à `strat_4` (aléatoires) ou `lodo_a` à `lodo_f` (une base entière en test).
Chaque exécution ajoute une ligne à `results/resultats.csv`.

## Les fichiers

| Élément | Rôle |
|---|---|
| `pcg/donnees.py` | lit la base et fabrique les plis |
| `pcg/mfcc.py` | signal vers MFCC (13 × 75 par fenêtre de 2,5 s) |
| `pcg/modele.py` | TC-ResNet8 (25 056 paramètres, 0,43 M MACs) et les trois réseaux de comparaison |
| `pcg/train.py` | entraînement et métriques (MAcc, sensibilité, spécificité, AUC) |
| `pcg/predire.py` | prédiction à partir d'un fichier .wav |
| `pcg/rapport.py`, `pcg/figures.py` | tableaux et schémas des résultats |
| `pcg/cout.py` | taille, MACs/FLOPs, mémoire, temps d'inférence des quatre réseaux (figure 6) |
| `pcg/analyse.py` | calcul par couche (figure 7) et tests statistiques appariés (figure 8) |
| `pcg/metriques.py` | matrice de confusion, AUPRC, IC bootstrap en LODO et test des fenêtres sur le modèle final (figure 10) |
| `pcg/litterature.py` | scores publiés selon le protocole, comparés aux nôtres (figure 9) |
| `pcg/variantes.py` | deux variantes d'entraînement testées (augmentation, adversaire) |
| `tests/` | tests |
| `scripts/` | séries d'entraînements (comparaison, variantes) |
| `results/` | résultats (`resultats.csv`, `rapport_*.csv`), figures et prédictions |
| `models/` | modèle livré et poids des entraînements de comparaison |
| `docs/rapport.docx` | **le rapport unique** : choix et raisons, résultats, coût de déploiement, comparaison avec la littérature |

## Ce qui a été fait

1. **Prétraitement** : 1 000 Hz, filtre 20-400 Hz (bande des bruits du cœur), fenêtres de 2,5 s, 13 MFCC.
   Les fenêtres de 3 s et 5 s donnent un résultat équivalent pour un coût plus élevé : 2,5 s est gardé.
2. **Normalisation par enregistrement** des MFCC : c'est l'élément qui améliore le plus le résultat entre bases (0,45 sans, 0,63 avec).
3. **Modèle** : TC-ResNet8, un réseau de convolutions 1D conçu pour l'audio embarqué (25 056 paramètres, 0,43 M MACs).
4. **Entraînement** : entropie croisée pondérée par base, classe et enregistrement, arrêt anticipé sur une base entière de validation.
5. **Comparaison avec trois autres réseaux** (Rubin, Noman, Deng) entraînés exactement de la même façon : mêmes données, plis, graines et optimiseur.
6. **Variantes testées** pour améliorer le LODO (augmentation, entraînement adversaire) : aucune ne l'améliore, la référence est conservée.

## Résultats

Moyenne sur 3 graines, calcul par enregistrement.

| Découpage | MAcc | Sensibilité | Spécificité | AUC |
|---|---|---|---|---|
| Plis aléatoires (5 plis) | 0,818 | 0,779 | 0,856 | 0,913 |
| Une base entière en test (LODO) | 0,642 | 0,687 | 0,597 | 0,709 |

Le score en plis aléatoires est optimiste : la base ne fournit pas d'identifiant patient, donc un même patient peut être à la fois dans le train et dans le test.
Le LODO est la mesure de référence : le modèle de départ y était au hasard (0,506), la normalisation par enregistrement le fait passer à 0,642.
Les organisateurs du challenge obtiennent 0,59 avec ce découpage.

**Comparaison des réseaux** (même procédure pour tous) :

| Réseau | Paramètres | MAcc plis aléatoires | MAcc LODO | AUC LODO |
|---|---|---|---|---|
| **TC-ResNet8** | 25 056 | 0,818 | **0,642** | 0,709 |
| Deng (CRNN) | 38 193 | 0,808 | 0,585 | 0,644 |
| Noman (CNN 2D) | 23 473 | 0,791 | 0,589 | 0,655 |
| Rubin (CNN 2D), pas 3e-4 | 9 361 | 0,723 | 0,570 | 0,588 |

En LODO, TC-ResNet8 gagne sur chacune des 6 bases contre Deng et Noman (écart moyen +0,05), avec 4 à 5 fois moins de calcul ; une fois corrigée pour trois comparaisons, la différence n'est pas significative à 5 % (p corrigé = 0,09). Rubin, ré-entraîné avec un pas d'apprentissage de 3e-4 (choisi sur la validation ; avec 1e-3 il s'effondrait), est le seul réseau moins coûteux que TC-ResNet8 (0,21 M de MACs) mais perd 0,07 de MAcc en LODO. Détail dans `docs/rapport.docx` et `results/figures/`.

## Justification de TC-ResNet8 : coût, statistiques, littérature

Réponse au retour de l'enseignant, détaillée dans **`docs/rapport.docx`** (sections 5 à 7).
`bash scripts/lancer_cout.sh` régénère les mesures, tests et figures sans réentraîner.

| Question | Réponse | Où |
|---|---|---|
| Taille et paramètres | 25 056 paramètres, ≈ 24,5 Ko en int8 (98 Ko en fp32) | `results/cout_modeles.csv` |
| FLOPs | 0,43 M MACs = 0,86 M FLOPs, 4 à 5 fois moins que Deng et Noman ; recoupé avec `torch.utils.flop_counter` | figure 6 |
| Mémoire vive | ≈ 1,7 Ko d'activations (int8), contre 8 à 16 Ko pour les réseaux 2D | `cout_modeles.csv` |
| Temps d'inférence | 0,15 ms par fenêtre (lot de 64, PC, un thread), 3,5 à 4 fois plus vite que Deng et Noman ; en lot de 1 (≈ 1,3 ms) l'écart disparaît (temps dominé par Python). Temps de PC, pas de carte | figure 6 |
| D'où vient le calcul | Deux couches 2D de Deng et Noman pèsent plus que tout TC-ResNet8 | figure 7 |
| L'avantage est-il réel ? | LODO : 6 bases sur 6, écart +0,05, Wilcoxon p = 0,031 (p = 0,06 après Bonferroni, donc pas significatif à 5 %). Plis aléatoires : pas de différence significative. Conclusion : précision comparable ou meilleure pour un coût bien moindre | `results/tests_appaires.csv`, figure 8 |
| Littérature | Dix articles lus (Clifford, Potes, Rubin, Nilanon, Langley, Noman, Choi, et les récents Ji 2024, Werner 2024, Hassanuzzaman 2025) ; Deng exclu (texte inaccessible). Même protocole que Clifford : LODO 0,642 contre 0,59 pour l'algorithme d'exemple. ≈ 25 K paramètres contre ≈ 12,4 M pour le CNN de Rubin sur la même entrée | `results/litterature.csv`, figure 9 |

Limites : temps mesurés sur PC uniquement ; comparaison avec les articles limitée à 2016-2020 et qualitative (protocoles différents).

## Limites

- 3 240 enregistrements ici, contre 3 153 annoncés dans le sujet (écart de 87 dans la base e, non expliqué). Pas d'identifiant patient.
- Le résultat reste modeste : la base f est classée presque entièrement « anormale », a et b restent autour de 0,6, et les bases c (31 enregistrements) et d (55) sont très instables.
- Le modèle livré n'a pas de vrai test et sa sensibilité est de 0,41 au seuil 0,5.
- Les réglages ont été faits en LODO sur ces mêmes bases : le résultat est un peu optimiste.
- Le prétraitement (filtre sur le signal entier, normalisation par enregistrement) devra être adapté pour tourner au fil de l'eau sur la carte.
- Reste à faire : compression, déploiement sur la carte.

## Livrables
Papier scientifique (format IMRaD), code source documenté et reproductible,
présentation orale avec démonstration.
