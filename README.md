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
(à décompresser dans `data/`).
Le dossier `validation/` du jeu de données n'est pas utilisé : ses 301 fichiers sont des copies exactes de fichiers d'entraînement (vérifié par somme MD5).

## Objectifs
1. **Un modèle léger dès la conception** : une architecture économe en paramètres et en calcul, et un prétraitement peu coûteux (filtrage, fenêtrage, MFCC).
2. **Mesurer le coût et la compression** : taille, MACs/FLOPs, mémoire, temps d'inférence et quantification int8, avec la perte de précision qui va avec. Pruning, distillation et déploiement sur carte restent à faire.

L'objectif n'est pas d'avoir le meilleur score du challenge (environ 0,86 avec des modèles lourds), mais un bon compromis entre précision et coût.

## Pipeline
Données PhysioNet → prétraitement et fenêtres de 2,5 s → MFCC → TC-ResNet8 → comparaison avec trois autres réseaux → quantification int8 → (à faire) déploiement sur carte

## Métrique
**MAcc = (sensibilité + spécificité) / 2**, la métrique officielle du challenge : elle ne favorise pas la classe majoritaire (répondre « toujours normal » donne 0,5). On rapporte aussi l'AUC.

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
| `pcg/equilibrage.py` | poids d'équilibrage par base et par classe : tableau et figure 11 |
| `pcg/quantification.py` | quantification int8 après entraînement (BN fusionnées, poids et activations) : taille réelle et perte de MAcc en LODO |
| `pcg/litterature.py` | scores publiés selon le protocole, comparés aux nôtres (figure 9) |
| `pcg/variantes.py` | deux variantes d'entraînement testées (augmentation, adversaire) |
| `tests/` | tests |
| `scripts/` | séries d'entraînements (comparaison, variantes) |
| `results/` | résultats (`resultats.csv`, `rapport_*.csv`), figures et prédictions |
| `models/` | modèle livré et poids des entraînements de comparaison |
| `docs/rapport.docx` | **le rapport** : choix et raisons, résultats, coût de déploiement, comparaison avec la littérature |

## Ce qui a été fait

1. **Données** : 3 240 enregistrements uniques (aucun doublon dans l'entraînement ; le dossier `validation/` est ignoré). Déséquilibre corrigé par des poids dans la perte, sans rééchantillonnage (voir ci-dessous).
2. **Prétraitement** : 1 000 Hz, filtre 20-400 Hz, fenêtres de 2,5 s, 13 MFCC. Les fenêtres de 3 s et 5 s ne font pas mieux et coûtent plus cher.
3. **Normalisation par enregistrement** des MFCC : c'est ce qui améliore le plus le résultat entre bases (0,45 sans, 0,63 avec).
4. **Modèle** : TC-ResNet8, des convolutions 1D conçues pour l'audio embarqué (25 056 paramètres, 0,43 M MACs).
5. **Entraînement** : entropie croisée pondérée, arrêt anticipé sur une base entière de validation.
6. **Comparaison** avec trois autres réseaux (Rubin, Noman, Deng), entraînés exactement de la même façon.
7. **Coût et quantification** : taille, FLOPs, mémoire, temps ; quantification int8 mesurée.
8. **Variantes** (augmentation, entraînement adversaire) : aucune n'améliore le LODO, la référence est gardée.

### Déséquilibre des données

20,5 % d'anormaux au total, de 9 % (base e) à 77 % (base c). Chaque enregistrement pèse 1 / (enregistrements de son groupe base × classe), et chaque groupe pèse 1. Pour le modèle livré, les anormaux sont 13 % des enregistrements mais 50 % du poids. Effet sur le MAcc : négligeable (+0,002).

![Équilibrage](results/figures/11_equilibrage.png)

## Résultats

Moyenne sur 3 graines, calcul par enregistrement.

| Découpage | MAcc | Sensibilité | Spécificité | AUC |
|---|---|---|---|---|
| Plis aléatoires (5 plis) | 0,818 | 0,779 | 0,856 | 0,913 |
| Une base entière en test (LODO) | 0,642 | 0,687 | 0,597 | 0,709 |

Le score en plis aléatoires est optimiste : sans identifiant patient, un même patient peut être dans le train et le test. Le LODO est la mesure de référence. Le modèle de départ y était au hasard (0,506) ; la normalisation par enregistrement le fait passer à 0,642. L'algorithme des organisateurs obtient 0,59.

![MAcc des quatre réseaux dans les deux protocoles](results/figures/1_protocoles.png)

**Comparaison des réseaux** (même procédure pour tous) :

| Réseau | Paramètres | MAcc plis aléatoires | MAcc LODO | AUC LODO |
|---|---|---|---|---|
| **TC-ResNet8** | 25 056 | 0,818 | **0,642** | 0,709 |
| Deng (CRNN) | 38 193 | 0,808 | 0,585 | 0,644 |
| Noman (CNN 2D) | 23 473 | 0,791 | 0,589 | 0,655 |
| Rubin (CNN 2D), pas 3e-4 | 9 361 | 0,723 | 0,570 | 0,588 |

En LODO, TC-ResNet8 gagne sur les 6 bases contre Deng et Noman (écart moyen +0,05) avec 4 à 5 fois moins de calcul. Après correction pour trois comparaisons, la différence n'est pas significative à 5 % (p = 0,09). Rubin (réentraîné avec un pas de 3e-4, car avec 1e-3 il s'effondrait) est le seul moins coûteux (0,21 M de MACs), mais il perd 0,07 de MAcc.

![MAcc en LODO base par base](results/figures/2_lodo_par_base.png)

## Légèreté et coût : TC-ResNet8 face aux autres

Réponse au retour de l'enseignant, détaillée dans `docs/rapport.docx` (sections 5 à 7). `bash scripts/lancer_cout.sh` régénère les mesures sans réentraîner.

| Mesure | TC-ResNet8 | Deng | Noman | Rubin |
|---|---|---|---|---|
| Paramètres | 25 056 | 38 193 | 23 473 | 9 361 |
| Poids int8 (Ko) | 24,5 | 37,3 | 22,9 | 9,1 |
| MACs (M) / FLOPs (M) | 0,43 / 0,86 | 1,75 / 3,51 | 2,16 / 4,32 | 0,21 / 0,41 |
| Activations max int8 (Ko) | 1,7 | 16,2 | 16,2 | 8,6 |
| CPU, lot de 64 (ms/fenêtre) | 0,32 | 0,82 | 0,66 | 0,30 |
| MAcc LODO | 0,642 | 0,585 | 0,589 | 0,570 |

Temps mesurés sur PC (un thread), pas sur carte. En lot de 1 les réseaux sont du même ordre (1 à 3 ms, Python domine) ; en lot de 64, TC-ResNet8 est 2,1 à 2,6 fois plus rapide que Noman et Deng. FLOPs recoupés avec `torch.utils.flop_counter` (qui ignore la LSTM de Deng).

![Précision et coût](results/figures/6_cout_deploiement.png)

**Quantification int8** (`pcg/quantification.py`, sur les 18 modèles LODO) :

| Variante | MAcc LODO | Écart avec fp32 |
|---|---|---|
| fp32 | 0,634 | - |
| Poids int8 | 0,635 | +0,001 ± 0,002 |
| Poids + activations int8 | 0,636 | +0,002 ± 0,003 |

Aucune perte mesurable. Le fichier int8 réel (`models/tcresnet8_int8.pt`) fait 34,5 Ko : 24,5 Ko de poids plus les échelles, les biais et la normalisation en float32. La quantification est simulée (pas de noyaux entiers) : elle donne la perte de précision, pas la latence sur carte.

**Littérature** : dix articles comparés selon leur protocole d'évaluation, dont Ji 2024, Werner 2024 et Hassanuzzaman 2025 (Deng exclu : texte inaccessible). Même protocole que Clifford et al. : LODO 0,642 contre 0,59. Environ 25 K paramètres contre 12,4 M pour le CNN de Rubin sur la même entrée. Détails : `results/litterature.csv`.

![Scores publiés selon le protocole](results/figures/9_litterature.png)

<<<<<<< HEAD
## Limites

- 3 240 enregistrements ici contre 3 153 annoncés dans le sujet (87 de plus dans la base e, non expliqués). Pas d'identifiant patient.
- Résultat modeste en LODO : la base f est classée presque entièrement « anormale », a et b restent autour de 0,6, c (31 enregistrements) et d (55) sont très instables.
- Le modèle livré n'a pas de vrai test et sa sensibilité est de 0,41 au seuil 0,5.
- Les réglages ont été faits en LODO sur ces mêmes bases : le résultat est un peu optimiste.
- Mesures de coût sur PC uniquement ; quantification simulée.
- Le prétraitement (filtre sur le signal entier, normalisation par enregistrement) devra être adapté pour tourner au fil de l'eau sur la carte.
- Reste à faire : pruning, distillation, déploiement sur carte.
=======
>>>>>>> origin/main

## Livrables
Rapport (`docs/rapport.docx`), code source documenté et reproductible, présentation orale avec démonstration.
