# Classification de sons cardiaques (PCG) avec un petit réseau
> Formation : Master 2 Ingénierie en Intelligence Artificielle - Université Paris 8  | Module : Optimisation des modèles

<p align="center">
  <img src="results/figures/23_interface_accueil.png" alt="Page d'ouverture de l'interface PCG — TC-ResNet8" width="840"/><br/>
  <sub><b>Page d'ouverture de l'interface de démonstration</b> — tracé cardiaque animé, accès rapide au démonstrateur et crédits du projet</sub>
</p>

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
2. **Mesurer le coût et la compression** : taille, MACs/FLOPs, mémoire, temps d'inférence, effet de la profondeur, comparaison avec d'autres familles de modèles, quantification (int8 puis mixte 2 à 8 bits), distillation et décision anticipée, avec la perte de précision qui va avec. Pruning et déploiement sur carte restent à faire.

L'objectif n'est pas d'avoir le meilleur score du challenge (environ 0,86 avec des modèles lourds), mais un bon compromis entre précision et coût.

## Pipeline
Données PhysioNet → prétraitement et fenêtres de 2,5 s → MFCC → TC-ResNet8 → comparaison avec d'autres réseaux et d'autres familles de modèles → profondeur, distillation, quantification, décision anticipée → (à faire) déploiement sur carte

## Métrique
**MAcc = (sensibilité + spécificité) / 2**, la métrique officielle du challenge : elle ne favorise pas la classe majoritaire (répondre « toujours normal » donne 0,5). On rapporte aussi l'AUC.

## Utilisation

```bash
pip install -r requirements.txt
python -m pcg.mfcc                              # calcule les MFCC (une seule fois)
python -m pcg.train --pli lodo_b                # entraîne et teste sur un pli
python -m pcg.train --modele deng --pli lodo_b  # autre réseau (voir pcg/modele.py : rubin, noman, deng, tcresnet4..12, mlp, cnn1d, gru, transformeur)
python -m pcg.train --pli tout                  # modèle final -> models/meilleur_modele.pt
python -m pcg.figures                           # schémas -> results/figures/
bash scripts/lancer_cout.sh                     # régénère coûts, tests, figures et optimisations sans réentraîner
python -m pcg.compression --profil              # profilage élagage (torch.nn.utils.prune) + int8/mixte sans data/
bash scripts/lancer_compression.sh              # évaluation LODO complète élagage + combinaisons + export C99
python -m pcg.deploiement                       # génère le code C99 autonome dans embarque/
streamlit run app.py                            # interface web de démonstration (.wav -> fp32 / int8)
python -m pcg.predire fichier.wav               # normal ou anormal pour un enregistrement
python -m pytest                                # tests
```

Plis possibles : `strat_0` à `strat_4` (aléatoires) ou `lodo_a` à `lodo_f` (une base entière en test).
Chaque exécution ajoute une ligne à `results/resultats.csv`.

## Arborescence du projet

```text
Projet-Detection-d-anomalies-cardiaques-partir-de-signaux-PCG/
├── .gitignore
├── .streamlit/
│   └── config.toml                      # Thème et configuration de l'interface Streamlit
├── README.md                            # Documentation principale du projet
├── app.py                               # Interface web Streamlit de démonstration
├── requirements.txt                     # Dépendances Python
│
├── pcg/                                 # Package principal (prétraitement, modèles, évaluation, compression)
│   ├── __init__.py
│   ├── donnees.py                       # Chargement PhysioNet 2016, vérification MD5 et création des plis
│   ├── mfcc.py                          # Filtrage 20-400 Hz, fenêtrage 2,5 s et extraction 13 MFCC
│   ├── modele.py                        # TC-ResNet4..12, Rubin, Noman, Deng, MLP, CNN1D, GRU, Transformeur
│   ├── train.py                         # Boucle d'entraînement (pondération, arrêt anticipé, distillation)
│   ├── predire.py                       # Inférence sur un fichier .wav
│   ├── figures.py                       # Génération des figures dans results/figures/
│   ├── cout.py                          # Mesure taille, MACs/FLOPs, activations et latence
│   ├── analyse.py                       # Coût par couche et tests statistiques appariés
│   ├── metriques.py                     # Matrices de confusion, AUPRC et IC bootstrap LODO
│   ├── equilibrage.py                   # Poids d'équilibrage par base et par classe
│   ├── quantification.py                # Quantification post-entraînement int8 (Conv+BN fusionnées)
│   ├── profondeur.py                    # Étude de profondeur et comparaison multi-familles
│   ├── classiques.py                    # Régression logistique, SVM et forêt aléatoire
│   ├── distillation.py                  # Distillation TC-ResNet8 -> TC-ResNet4 / TC-ResNet6
│   ├── optimisation.py                  # Quantification mixte 2-8 bits et décision anticipée
│   ├── compression.py                   # Élagage L1/structuré (torch.nn.utils.prune) et combinaisons
│   ├── deploiement.py                   # Génération du code C99 autonome dans embarque/
│   ├── litterature.py                   # Comparaison avec les scores publiés de la littérature
│   └── variantes.py                     # Variantes d'entraînement (augmentation, adversaire)
│
├── embarque/                            # Code C99 autonome sans malloc pour microcontrôleurs
│   ├── README.md
│   ├── tcresnet8_int8.h                 # Poids int8, échelles et constantes du modèle
│   ├── tcresnet8_infer.c                # Moteur d'inférence C99
│   └── main_test.c                      # Programme de test autonome
│
├── models/                              # Poids des modèles entraînés
│   ├── meilleur_modele.pt               # Modèle TC-ResNet8 final livré (fp32)
│   ├── tcresnet8_int8.pt                # Modèle TC-ResNet8 quantifié en int8
│   └── comparaison/                     # Poids des entraînements LODO et stratifiés (117 fichiers .pt)
│
├── exemples/                            # 11 fichiers .wav prêts à tester dans app.py / predire.py
│   ├── exemple_synthetique.wav
│   ├── physionet_a0001_anormal.wav ... physionet_c0001_anormal.wav  (5 cas anormaux)
│   └── physionet_a0007_normal.wav  ... physionet_d0001_normal.wav   (5 cas normaux)
│
├── scripts/                             # Scripts shell d'expérimentation et de régénération
│   ├── lancer_ameliorations.sh
│   ├── lancer_comparaison.sh
│   ├── lancer_compression.sh
│   ├── lancer_cout.sh
│   ├── lancer_distillation.sh
│   └── lancer_profondeur_familles.sh
│
├── results/                             # Tableaux CSV, prédictions et figures générées
│   ├── resultats.csv                    # Résultats principaux des entraînements
│   ├── cout_modeles.csv, quantification*.csv, compression_profil.csv, ...
│   ├── distillation/                    # Résultats détaillés de la distillation
│   ├── profondeur/                      # Résultats par profondeur et par famille (.csv)
│   ├── predictions/                     # Probabilités par enregistrement (117 fichiers .csv)
│   └── figures/                         # 22 figures PNG utilisées dans le README et le rapport
│
├── article/                             # Article scientifique IEEE (LaTeX + PDF compilé)
│   ├── main.tex
│   ├── references.bib
│   ├── ieee.bst
│   ├── IEEE_Article_PCG_Rania_Steve_Adrien.pdf
│   ├── figures/                         # 8 figures de l'article
│   └── apercu/                          # Aperçus PNG des 12 pages (page_01.png .. page_12.png)
│
├── docs/                                # Documents du projet
│   ├── Optimisationdesmodèles-Projet.pdf
│   ├── rapport.docx
│   └── synthese_finale.md
│
└── tests/                               # Tests unitaires et de non-régression
    └── test_projet.py
```

## Les fichiers

| Élément | Rôle |
|---|---|
| `pcg/donnees.py` | lit la base et fabrique les plis |
| `pcg/mfcc.py` | signal vers MFCC (13 × 75 par fenêtre de 2,5 s) |
| `pcg/modele.py` | TC-ResNet8 (25 056 paramètres, 0,43 M MACs), TC-ResNet de 4 à 12 couches, les trois réseaux de comparaison (Rubin, Noman, Deng) et quatre autres familles (perceptron, CNN 1D sans raccourcis, GRU, transformeur) |
| `pcg/train.py` | entraînement (avec option de distillation) et métriques (MAcc, sensibilité, spécificité, AUC) |
| `pcg/predire.py` | prédiction à partir d'un fichier .wav |
| `pcg/figures.py` | schémas des résultats |
| `pcg/cout.py` | taille, MACs/FLOPs, mémoire, temps d'inférence des quatre réseaux (figure 6) |
| `pcg/analyse.py` | calcul par couche (figure 7) et tests statistiques appariés (figure 8) |
| `pcg/metriques.py` | matrice de confusion, AUPRC, IC bootstrap en LODO et test des fenêtres sur le modèle final (figure 10) |
| `pcg/equilibrage.py` | poids d'équilibrage par base et par classe : tableau et figure 11 |
| `pcg/quantification.py` | quantification int8 après entraînement (BN fusionnées, poids et activations) : taille réelle et perte de MAcc en LODO |
| `pcg/profondeur.py` | effet de la profondeur, comparaison avec les autres familles, coût et latence de tous les modèles (figures 12 et 13) |
| `pcg/classiques.py` | régression logistique, SVM et forêt aléatoire sur les mêmes fenêtres, en LODO |
| `pcg/distillation.py` | distillation de TC-ResNet8 vers TC-ResNet4 et TC-ResNet6 (figure 14) |
| `pcg/optimisation.py` | quantification mixte des poids et décision anticipée, sans réentraînement (figures 15 et 16) |
| `pcg/compression.py` | élagage (`torch.nn.utils.prune` L1 global et structuré) et combinaisons (élagage + int8/mixte + décision anticipée) |
| `pcg/deploiement.py` | export C99 autonome sans `malloc` (`embarque/tcresnet8_int8.h`, `tcresnet8_infer.c`, `main_test.c`) |
| `embarque/` | code C99 prêt pour compilation PC / ARM Cortex-M / ESP32 |
| `app.py` | interface Streamlit de démonstration à 3 onglets (Audio `.wav` `fp32`/`int8`, Compression & Embarqué C99, Évaluation LODO) |
| `pcg/litterature.py` | scores publiés selon le protocole, comparés aux nôtres (figure 9) |
| `pcg/variantes.py` | deux variantes d'entraînement testées (augmentation, adversaire) |
| `tests/` | tests |
| `scripts/` | séries d'entraînements (comparaison, variantes, profondeur et familles, distillation) et régénération des mesures (`lancer_cout.sh`) |
| `results/` | résultats (`resultats.csv`, `profondeur/`, `distillation/`, `optimisation_*.csv`), figures et prédictions |
| `models/` | modèle livré et poids des entraînements de comparaison |
| `article/` | l'article scientifique (modèle IEEEtran, en français) : `main.tex`, `references.bib`, `ieee.bst`, `figures/` |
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
9. **Profondeur et autres familles de modèles** : le MAcc plafonne dès 6 couches ; aucun des 14 autres modèles n'est significativement meilleur ou moins bon que TC-ResNet8.
10. **Distillation** : TC-ResNet4 (4 041 paramètres) passe de 0,610 à 0,635, gain non significatif.
11. **Optimisation sans réentraînement** : poids sur 3 bits en moyenne (10,7 Ko) sans perte moyenne mesurable, et décision après environ 5,6 fenêtres au lieu de 21 pour 0,009 de MAcc (borne haute, non déployable en flux).

### Déséquilibre des données

20,5 % d'anormaux au total, de 9 % (base e) à 77 % (base c). Chaque enregistrement pèse 1 / (enregistrements de son groupe base × classe), et chaque groupe pèse 1. Pour le modèle livré, les anormaux sont 13 % des enregistrements mais 50 % du poids. Effet sur le MAcc : négligeable (+0,002).

![Équilibrage](results/figures/11_equilibrage.png)

### Choix architecturaux (TC-ResNet8)

- **Convolutions temporelles 1D sur 13 MFCC** : contrairement aux CNN 2D (Rubin, Noman) qui traitent la carte MFCC comme une image, les 13 coefficients cepstraux sont vus comme des canaux d'entrée. L'axe cepstral n'étant pas invariant par translation, éviter les convolutions 2D réduit les MACs d'un facteur 4 à 5 et surtout le pic mémoire d'activations à **1,7 Ko** en int8 (contre 8,6 à 16,2 Ko en 2D).
- **Champ récepteur et invariance de phase** : la convolution d'entrée (noyau 3) suivie de 3 blocs résiduels (noyau 9, pas 2 ; canaux 10 → 15 → 20 → 30) couvre plusieurs cycles cardiaques, et le *Global Average Pooling* temporel final évite toute segmentation S1/S2.
- **Fusion Conv+BN sans perte** : toutes les convolutions utilisent `bias=False` avant `BatchNorm1d`, permettant une fusion exacte à l'inférence ; le spectre PCG utile étant sous 400 Hz, 13 MFCC (au lieu de 40) réduisent le modèle de 66 K à 25 056 paramètres.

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

### Généralisation inter-bases et analyse des erreurs

Sur les 18 modèles réentraînés pour sauvegarder les probabilités par enregistrement (`results/metriques_lodo.csv`, MAcc moyen 0,634 contre 0,642 sur les exécutions initiales, dans la variabilité GPU de ~0,03), l'analyse par base montre deux régimes d'erreur opposés liés au décalage de calibration du seuil 0,5 :

| Base | Enreg. | % anorm. | MAcc [IC 95 %] | Se | Sp | AUC | VP / FN / VN / FP |
|---|---|---|---|---|---|---|---|
| a | 409 | 71,4 | 0,601 [0,565 ; 0,629] | 0,326 | 0,875 | 0,657 | 95,3 / 196,7 / 102,3 / 14,7 |
| b | 490 | 21,2 | 0,585 [0,542 ; 0,624] | 0,737 | 0,434 | 0,668 | 76,7 / 27,3 / 167,3 / 218,7 |
| c | 31 | 77,4 | 0,794 [0,694 ; 0,886] | 0,778 | 0,810 | 0,923 | 18,7 / 5,3 / 5,7 / 1,3 |
| d | 55 | 50,9 | 0,665 [0,551 ; 0,775] | 0,762 | 0,568 | 0,726 | 21,3 / 6,7 / 15,3 / 11,7 |
| e | 2 141 | 8,5 | 0,619 [0,592 ; 0,644] | 0,601 | 0,637 | 0,676 | 110,0 / 73,0 / 1 247,3 / 710,7 |
| f | 114 | 29,8 | 0,542 [0,521 ; 0,571] | 1,000 | 0,083 | 0,600 | 34,0 / 0,0 / 6,7 / 73,3 |

- **Base `a`** : sous-prédiction ($\bar{p}_0 = 0{,}270$, $\bar{p}_1 = 0{,}396$), forte proportion de faux négatifs ($\text{Se}=0{,}326$).
- **Bases `f` et `b`** : sur-prédiction ($\bar{p}_0 = 0{,}813$, $\bar{p}_1 = 0{,}886$ sur `f`), forte proportion de faux positifs ($\text{Sp}=0{,}083$ sur `f`, $0{,}434$ sur `b`).
- **Base `e`** : 66 % des enregistrements mais 8,5 % d'anormaux ; elle génère à elle seule 69 % des faux positifs cumulés (710,7 / 1 030,3).
- Dans toutes les bases, l'AUC reste $\ge 0{,}600$ et $\bar{p}_1 > \bar{p}_0$ : la perte en LODO vient donc autant d'un **décalage de calibration inter-bases** que d'une perte de pouvoir discriminant.

## Légèreté et coût : TC-ResNet8 face aux autres

Réponse au retour de l'enseignant, détaillée dans `docs/rapport.docx` (sections 5 à 7). `bash scripts/lancer_cout.sh` régénère les mesures sans réentraîner.

| Mesure | TC-ResNet8 | Deng | Noman | Rubin |
|---|---|---|---|---|
| Paramètres | 25 056 | 38 193 | 23 473 | 9 361 |
| Poids int8 (Ko) | 24,5 | 37,3 | 22,9 | 9,1 |
| MACs (M) / FLOPs (M) | 0,43 / 0,86 | 1,75 / 3,51 | 2,16 / 4,32 | 0,21 / 0,41 |
| Activations max int8 (Ko) | 1,7 | 16,2 | 16,2 | 8,6 |
| CPU, lot de 1 (ms) | 1,7 | 1,6 | 1,2 | 0,7 |
| CPU, lot de 64 (ms/fenêtre) | 0,16 | 0,54 | 0,57 | 0,20 |
| MAcc LODO | 0,642 | 0,585 | 0,589 | 0,570 |

Temps mesurés sur PC (un thread), pas sur carte. En lot de 1 les réseaux sont du même ordre (0,7 à 1,7 ms, Python domine) ; en lot de 64, TC-ResNet8 est 3,4 à 3,6 fois plus rapide par fenêtre que Deng et Noman. Les temps d'un PC varient d'environ 30 % d'une séance à l'autre : toutes les valeurs viennent d'une même séance (`python -m pcg.profondeur --cout`). FLOPs recoupés avec `torch.utils.flop_counter` (qui ignore la LSTM de Deng).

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

## Profondeur et autres familles de modèles

Deux demandes de l'enseignant : voir l'effet de la profondeur sur la performance et le coût, et comparer avec d'autres types de modèles que des CNN sur la carte MFCC. Tout est en LODO, 6 bases x 3 graines = 18 exécutions par modèle, même procédure que TC-ResNet8. Lancement : `bash scripts/lancer_profondeur_familles.sh` et `python -m pcg.classiques` (plusieurs heures sur CPU), puis `python -m pcg.profondeur --cout` (CPU libre) pour les tableaux, les tests et les figures 12 et 13.

**Profondeur de TC-ResNet** (1 à 5 blocs résiduels, 2 couches par bloc) :

| Couches | Paramètres | MACs (M) | CPU lot 1 (ms) | Enregistrement entier (ms) | MAcc LODO |
|---|---|---|---|---|---|
| 4 | 4 041 | 0,16 | 0,6 | 21 | 0,610 ± 0,058 |
| 6 | 10 766 | 0,29 | 1,0 | 27 | 0,641 ± 0,085 |
| **8 (livré)** | 25 056 | 0,43 | 1,7 | 41 | **0,642** ± 0,089 |
| 10 | 51 706 | 0,56 | 1,9 | 43 | 0,640 ± 0,115 |
| 12 | 94 516 | 0,69 | 2,3 | 50 | 0,632 ± 0,126 |

![Effet de la profondeur](results/figures/12_profondeur.png)

Le MAcc plafonne dès 6 couches (4 couches perdent 0,03, non significatif : p = 0,062), alors que paramètres, calcul et latence continuent de croître. TC-ResNet6 fait aussi bien que TC-ResNet8 avec 2,3 fois moins de paramètres.

**Autres familles de modèles** (classiques : 78 statistiques par fenêtre, sans réglage) :

| Modèle | Paramètres | MACs (M) | CPU lot 1 (ms) | Enreg. (ms) | MAcc LODO |
|---|---|---|---|---|---|
| CNN 1D sans raccourcis | 23 876 | 0,41 | 1,0 | 28 | 0,651 ± 0,108 |
| **TC-ResNet8** | 25 056 | 0,43 | 1,7 | 41 | 0,642 ± 0,089 |
| Régression logistique | 79 | < 0,01 | 0,7 | 23 | 0,624 ± 0,122 |
| GRU | 10 881 | 0,78 | 9,5 | 177 | 0,624 ± 0,063 |
| Transformeur | 19 777 | 0,31 | 1,3 | 32 | 0,602 ± 0,106 |
| SVM (noyau gaussien) | 748 446 | 0,74 | 2,6 | 55 | 0,597 ± 0,070 |
| Noman | 23 473 | 2,16 | 1,2 | 31 | 0,589 ± 0,069 |
| Deng | 38 193 | 1,75 | 1,6 | 38 | 0,585 ± 0,075 |
| Perceptron | 24 145 | 0,02 | 0,2 | 14 | 0,574 ± 0,052 |
| Rubin | 9 361 | 0,21 | 0,7 | 23 | 0,570 ± 0,104 |
| Forêt aléatoire | 144 684 | < 0,01 | 15,5 | 282 | 0,544 ± 0,054 |

![Toutes les familles](results/figures/13_familles.png)

Aucun modèle n'est significativement différent de TC-ResNet8 (14 comparaisons, plus petit p corrigé = 0,44). Le même réseau sans raccourcis résiduels fait autant (0,651), une régression logistique à 79 paramètres atteint 0,624, et le réseau récurrent (0,624) est 6 fois plus lent en lot de 1. L'intérêt de TC-ResNet8 est donc son profil de coût (activation maximale de 1,7 Ko, 41 ms par enregistrement), pas son score. La régression logistique et le SVM sont déterministes (6 exécutions) ; le SVM est entraîné sur 12 000 fenêtres tirées au hasard. Détails : `results/profondeur_resultats.csv`, `results/profondeur_cout.csv`.

## Distillation

Un petit réseau (l'élève) apprend à la fois les vraies étiquettes et les probabilités d'un plus gros (le professeur) : perte = 0,5 x BCE(étiquettes) + 0,5 x T² x BCE(scores adoucis), avec T = 2 (valeurs fixées avant les essais, non réglées). Le professeur est la moyenne des 3 TC-ResNet8 déjà entraînés sur le même pli LODO (ils n'ont pas vu la base de test). Lancement : `bash scripts/lancer_distillation.sh` (nécessite `models/comparaison/lodo_*_g1*.pt`), puis `python -m pcg.distillation`.

| Élève | Paramètres | Sans distillation | Avec distillation | Gain | Bases meilleures | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| TC-ResNet4 | 4 041 | 0,610 ± 0,058 | 0,635 ± 0,084 | +0,025 | 5/6 | 0,094 |
| TC-ResNet6 | 10 766 | 0,641 ± 0,085 | 0,650 ± 0,103 | +0,010 | 3/6 | 0,84 |

![Effet de la distillation](results/figures/14_distillation.png)

Le professeur fait 0,651 (les mêmes modèles seuls : 0,634). TC-ResNet4 distillé (0,635) se rapproche de TC-ResNet8 (0,642) avec 6,2 fois moins de paramètres, mais le gain n'est pas significatif (p = 0,094) et vient surtout de la petite base c (31 enregistrements). Piste prometteuse, pas démontrée. Détails : `results/distillation_resultats.csv`.

## Optimisation sans réentraînement : quantification mixte et décision anticipée

Deux optimisations testées sur les 18 modèles LODO déjà entraînés (`python -m pcg.optimisation`, résultats dans `results/optimisation_*.csv`).

**1. Quantification mixte des poids.** Chaque couche reçoit 2 à 8 bits sous un budget de taille. La sensibilité d'une couche est l'erreur du score de sortie quand elle seule est quantifiée (512 fenêtres d'entraînement, aucune étiquette ni donnée de test) ; une allocation gloutonne retire des bits aux couches les moins sensibles.

| Configuration | Fichier (Ko) | Bits moyens | MAcc LODO | Différence avec fp32 (pire exécution) |
|---|---|---|---|---|
| fp32 | 97,9 | 32 | 0,634 | - |
| Uniforme 8 bits | 25,7 | 8,0 | 0,635 | +0,001 (-0,018) |
| Uniforme 6 bits | 19,7 | 6,0 | 0,635 | +0,000 (-0,033) |
| Uniforme 4 bits | 13,6 | 4,0 | 0,629 | -0,005 (-0,056) |
| Uniforme 3 bits | 10,6 | 3,0 | 0,624 | -0,010 (-0,152) |
| Uniforme 2 bits | 7,6 | 2,0 | 0,508 | -0,127 (-0,324) |
| Mixte, budget 16 Ko | 15,8 | 4,7 | 0,635 | +0,000 (-0,041) |
| Mixte, budget 13 Ko | 12,7 | 3,7 | 0,627 | -0,007 (-0,042) |
| Mixte, budget 11 Ko | 10,7 | 3,0 | 0,632 | -0,002 (-0,060) |
| Mixte, budget 9 Ko | 8,8 | 2,4 | 0,622 | -0,012 (-0,095) |
| Mixte, budget 8,5 Ko | 8,3 | 2,2 | 0,582 | -0,052 (-0,223) |

![Quantification mixte](results/figures/15_quantification_mixte.png)

Les poids descendent à 3 bits en moyenne sans perte moyenne mesurable. Avec un budget de 11 Ko (3,0 bits en moyenne), le MAcc est de 0,632, soit -0,002 par rapport au float32 (écart-type des différences appariées 0,041). Le fichier fait 10,7 Ko, 2,4 fois moins que l'int8 uniforme (25,7 Ko). Attention : le pire cas sur les 18 exécutions est -0,060, donc quelques modèles sont dégradés. Écart de +0,008 pour une dispersion de 0,07 : c'est dans le bruit. En revanche elle permet de descendre plus bas : à 9 Ko (2,4 bits), le MAcc reste à 0,622, comme 3 bits uniformes pour 17 % de fichier en moins, alors que 2 bits partout s'effondrent (0,508). Sous 9 Ko la précision chute aussi (0,582 à 8,5 Ko). Les plus grosses couches (celles du dernier bloc, plus de la moitié des poids) descendent à 2 bits ; la couche d'entrée, la couche de sortie et les premiers raccourcis gardent 3,5 à 4 bits. Limites : quantification simulée, poids seulement (les activations en int8 n'ont pas fait perdre de précision, section 5.3), et le coût de lecture de poids sur 2 ou 3 bits sur un microcontrôleur n'est pas mesuré (pas d'instruction native).

**2. Décision anticipée.** Les fenêtres d'un enregistrement (17,5 en moyenne) sont traitées dans l'ordre ; on s'arrête dès que la moyenne courante des probabilités s'écarte assez de 0,5. Le nombre minimal de fenêtres et la marge sont choisis sur la base de validation. Deux normalisations : complète (tout l'enregistrement, borne haute) et causale (fenêtres déjà vues, déployable).

| Normalisation | MAcc, toutes les fenêtres | MAcc, règle anticipée | Fenêtres (moyenne) | Temps estimé (ms) | Écart |
|---|---|---|---|---|---|
| Complète (borne haute) | 0,634 | 0,625 | 21,0 -> 5,6 | 48 -> 16 | -0,009 |
| Causale (déployable) | 0,620 | 0,599 | 21,0 -> 3,4 | 48 -> 12 | -0,022 |

![Décision anticipée](results/figures/16_decision_anticipee.png)

5,6 fenêtres au lieu de 21,0 (73 % de moins ; moyenne pondérée par base, d'où 21,0 fenêtres et 48 ms contre 17,5 fenêtres et 41 ms dans les tableaux précédents), MAcc 0,625 au lieu de 0,634 (-0,009, écart-type 0,024). Temps estimé d'un enregistrement : 48 ms -> 16 ms ; le filtrage du signal entier (5 ms) reste. Elle utilise les statistiques de tout l'enregistrement. Avec la normalisation causale (statistiques des fenêtres déjà vues), le MAcc baisse déjà de 0,014 avec toutes les fenêtres (0,620), puis de 0,022 avec la règle (0,599 avec 3,4 fenêtres, environ 12 ms). Par rapport au modèle de référence, la version déployable perd 0,036 (écart-type 0,042, pire exécution -0,164). Les modèles n'ont pas été réentraînés avec la normalisation causale (une partie de la perte vient de là). Le filtrage du signal est fait dans les deux sens sur l'enregistrement entier : une version en flux demanderait un filtre causal, non testé. Les temps sont ceux d'un PC.

## Compression du modèle : techniques, comparatifs et meilleur résultat

Pour faire tenir le modèle sur un microcontrôleur (Flash et SRAM limitées) tout en gardant le meilleur MAcc en LODO, cinq familles de compression ont été étudiées, seules puis combinées (`pcg/compression.py`, `pcg/quantification.py`, `pcg/optimisation.py`, `pcg/distillation.py`) :

1. **Réduction de profondeur** : passage de TC-ResNet8 (3 blocs résiduels) à **TC-ResNet6** (2 blocs) ou **TC-ResNet4** (1 bloc). Cela réduit à la fois les paramètres, la Flash et les MACs.
2. **Distillation de connaissances** : un ensemble de 3 TC-ResNet8 (professeur) transfère ses probabilités adoucies ($T=2$) vers TC-ResNet4 ou TC-ResNet6 (élève), pour compenser la perte de capacité.
3. **Quantification post-entraînement (PTQ `int8` et mixte 2–8 bits)** : fusion Conv+BatchNorm puis passage des poids en `int8` (25,7 Ko) ou en précision mixte guidée par sensibilité (10,7 Ko à 3 bits en moyenne) sans réentraînement.
4. **Élagage (`torch.nn.utils.prune`) et combinaisons** : élagage global non structuré par magnitude L1 (`global_unstructured`) et élagage structuré de filtres (`ln_structured` sur les convolutions internes des blocs), combinés avec la quantification `int8` ou mixte (`python -m pcg.compression --profil`).
5. **Décision anticipée** : arrêt du calcul dès que la moyenne courante des probabilités des fenêtres s'écarte suffisamment de 0,5, réduisant le nombre de fenêtres traitées par enregistrement.

![Synthèse comparative des techniques de compression](results/figures/17_compression_synthese.png)

*(Les courbes détaillées de chaque technique figurent ci-dessus : `14_distillation.png`, `15_quantification_mixte.png` et `16_decision_anticipee.png`.)*

### Quel est le meilleur résultat ?

- **Meilleur résultat sans perte ni réentraînement (référence embarquée)** : la **quantification uniforme `int8`** obtient **0,636** de MAcc LODO ($+0{,}002$ par rapport au `fp32` à 0,634), divise la taille des poids par ~4 (**25,7 Ko** poids + échelles) et limite le pic d'activations à **1,7 Ko**. C'est la version exportée en C99 autonome dans `embarque/`.
- **Meilleur compromis global précision / taille / calcul (front de Pareto)** : **TC-ResNet6** atteint **0,641** de MAcc LODO (quasi identique à TC-ResNet8 à 0,642), avec seulement **10,5 Ko** en `int8` ($-57\,\%$ de paramètres) et **0,29 M MACs** ($-33\,\%$ de calcul).
- **Taille minimale** : **TC-ResNet4 distillé** descend à **3,9 Ko** en `int8` et **0,16 M MACs** (MAcc **0,635**, gain non significatif à $p=0{,}094$), et la **quantification mixte 3 bits** descend à **10,7 Ko** (MAcc **0,632**) sans aucun réentraînement.
- **Apport des combinaisons avec élagage** (profilage sur les 18 modèles LODO) : combiner **élagage L1 (50 % ou 70 %) + `int8`** réduit la taille compressée `zlib` de **24,8 Ko à 17,9 Ko (-28 %) et 12,8 Ko (-48,5 %)**, tandis que l'**élagage structuré (30 %) + `int8`** abaisse les MACs de **25,7 %** (319 kMACs) au prix d'une dérive des logits nécessitant un réentraînement.

## Synthèse des optimisations et adéquation embarquée

| Stratégie | Configuration | Taille poids | Calcul / Fenêtres | MAcc | Δ MAcc |
|---|---|---|---|---|---|
| Réduction de profondeur | TC-ResNet6 (2 blocs) | 10,5 Ko (int8) | 0,29 M MACs (-33 %) | 0,641 | -0,001 |
| Distillation | TC-ResNet4 distillé | 3,9 Ko (int8) | 0,16 M MACs (-63 %) | 0,635 | -0,007 |
| PTQ uniforme int8 | Poids + activations int8 | 25,7 Ko (34,5 Ko total) | 0,43 M MACs | 0,636 | +0,002 |
| PTQ mixte (2-8 bits) | Budget 11 Ko (3,0 bits moy.) | 10,7 Ko (-58 %) | 0,43 M MACs | 0,632 | -0,002 |
| Décision anticipée (complète) | k_min et marge sur val. | 25,7 Ko | 5,6 fen./enreg. (-73 %) | 0,625 | -0,009 |
| Décision anticipée (causale) | Flux déployable sans réentr. | 25,7 Ko | 3,4 fen./enreg. (-84 %) | 0,599 | -0,036 |

*Note de cohérence : 24,5 Ko correspond aux seuls poids int8 (`cout_modeles.csv`), 25,7 Ko inclut les échelles et biais float32 par canal (`optimisation_quantification.csv`), et 34,5 Ko est la taille totale du fichier `models/tcresnet8_int8.pt`.*

L'architecture 1D de TC-ResNet8 sur les 13 MFCC réduit le pic mémoire d'activations à **1,7 Ko** en int8 (5 à 10 fois moins que les CNN 2D à 8,6–16,2 Ko) tout en permettant la fusion exacte Conv+BN (`bias=False`). Sur cible embarquée (ARM Cortex-M4/M7, ESP32), le prétraitement (filtrage 5,05 ms + MFCC 0,29 ms/fenêtre) constitue un plancher incompressible d'environ 10 ms par enregistrement.

## Contributions scientifiques et discussion

1. **Évaluation stricte sans fuite** : quantification de l'écart entre validation aléatoire (0,818) et LODO strict (0,642), avec vérification MD5 de l'absence de doublons entre entraînement et test.
2. **Banc d'essai multi-familles (15 modèles)** : démonstration statistiquement testée (Wilcoxon apparié + Bonferroni) que les CNN 1D temporels (TC-ResNet8/6, CNN 1D) offrent le meilleur profil coût/latence/mémoire (1,7 Ko d'activations, 41 ms/enreg. contre 177 ms pour GRU).
3. **Rôle et limites de la normalisation** : la normalisation par enregistrement apporte +0,136 de MAcc en LODO, mais laisse subsister une signature de source (0,57) et un décalage de calibration du seuil 0,5 entre bases (faux négatifs sur `a`, faux positifs sur `f` et `b`).
4. **Compromis clinique et front de Pareto** : sur le front précision-coût se détachent la régression logistique (79 params, 0,624), TC-ResNet6 (10,8 K params, 0,641), TC-ResNet8 (25,1 K params, 0,642) et CNN 1D sans raccourcis (23,9 K params, 0,651). Le choix du seuil de décision reste un arbitrage applicatif entre faux négatifs et fausses alertes.

## Limites

- 3 240 enregistrements ici contre 3 153 annoncés dans le sujet (87 de plus dans la base e, non expliqués). Pas d'identifiant patient.
- Résultat modeste en LODO : la base f est classée presque entièrement « anormale », a et b restent autour de 0,6, c (31 enregistrements) et d (55) sont très instables.
- Le modèle livré n'a pas de vrai test et sa sensibilité est de 0,41 au seuil 0,5.
- Les réglages ont été faits en LODO sur ces mêmes bases : le résultat est un peu optimiste.
- Mesures de coût sur PC uniquement ; quantification simulée.
- Le prétraitement (filtre sur le signal entier, normalisation par enregistrement) devra être adapté pour tourner au fil de l'eau sur la carte.
- Reste à faire : confirmer l'élagage + combinaisons sur le jeu complet (`bash scripts/lancer_compression.sh` avec `data/`), distillation confirmée sur plus de données, version en flux (filtre et normalisation causaux), profilage matériel sur carte (`embarque/`).

## Interface de démonstration

Une interface web locale ([`app.py`](app.py), configurée avec [`.streamlit/config.toml`](.streamlit/config.toml)) permet de tester le modèle livré (`models/meilleur_modele.pt`) en comparant en direct **TC-ResNet8 `fp32`** et **`int8`**. Elle inclut un favicon SVG cardiaque personnalisé, une page d'ouverture animée (avec crédits du projet et nom du module) et **3 onglets** :

- **Démonstration Audio (`.wav`)** : barre latérale avec choix de la source audio, seuil de décision, simulation de **décision anticipée** (*N* fenêtres) et activation/désactivation de la **normalisation MFCC par enregistrement** ; lecteur audio normalisé, bandeau de verdict coloré (`NORMAL` / `ANORMAL`), cartes d'indicateurs avec infobulles (`?`), jauge de score `int8`, et 5 graphiques commentés (signal filtré, probabilités par fenêtre, spectre `20–400 Hz`, enveloppe des battements et carte MFCC).
- **Compression & Embarqué (C99)** : synthèse des techniques de compression, graphiques interactifs de taille mémoire (`ko_brut` vs `ko_zlib`) et de coût de calcul (`MACs`), et tableau détaillé issu de `results/compression_profil.csv`.
- **Évaluation & Généralisation (LODO)** : graphique interactif et tableau des métriques par base PhysioNet (`a` à `f`) issus de `results/metriques_lodo.csv`, accompagnés des figures d'ablation et de comparaison entre familles d'architectures.

**Comment lancer la démonstration étape par étape :**

1. **Se placer dans le dossier du projet** :
```bash
cd Projet-Detection-d-anomalies-cardiaques-partir-de-signaux-PCG
```

2. **Lancer l'interface web Streamlit** :
```bash
streamlit run app.py
```
> **En cas d'erreur au lancement** (`ModuleNotFoundError: No module named 'torch'` ou `streamlit n'est pas reconnu`), cela signifie que le terminal utilise le Python système au lieu de l'environnement virtuel où les dépendances (`torch`, `streamlit`, etc.) sont installées. Activez votre environnement virtuel avant de lancer `streamlit run app.py`, ou appelez directement son interpréteur Python :
> ```bash
> # Windows (PowerShell)
> <chemin_vers_votre_venv>\Scripts\python.exe -m streamlit run app.py
> # Exemple :
> C:\Users\anton\.venvs\cv\Scripts\python.exe -m streamlit run app.py
>
> # Linux / macOS
> <chemin_vers_votre_venv>/bin/python -m streamlit run app.py
> ```

3. **Ouvrir l'interface dans votre navigateur** :
- Page d'ouverture : `http://localhost:8501`
- Ou ouvrir directement un enregistrement dans le démonstrateur (exemples) :
  - Anormal : `http://localhost:8501/?exemple=physionet_a0001_anormal.wav`
  - Normal : `http://localhost:8501/?exemple=physionet_a0007_normal.wav`

4. **Autres commandes utiles (en ligne de commande)** :
```bash
# Tester la prédiction sans interface (nécessite data/)
python -m pcg.predire exemples/physionet_a0001_anormal.wav
python -m pcg.predire exemples/physionet_a0007_normal.wav

# Tester l'élagage + quantification sans data/
python -m pcg.compression --profil

# Générer et compiler le code C99 embarqué (sans malloc)
python -m pcg.deploiement
gcc -O2 -Wall -Wextra embarque/tcresnet8_infer.c embarque/main_test.c -lm -o test_embarque
./test_embarque
```

**Fichiers de test prêts à l'emploi dans [`exemples/`](exemples/)** (11 fichiers `.wav` sélectionnables directement depuis la barre latérale, en plus du téléversement libre de `.wav`) :
- **5 enregistrements réels PhysioNet 2016 anormaux (`label = 1`)** :
  - [`exemples/physionet_a0001_anormal.wav`](exemples/physionet_a0001_anormal.wav) — base `a` (**ANORMAL** : `fp32 = 0,5185`, `int8 = 0,5137`)
  - [`exemples/physionet_a0002_anormal.wav`](exemples/physionet_a0002_anormal.wav) — base `a` (**ANORMAL** : `fp32 = 0,917`, `int8 = 0,916`)
  - [`exemples/physionet_a0006_anormal.wav`](exemples/physionet_a0006_anormal.wav) — base `a` (**ANORMAL** : `fp32 = 0,884`, `int8 = 0,884`)
  - [`exemples/physionet_a0014_anormal.wav`](exemples/physionet_a0014_anormal.wav) — base `a` (**ANORMAL** : `fp32 = 0,930`, `int8 = 0,931`)
  - [`exemples/physionet_c0001_anormal.wav`](exemples/physionet_c0001_anormal.wav) — base `c` (**ANORMAL** : `fp32 = 0,702`, `int8 = 0,701`)
- **5 enregistrements réels PhysioNet 2016 normaux (`label = -1`)** :
  - [`exemples/physionet_a0007_normal.wav`](exemples/physionet_a0007_normal.wav) — base `a` (**NORMAL** : `fp32 = 0,2704`, `int8 = 0,2671`)
  - [`exemples/physionet_a0016_normal.wav`](exemples/physionet_a0016_normal.wav) — base `a` (**NORMAL** : `fp32 = 0,264`, `int8 = 0,261`)
  - [`exemples/physionet_a0025_normal.wav`](exemples/physionet_a0025_normal.wav) — base `a` (**NORMAL** : `fp32 = 0,302`, `int8 = 0,299`)
  - [`exemples/physionet_b0002_normal.wav`](exemples/physionet_b0002_normal.wav) — base `b` (**NORMAL** : `fp32 = 0,320`, `int8 = 0,319`)
  - [`exemples/physionet_d0001_normal.wav`](exemples/physionet_d0001_normal.wav) — base `d` (**NORMAL** : `fp32 = 0,279`, `int8 = 0,274`)
- **Signal de test technique** :
  - [`exemples/exemple_synthetique.wav`](exemples/exemple_synthetique.wav) — signal synthétique généré à ~72 bpm (`10 s`, `2 000 Hz`)

> **Note d'écoute :** les bruits cardiaques (S1/S2) se situent principalement dans les basses fréquences (`20–150 Hz`). Il est recommandé d'**écouter les enregistrements avec un casque ou des écouteurs** pour bien percevoir les battements et les éventuels souffles.

<table>
  <tr>
    <td align="center"><img src="results/figures/21_interface_audio_verdict_anormal.png" alt="Lecteur audio, description et verdict ANORMAL" width="440"/><br/><sub><b>Cas ANORMAL (<code>physionet_a0001_anormal.wav</code>)</b> — description audio, note d'écoute casque et bandeau verdict rouge</sub></td>
    <td align="center"><img src="results/figures/22_interface_audio_verdict_normal.png" alt="Lecteur audio, description et verdict NORMAL" width="440"/><br/><sub><b>Cas NORMAL (<code>physionet_a0007_normal.wav</code>)</b> — description audio, note d'écoute casque et bandeau verdict vert</sub></td>
  </tr>
</table>

<table>
  <tr>
    <td align="center"><img src="results/figures/18_interface_anormal.png" alt="Interface — physionet_a0001_anormal.wav" width="440"/><br/><sub><b>physionet_a0001_anormal.wav</b> → ANORMAL (int8 : 0,514)</sub></td>
    <td align="center"><img src="results/figures/19_interface_normal.png" alt="Interface — physionet_a0007_normal.wav" width="440"/><br/><sub><b>physionet_a0007_normal.wav</b> → NORMAL (int8 : 0,267)</sub></td>
  </tr>
</table>

<p align="center">
  <img src="results/figures/20_interface_compression.png" alt="Interface — Onglet Compression et Embarqué (C99)" width="760"/><br/>
  <sub><b>Onglet Compression &amp; Embarqué (C99)</b> — synthèse interactive et profilage</sub>
</p>

## Conclusion

### Introduction et problématique
Les maladies cardiovasculaires étant la première cause de mortalité mondiale, le phonocardiogramme (PCG) offre une piste de dépistage précoce, non invasive et à coût marginal quasi nul. L'objectif de ce projet (Master 2 IIA, Université Paris 8) était de concevoir un système de classification **normal / anormal** sur la base **PhysioNet/CinC Challenge 2016** (3 240 enregistrements uniques répartis en 6 bases `a` à `f`, métrique officielle `MAcc = (Se + Sp) / 2`) répondant à une double contrainte : **rester suffisamment léger et compressé pour tourner sur cible embarquée à faibles ressources** (< 1 W, microcontrôleur ARM Cortex-M, ESP32 ou Raspberry Pi Pico avec quelques dizaines de Ko de RAM/Flash), tout en **généralisant à des enregistrements issus d'autres capteurs et hôpitaux** (protocole strict *Leave-One-Database-Out*, LODO).

### Cheminement suivi
1. **Données et prétraitement économe (`pcg/donnees.py`, `pcg/mfcc.py`)** : vérification d'absence de fuite par empreinte MD5 (dossier `validation/` écarté), rééchantillonnage à 1 000 Hz, filtrage 20–400 Hz, fenêtrage à 2,5 s et extraction de 13 MFCC en NumPy pur (transposable en C), complétés par une **normalisation par enregistrement** qui s'est révélée le levier majeur de généralisation (`0,454` → `0,642` en LODO).
2. **Modèle léger dès la conception et banc d'essai (`pcg/modele.py`, `pcg/profondeur.py`, `pcg/classiques.py`)** : adaptation de **TC-ResNet8** en convolutions temporelles 1D sur les 13 canaux MFCC (`bias=False` avant `BatchNorm1d`, 25 056 paramètres, 0,43 M MACs, pic d'activations de 1,7 Ko en `int8`), comparé équitablement à 3 architectures PCG de référence (Rubin, Noman, Deng) et à 4 autres familles + 3 classifieurs classiques (15 modèles au total, tests appariés de Wilcoxon avec correction de Bonferroni).
3. **Compression, élagage et combinaisons (`pcg/quantification.py`, `pcg/distillation.py`, `pcg/optimisation.py`, `pcg/compression.py`)** : étude de la profondeur (4 à 12 couches), distillation (`TC-ResNet8` → `TC-ResNet4/6`), quantification post-entraînement `int8` uniforme et mixte (2–8 bits par sensibilité), élagage (`torch.nn.utils.prune` L1 global et structuré) combiné à la quantification, et décision anticipée sur le flux de fenêtres.
4. **Export embarqué autonome (`pcg/deploiement.py`, `embarque/`)** : génération d'une inférence **C99 pure sans `malloc`** (BatchNorm fusionnées, poids `int8` en Flash, tampons statiques en SRAM), prête pour compilation sur PC, ARM Cortex-M (CMSIS-NN) ou ESP32.

### Réponse finale au projet
- **Sur le plan embarqué (Axe 1 & Axe 2), l'objectif est atteint** : **TC-ResNet8 quantifié en `int8`** tient dans **25,7 Ko** de poids/échelles et **1,7 Ko** de pic d'activations **sans aucune perte de précision** (`0,636` de MAcc LODO contre `0,634` en `fp32`). Sur le front de Pareto, **TC-ResNet6** offre le meilleur compromis global (`0,641` de MAcc pour **10,5 Ko** en `int8` et **0,29 M MACs**, soit $-57\,\%$ de paramètres et $-33\,\%$ de calcul) ; pour une empreinte minimale, **TC-ResNet4 distillé** descend à **3,9 Ko** (`0,635`) et la combinaison **élagage L1 70 % + `int8`** réduit la taille compressée `zlib` à **12,8 Ko** ($-48{,}5\,\%$).
- **Sur le plan scientifique et clinique**, notre évaluation stricte en LODO (`0,642` de MAcc, supérieur aux `0,59` de l'algorithme de référence du challenge, mais très en deçà des `0,818` obtenus en validation aléatoire optimiste) montre que la limite principale n'est pas la capacité du réseau mais le **décalage de calibration inter-capteurs**. Le dispositif est donc pertinent comme **outil de pré-filtrage embarqué à très bas coût**, sous réserve d'étendre le réentraînement au prétraitement causal en flux, de calibrer le seuil de décision selon la population cible et de finaliser le profilage énergétique sur carte.

## Livrables
Article scientifique IEEE (`article/main.tex`), rapport (`docs/rapport.docx`), code source documenté et reproductible, présentation orale avec démonstration.

## Articles
Voici l'article du projet : [`article/IEEE_Article_PCG_Rania_Steve_Adrien.pdf`](article/IEEE_Article_PCG_Rania_Steve_Adrien.pdf) (dernière mise à jour : 16 décembre 2026).

- **Sources LaTeX** : [`article/main.tex`](article/main.tex) et [`article/references.bib`](article/references.bib) (12 pages compilées, 20 références bibliographiques incluant compression, élagage `torch.nn.utils.prune` et déploiement embarqué TinyML/CMSIS-NN).

<details open>
<summary><b>Aperçu direct des 12 pages de l'article</b></summary>

<table>
  <tr>
    <td align="center"><img src="article/apercu/page_01.png" alt="Page 1" width="420"/><br/><sub>Page 1</sub></td>
    <td align="center"><img src="article/apercu/page_02.png" alt="Page 2" width="420"/><br/><sub>Page 2</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="article/apercu/page_03.png" alt="Page 3" width="420"/><br/><sub>Page 3</sub></td>
    <td align="center"><img src="article/apercu/page_04.png" alt="Page 4" width="420"/><br/><sub>Page 4</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="article/apercu/page_05.png" alt="Page 5" width="420"/><br/><sub>Page 5</sub></td>
    <td align="center"><img src="article/apercu/page_06.png" alt="Page 6" width="420"/><br/><sub>Page 6</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="article/apercu/page_07.png" alt="Page 7" width="420"/><br/><sub>Page 7</sub></td>
    <td align="center"><img src="article/apercu/page_08.png" alt="Page 8" width="420"/><br/><sub>Page 8</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="article/apercu/page_09.png" alt="Page 9" width="420"/><br/><sub>Page 9</sub></td>
    <td align="center"><img src="article/apercu/page_10.png" alt="Page 10" width="420"/><br/><sub>Page 10</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="article/apercu/page_11.png" alt="Page 11" width="420"/><br/><sub>Page 11</sub></td>
    <td align="center"><img src="article/apercu/page_12.png" alt="Page 12" width="420"/><br/><sub>Page 12</sub></td>
  </tr>
</table>

</details>

---

*Réalisé par **ANTON NELCON Steve**, **MOULAI HACENE Rania** et **LIMACHE Adrien** dans le cadre du module **Optimisation des modèles** — Master 2 Ingénierie en Intelligence Artificielle, Université Paris 8 (Décembre 2026).*

