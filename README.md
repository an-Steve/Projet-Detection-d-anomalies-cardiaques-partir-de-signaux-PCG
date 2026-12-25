# Classification de sons cardiaques (PCG) avec un petit réseau
> Formation : Master 2 Ingénierie en Intelligence Artificielle - Université Paris 8  | Module : Optimisation des modèles

<p align="center">
  <img src="results/figures/23_interface_accueil.png" alt="Page d'ouverture de l'interface PCG" width="840"/><br/>
  <sub>Page d'ouverture de l'interface de démonstration</sub>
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

Ce projet vise à classer des enregistrements PCG en normal / anormal avec un modèle
suffisamment léger pour tourner sur une cible embarquée à faibles ressources
(microcontrôleur de type ARM Cortex-M, ESP32, Raspberry Pi Pico ou Raspberry Pi).

## Données

Base PhysioNet/CinC Challenge 2016 (Clifford et al., *Classification of normal/abnormal
heart sound recordings*, Computing in Cardiology 2016) : 3 240 enregistrements répartis en 6 bases (a à f).

Lien du téléchargement : https://physionet.org/content/challenge-2016/1.0.0/
(à décompresser dans `data/`).
Le dossier `validation/` du jeu de données n'est pas utilisé : ses 301 fichiers sont des copies exactes de fichiers d'entraînement (vérifié par somme MD5 avec `python -m pcg.doublons`, résultat dans `results/doublons.csv`).

## Objectifs
1. Un modèle léger dès la conception : une architecture économe en paramètres et en calcul, et un prétraitement peu coûteux (filtrage, fenêtrage, MFCC).
2. Mesurer le coût et la compression : taille, MACs/FLOPs, mémoire, temps d'inférence, effet de la profondeur, comparaison avec d'autres familles de modèles, quantification (int8 puis mixte 2 à 8 bits), distillation, élagage et décision anticipée, avec la perte de précision qui va avec. Le déploiement sur carte reste à faire.

L'objectif n'est pas d'avoir le meilleur score du challenge (environ 0,86 avec des modèles lourds), mais un bon compromis entre précision et coût.

## Pipeline
1. Données PhysioNet, prétraitement et découpage en fenêtres de 2,5 s
2. Calcul des MFCC, puis classification par TC-ResNet8
3. Comparaison avec d'autres réseaux et d'autres familles de modèles
4. Profondeur, distillation, quantification, élagage et décision anticipée
5. À faire : déploiement sur carte

## Métrique
MAcc = (sensibilité + spécificité) / 2, la métrique officielle du challenge : elle ne favorise pas la classe majoritaire (répondre « toujours normal » donne 0,5). On rapporte aussi l'AUC.

## Utilisation

```bash
pip install -r requirements.txt                 # versions testées avec Python 3.12
python -m pcg.mfcc                              # calcule les MFCC (une seule fois)
python -m pcg.train --pli lodo_b                # entraîne et teste sur un pli
python -m pcg.train --modele deng --pli lodo_b  # autre réseau (voir pcg/modele.py : rubin, noman, deng, tcresnet4..12, mlp, cnn1d, gru, transformeur)
python -m pcg.train --pli tout                  # modèle final -> models/meilleur_modele.pt
python -m pcg.figures                           # schémas -> results/figures/
bash scripts/lancer_cout.sh                     # régénère coûts, tests, figures et optimisations sans réentraîner
python -m pcg.compression --profil              # profilage élagage (torch.nn.utils.prune) + int8/mixte sans data/
bash scripts/lancer_compression.sh              # évaluation LODO complète élagage + combinaisons + export C99
python scripts/elagage_30_int8.py               # MAcc LODO de l'élagage 30 % + int8 (nécessite data/)
python -m pcg.seuil                             # seuil choisi sur la validation, LODO (nécessite data/)
python -m pcg.figure_compression                # figure 17 (à partir des CSV, sans data/)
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
│   ├── donnees.py                       # Chargement PhysioNet 2016 et création des plis
│   ├── ablation.py                      # Ablation, choix de la largeur, prédiction de la base
│   ├── doublons.py                      # Recherche des copies exactes par somme MD5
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
│   ├── seuil.py                         # Seuil de décision choisi sur la validation
│   ├── compression.py                   # Élagage L1/structuré (torch.nn.utils.prune) et combinaisons
│   ├── figure_compression.py            # Figure 17 : synthèse de la compression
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
│   └── comparaison/                     # Poids des entraînements LODO et stratifiés (84 fichiers .pt)
│
├── exemples/                            # 11 fichiers .wav prêts à tester dans app.py / predire.py
│   ├── exemple_synthetique.wav
│   ├── physionet_a0001_anormal.wav ... physionet_c0001_anormal.wav  (5 cas anormaux)
│   └── physionet_a0007_normal.wav  ... physionet_d0001_normal.wav   (5 cas normaux)
│
├── scripts/                             # Scripts shell d'expérimentation et de régénération
│   ├── elagage_30_int8.py               # Élagage 30 % + int8 en LODO
│   ├── lancer_ameliorations.sh
│   ├── lancer_comparaison.sh
│   ├── lancer_compression.sh
│   ├── lancer_cout.sh
│   ├── lancer_distillation.sh
│   └── lancer_profondeur_familles.sh
│
├── results/                             # Tableaux CSV, prédictions et figures générées
│   ├── resultats.csv                    # Résultats principaux des entraînements
│   ├── cout_modeles.csv, quantification*.csv, compression_*.csv, ...
│   ├── distillation/                    # Résultats détaillés de la distillation
│   ├── profondeur/                      # Résultats par profondeur et par famille (.csv)
│   ├── predictions/                     # Probabilités par enregistrement (84 fichiers .csv)
│   └── figures/                         # 22 figures PNG utilisées dans le README et l'article
│
├── article/                             # Article scientifique IEEE (LaTeX + PDF compilé)
│   ├── main.tex
│   ├── references.bib
│   ├── IEEE_Article_PCG_Rania_Steve_Adrien.pdf
│   ├── figures/                         # 5 figures de l'article
│   └── apercu/                          # Aperçus PNG des 11 pages (page_01.png .. page_11.png)
│
├── docs/                                # Documents du projet
│   ├── ablation.md
│   └── synthese_finale.md
│
└── tests/                               # Tests unitaires et de non-régression
    └── test_projet.py
```

## Les fichiers

| Élément | Rôle |
|---|---|
| `pcg/donnees.py` | lit la base et fabrique les plis |
| `pcg/doublons.py` | recherche des copies exactes par somme MD5 (`results/doublons.csv`) |
| `pcg/ablation.py` | ablation, choix de la largeur et prédiction de la base (`results/ablation_runs.csv`, `ablation_resume.csv`, `prediction_base.csv`) |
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
| `pcg/seuil.py` | seuil de décision choisi sur la validation, sans réentraînement (`results/seuil_validation.csv`) |
| `pcg/compression.py` | élagage (`torch.nn.utils.prune` L1 global et structuré) et combinaisons (élagage + int8/mixte + décision anticipée) |
| `pcg/deploiement.py` | export C99 autonome sans `malloc` (`embarque/tcresnet8_int8.h`, `tcresnet8_infer.c`, `main_test.c`) |
| `embarque/` | code C99 généré (pas encore testé sur une carte) |
| `app.py` | interface Streamlit de démonstration à 3 onglets (Audio `.wav` `fp32`/`int8`, Compression & Embarqué C99, Évaluation LODO) |
| `pcg/litterature.py` | scores publiés selon le protocole, comparés aux nôtres (figure 9) |
| `pcg/variantes.py` | deux variantes d'entraînement testées (augmentation, adversaire) |
| `tests/` | tests |
| `scripts/` | séries d'entraînements (comparaison, variantes, profondeur et familles, distillation) et régénération des mesures (`lancer_cout.sh`) |
| `results/` | résultats (`resultats.csv`, `profondeur/`, `distillation/`, `optimisation_*.csv`), figures et prédictions |
| `models/` | modèle livré et poids des entraînements de comparaison |
| `article/` | l'article scientifique (modèle IEEEtran, en français) : `main.tex`, `references.bib`, `figures/` |
| `docs/synthese_finale.md` | synthèse des choix, des résultats et des limites |
| `docs/ablation.md` | ablation et largeur recalculées, comparées aux premiers essais |

## Ce qui a été fait

1. Données : 3 240 enregistrements uniques (aucun doublon dans l'entraînement ; le dossier `validation/` est ignoré). Déséquilibre corrigé par des poids dans la perte, sans rééchantillonnage (voir ci-dessous).
2. Prétraitement : 1 000 Hz, filtre 20-400 Hz, fenêtres de 2,5 s, 13 MFCC. Les fenêtres de 3 s et 5 s ne font pas mieux et coûtent plus cher.
3. Normalisation par enregistrement des MFCC : c'est ce qui améliore le plus le résultat entre bases (ablation sur un réseau plus étroit de 16 169 paramètres : 0,442 sans, 0,637 avec).
4. Modèle : TC-ResNet8, des convolutions 1D conçues pour l'audio embarqué (25 056 paramètres, 0,43 M MACs).
5. Entraînement : entropie croisée pondérée, arrêt anticipé sur une base entière de validation (la base a, ou la base b quand a est testée).
6. Comparaison avec trois autres réseaux (Rubin, Noman, Deng), entraînés avec la même procédure (seul le pas d'apprentissage de Rubin diffère : 3e-4).
7. Coût et quantification : taille, FLOPs, mémoire, temps ; quantification int8 mesurée.
8. Variantes (augmentation, entraînement adversaire) : aucune n'améliore le LODO, la référence est gardée.
9. Profondeur et autres familles de modèles : le MAcc plafonne dès 6 couches ; six bases ne suffisent pas pour départager statistiquement les 15 modèles.
10. Distillation : TC-ResNet4 (4 041 paramètres) passe de 0,610 à 0,635, gain non significatif.
11. Optimisation sans réentraînement : poids sur 3 bits en moyenne (10,7 Ko) sans perte moyenne mesurable, et décision après environ 5,6 fenêtres au lieu de 21 pour 0,009 de MAcc (borne haute, non déployable en flux).

### Déséquilibre des données

20,5 % d'anormaux au total, de 9 % (base e) à 77 % (base c). Chaque enregistrement pèse 1 / (enregistrements de son groupe base × classe), et chaque groupe pèse 1. Pour le modèle livré, les anormaux sont 13 % des enregistrements mais 50 % du poids. Effet sur le MAcc : négligeable (+0,002).

![Équilibrage](results/figures/11_equilibrage.png)

### Pourquoi TC-ResNet8

Les CNN 2D (Rubin, Noman) traitent la carte MFCC comme une image. Ici, les 13 coefficients sont des canaux d'entrée et la convolution glisse seulement sur le temps, car l'axe cepstral n'est pas invariant par translation. On fait ainsi 4 à 5 fois moins de MACs que Deng et Noman, et le pic d'activations est de 1,7 Ko en int8, contre 8,6 à 16,2 Ko pour les autres réseaux.

Le réseau a une convolution d'entrée (noyau 3), puis 3 blocs résiduels (noyau 9, pas 2) avec 10, 15, 20 et 30 canaux. Une moyenne sur le temps termine le réseau, donc il n'y a pas besoin de segmenter S1 et S2. Les convolutions n'ont pas de biais, car chacune est suivie d'une normalisation par lots ; les deux sont fusionnées à l'inférence. Avec 13 MFCC au lieu de 40 et une largeur réduite, on passe de 66 K à 25 056 paramètres.

## Résultats

Moyenne sur 3 graines, calcul par enregistrement.

| Découpage | MAcc | Sensibilité | Spécificité | AUC |
|---|---|---|---|---|
| Plis aléatoires (5 plis) | 0,818 | 0,779 | 0,856 | 0,913 |
| Une base entière en test (LODO), première série | 0,642 | 0,687 | 0,597 | 0,709 |
| Une base entière en test (LODO), seconde série | **0,634** | 0,701 | 0,568 | 0,708 |

Le score en plis aléatoires est optimiste : sans identifiant patient, un même patient peut être dans le train et le test. Le LODO est la mesure de référence. Les poids de la première série n'ont pas été conservés ; le score retenu est donc celui de la seconde, 0,634, dont les poids sont dans `models/comparaison/`. La première série sert à comparer les réseaux entre eux. Le modèle de départ était au hasard (0,506) et l'algorithme des organisateurs obtient 0,59.

![MAcc des quatre réseaux dans les deux protocoles](results/figures/1_protocoles.png)

Comparaison des réseaux (même procédure pour tous) :

| Réseau | Paramètres | MAcc plis aléatoires | MAcc LODO | AUC LODO |
|---|---|---|---|---|
| **TC-ResNet8** | 25 056 | 0,818 | **0,642** | 0,709 |
| Deng (CRNN) | 38 193 | 0,808 | 0,585 | 0,644 |
| Noman (CNN 2D) | 23 473 | 0,791 | 0,589 | 0,655 |
| Rubin (CNN 2D), pas 3e-4 | 9 361 | 0,723 | 0,570 | 0,588 |

Rubin, Noman et Deng sont nos versions simplifiées, sans réglage (sauf le pas de Rubin) : leurs scores ne sont pas ceux des articles d'origine. En LODO, TC-ResNet8 gagne sur les 6 bases contre Deng et Noman (écart moyen +0,05) avec 4 à 5 fois moins de calcul. Le p corrigé est de 0,09, le minimum possible avec six bases : ce test ne peut pas atteindre 5 %, même avec 6 victoires sur 6. Rubin (réentraîné avec un pas de 3e-4, car avec 1e-3 il s'effondrait) est le seul moins coûteux (0,21 M de MACs), mais il perd 0,07 de MAcc.

<sub>Rubin : scores des 33 exécutions au pas 3e-4 (`results/resultats.csv`), à relancer avec `python -m pcg.train --modele rubin --lr 3e-4` (poids non conservés).</sub>

![MAcc en LODO base par base](results/figures/2_lodo_par_base.png)

### Généralisation inter-bases et analyse des erreurs

Sur les 18 modèles réentraînés pour sauvegarder les probabilités par enregistrement (`results/metriques_lodo.csv`, MAcc moyen 0,634 contre 0,642 sur les exécutions initiales, soit 0,008 d'écart entre les deux moyennes ; une même exécution change de 0,046 en moyenne d'une série à l'autre), les erreurs ne vont pas dans le même sens selon la base :

| Base | Enreg. | % anorm. | MAcc [IC 95 %] | Se | Sp | AUC | VP / FN / VN / FP |
|---|---|---|---|---|---|---|---|
| a | 409 | 71,4 | 0,601 [0,565 ; 0,629] | 0,326 | 0,875 | 0,657 | 95,3 / 196,7 / 102,3 / 14,7 |
| b | 490 | 21,2 | 0,585 [0,542 ; 0,624] | 0,737 | 0,434 | 0,668 | 76,7 / 27,3 / 167,3 / 218,7 |
| c | 31 | 77,4 | 0,794 [0,694 ; 0,886] | 0,778 | 0,810 | 0,923 | 18,7 / 5,3 / 5,7 / 1,3 |
| d | 55 | 50,9 | 0,665 [0,551 ; 0,775] | 0,762 | 0,568 | 0,726 | 21,3 / 6,7 / 15,3 / 11,7 |
| e | 2 141 | 8,5 | 0,619 [0,592 ; 0,644] | 0,601 | 0,637 | 0,676 | 110,0 / 73,0 / 1 247,3 / 710,7 |
| f | 114 | 29,8 | 0,542 [0,521 ; 0,571] | 1,000 | 0,083 | 0,600 | 34,0 / 0,0 / 6,7 / 73,3 |

- Base `a` : les probabilités sont trop basses (0,270 en moyenne pour les normaux, 0,396 pour les anormaux). Beaucoup d'anormaux sont manqués (Se = 0,326).
- Bases `f` et `b` : c'est l'inverse, les probabilités sont trop hautes (0,813 et 0,886 sur `f`) et il y a beaucoup de faux positifs (Sp = 0,083 sur `f`, 0,434 sur `b`).
- Base `e` : elle contient 66 % des enregistrements, dont 8,5 % d'anormaux, et produit 69 % des faux positifs (710,7 sur 1 030,3).

L'AUC reste au-dessus de 0,5 sur toutes les bases (0,600 au minimum). Le réseau sépare donc en partie les deux classes, mais ses scores sont décalés d'une base à l'autre. Ce décalage n'explique pas tout : l'AUC baisse aussi par rapport aux plis aléatoires (0,708 contre 0,913).

Seuil choisi sur la validation (`python -m pcg.seuil`) : pour chaque modèle, on prend le seuil qui donne le meilleur MAcc sur sa base de validation. Le MAcc passe de 0,634 à 0,644 (+0,009 ± 0,007, erreur standard) : le gain n'est pas établi, et une seule exécution en apporte plus de la moitié. Avec le meilleur seuil possible sur le test, inutilisable en pratique, on aurait 0,692. Le seuil de 0,5 est gardé.

## Légèreté et coût : TC-ResNet8 face aux autres

`bash scripts/lancer_cout.sh` régénère les mesures sans réentraîner.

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

Quantification int8 (`pcg/quantification.py`, sur les 18 modèles LODO) :

| Variante | MAcc LODO | Écart avec fp32 |
|---|---|---|
| fp32 | 0,634 | - |
| Poids int8 | 0,635 | +0,001 ± 0,002 |
| Poids + activations int8 | 0,636 | +0,002 ± 0,003 |

Aucune perte mesurable. Le fichier int8 réel (`models/tcresnet8_int8.pt`) fait 34,5 Ko : 25,8 Ko de données (24 645 octets de poids, 1 648 d'échelles et de biais, 104 de normalisation) et 8,7 Ko ajoutés par le format PyTorch. La quantification est simulée (pas de noyaux entiers) : elle donne la perte de précision, pas la latence sur carte.

Littérature : huit articles comparés selon leur protocole d'évaluation, dont Ji 2024 et Hassanuzzaman 2025 (Deng exclu : texte inaccessible). Même protocole que Clifford et al. : LODO 0,634 contre 0,59 (la figure utilise la première série, 0,642). Environ 25 K paramètres contre 12,4 M pour le CNN de Rubin sur la même entrée. Détails : `results/litterature.csv`.

![Scores publiés selon le protocole](results/figures/9_litterature.png)

## Profondeur et autres familles de modèles

Deux demandes de l'enseignant : voir l'effet de la profondeur sur la performance et le coût, et comparer avec d'autres types de modèles que des CNN sur la carte MFCC. Tout est en LODO, 6 bases x 3 graines = 18 exécutions par modèle, même procédure que TC-ResNet8. Lancement : `bash scripts/lancer_profondeur_familles.sh` et `python -m pcg.classiques` (plusieurs heures sur CPU), puis `python -m pcg.profondeur --cout` (CPU libre) pour les tableaux, les tests et les figures 12 et 13.

Profondeur de TC-ResNet (1 à 5 blocs résiduels, 2 couches par bloc) :

| Couches | Paramètres | MACs (M) | CPU lot 1 (ms) | Enregistrement entier (ms) | MAcc LODO |
|---|---|---|---|---|---|
| 4 | 4 041 | 0,16 | 0,6 | 21 | 0,610 ± 0,058 |
| 6 | 10 766 | 0,29 | 1,0 | 27 | 0,641 ± 0,085 |
| **8 (livré)** | 25 056 | 0,43 | 1,7 | 41 | **0,642** ± 0,089 |
| 10 | 51 706 | 0,56 | 1,9 | 43 | 0,640 ± 0,115 |
| 12 | 94 516 | 0,69 | 2,3 | 50 | 0,632 ± 0,126 |

![Effet de la profondeur](results/figures/12_profondeur.png)

Le MAcc plafonne dès 6 couches (4 couches perdent 0,03, non significatif : p = 0,062), alors que paramètres, calcul et latence continuent de croître. À 6 couches, le MAcc est presque identique (0,641) avec 2,3 fois moins de paramètres. TC-ResNet8 reste le modèle du projet : sa largeur avait été choisie avant cette étude, et la quantification, l'élagage et la décision anticipée ont été mesurés sur lui. Les autres profondeurs servent de comparaison.

Autres familles de modèles (classiques : 78 statistiques par fenêtre, sans réglage) :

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

Avec 14 comparaisons et six bases, le plus petit p corrigé possible est de 0,44 : le test ne peut séparer aucun modèle de TC-ResNet8. Le même réseau sans raccourcis résiduels fait légèrement mieux (0,651), une régression logistique à 79 paramètres atteint 0,624, et le réseau récurrent (0,624) est 6 fois plus lent en lot de 1. TC-ResNet8 est nettement moins coûteux que Deng et Noman (4 à 5 fois moins de MACs, activation maximale de 1,7 Ko), et aucun autre modèle ne fait nettement mieux. Deux modèles de comparaison sont toutefois plus rapides pour un MAcc proche : TC-ResNet6 (0,641, 27 ms par enregistrement) et le CNN 1D sans raccourcis (28 ms), contre 41 ms pour TC-ResNet8. La régression logistique et le SVM sont déterministes (6 exécutions) ; le SVM est entraîné sur 12 000 fenêtres tirées au hasard. Détails : `results/profondeur_resultats.csv`, `results/profondeur_cout.csv`.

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

1. Quantification mixte des poids. Chaque couche reçoit 2 à 8 bits sous un budget de taille. La sensibilité d'une couche est l'erreur du score de sortie quand elle seule est quantifiée (512 fenêtres d'entraînement, aucune étiquette ni donnée de test) ; une allocation gloutonne retire des bits aux couches les moins sensibles.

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

Les poids descendent à 3 bits en moyenne sans perte moyenne mesurable. Avec un budget de 11 Ko (3,0 bits en moyenne), le MAcc est de 0,632, soit -0,002 par rapport au float32 (écart-type des différences appariées 0,041). Le fichier fait 10,7 Ko, 2,4 fois moins que l'int8 uniforme (25,7 Ko). Le pire cas sur les 18 exécutions est de -0,060, donc quelques modèles sont dégradés. À taille égale, l'allocation mixte ne fait pas mieux de façon mesurable que 3 bits partout (+0,008, très inférieur à la dispersion). En revanche elle permet de descendre plus bas : à 9 Ko (2,4 bits), le MAcc reste à 0,622, comme 3 bits uniformes pour 17 % de fichier en moins, alors que 2 bits partout s'effondrent (0,508). Sous 9 Ko la précision chute aussi (0,582 à 8,5 Ko). Les plus grosses couches (celles du dernier bloc, plus de la moitié des poids) descendent à 2 bits ; la couche d'entrée, la couche de sortie et les premiers raccourcis gardent 3,5 à 4 bits. Limites : quantification simulée, poids seulement (les activations en int8 n'ont pas fait perdre de précision), et le coût de lecture de poids sur 2 ou 3 bits sur un microcontrôleur n'est pas mesuré (pas d'instruction native).

2. Décision anticipée. Les fenêtres d'un enregistrement (17,5 en moyenne) sont traitées dans l'ordre ; on s'arrête dès que la moyenne courante des probabilités s'écarte assez de 0,5. Le nombre minimal de fenêtres et la marge sont choisis sur la base de validation. Deux normalisations : complète (tout l'enregistrement, borne haute) et causale (fenêtres déjà vues seulement ; le filtre reste non causal, donc pas encore d'usage en flux).

| Normalisation | MAcc, toutes les fenêtres | MAcc, règle anticipée | Fenêtres (moyenne) | Temps estimé (ms) | Écart |
|---|---|---|---|---|---|
| Complète (borne haute) | 0,634 | 0,625 | 21,0 -> 5,6 | 48 -> 16 | -0,009 |
| Causale (filtre non causal) | 0,620 | 0,599 | 21,0 -> 3,4 | 48 -> 12 | -0,022 |

![Décision anticipée](results/figures/16_decision_anticipee.png)

5,6 fenêtres au lieu de 21,0 (73 % de moins ; moyenne pondérée par base, d'où 21,0 fenêtres et 48 ms contre 17,5 fenêtres et 41 ms dans les tableaux précédents), MAcc 0,625 au lieu de 0,634 (-0,009, écart-type 0,024). Temps estimé d'un enregistrement : 48 ms -> 16 ms ; le filtrage du signal entier (5 ms) reste. Elle utilise les statistiques de tout l'enregistrement. Avec la normalisation causale (statistiques des fenêtres déjà vues), le MAcc baisse déjà de 0,014 avec toutes les fenêtres (0,620), puis de 0,022 avec la règle (0,599 avec 3,4 fenêtres, environ 12 ms). Par rapport au modèle de référence, la version causale perd 0,036 (écart-type 0,042, pire exécution -0,164). Les modèles n'ont pas été réentraînés avec la normalisation causale (une partie de la perte vient de là). Le filtrage du signal est fait dans les deux sens sur l'enregistrement entier : une version en flux demanderait un filtre causal, non testé. Les temps sont ceux d'un PC.

## Compression du modèle

Cinq techniques ont été testées, seules puis combinées (`pcg/compression.py`, `pcg/quantification.py`, `pcg/optimisation.py`, `pcg/distillation.py`) :

1. Moins de couches : TC-ResNet6 (2 blocs) ou TC-ResNet4 (1 bloc) au lieu de 3 blocs.
2. Distillation : trois TC-ResNet8 servent de professeur à un TC-ResNet4 ou un TC-ResNet6.
3. Quantification après entraînement : poids en `int8` (25,7 Ko), ou 2 à 8 bits selon la couche (10,7 Ko pour 3 bits en moyenne).
4. Élagage avec `torch.nn.utils.prune` : poids les plus faibles mis à zéro, ou filtres entiers retirés, puis quantification.
5. Décision anticipée : on arrête de calculer quand la moyenne des probabilités est assez loin de 0,5.

![Synthèse comparative des techniques de compression](results/figures/17_compression_synthese.png)

Les courbes de chaque technique sont plus haut (figures 14, 15 et 16).

### Quel modèle choisir ?

Nous gardons TC-ResNet8 en `int8` uniforme : 0,636 de MAcc LODO contre 0,634 en `fp32`, pour 25,7 Ko avec les échelles. Le pic d'activations serait de 1,7 Ko avec des noyaux entiers. Le code C actuel calcule encore en `float32`, avec 12 000 octets de tampons.

À titre de comparaison, TC-ResNet6 obtient 0,641 (contre 0,642) avec 57 % de paramètres et 33 % de MACs en moins, soit 10,5 Ko en `int8`.

Pour descendre encore, il y a TC-ResNet4 distillé (3,9 Ko, 0,635, mais le gain de la distillation n'est pas significatif : p = 0,094) et la quantification mixte (10,7 Ko, 0,632, sans réentraînement). L'élagage n'est pas retenu, voir ci-dessous.

### Élagage et combinaisons : résultats en LODO

Moyenne sur les 18 modèles LODO (6 bases × 3 graines). L'écart est la différence appariée avec le `fp32` (0,634), suivie de son erreur standard. Sans compression, le script retrouve exactement les MAcc de `results/quantification.csv`.

| Configuration | MAcc | Écart | Taille `zlib` (Ko) | MACs | Fenêtres |
|---|---|---|---|---|---|
| `int8` seul | 0,636 | +0,002 ± 0,003 | 24,8 | 0,43 M | 21,0 |
| Élagage L1 30 % + `int8` | 0,641 | +0,006 ± 0,008 | 21,7 | 0,43 M | 21,0 |
| Élagage L1 50 % + `int8` | 0,611 | -0,023 ± 0,018 | 17,9 | 0,43 M | 21,0 |
| Élagage L1 70 % + `int8` | 0,538 | -0,096 ± 0,028 | 12,8 | 0,43 M | 21,0 |
| Élagage de 30 % des filtres + `int8` | 0,546 | -0,089 ± 0,021 | 22,3 | 0,32 M | 21,0 |
| `int8` + décision anticipée | 0,628 | -0,007 ± 0,007 | 24,8 | 0,43 M | 6,8 |
| Mixte 11 Ko + décision anticipée | 0,604 | -0,030 ± 0,013 | 10,7 (sans `zlib`) | 0,43 M | 2,6 |

- À 30 %, il n'y a pas de perte mesurable, mais le gain n'est que de 3 Ko une fois le fichier compressé. Les poids nuls restent stockés et calculés : ni la taille brute (25,7 Ko) ni les MACs ne baissent.
- À 50 %, l'AUC change peu (0,702 contre 0,708), mais la sensibilité passe de 0,70 à 0,81 et la spécificité de 0,57 à 0,41 : au seuil de 0,5, le réseau élagué répond plus souvent « anormal ». La pire exécution perd 0,25.
- Retirer des filtres est la seule variante qui réduit le calcul (-25,7 % de MACs), avec une forte perte de MAcc.
- La décision anticipée se combine bien avec l'`int8`, moins bien avec la quantification mixte. Ces deux lignes utilisent la normalisation complète et ne valent donc pas pour un usage en flux.

Détails : `results/compression_resume.csv`, `results/compression_combinee.csv` et `results/compression_l1_30_int8.csv` (produit par `scripts/elagage_30_int8.py`).

## Tableau récapitulatif des optimisations

| Stratégie | Configuration | Taille poids | Calcul / Fenêtres | MAcc | Δ MAcc |
|---|---|---|---|---|---|
| Réduction de profondeur | TC-ResNet6 (2 blocs) | 10,5 Ko (int8) | 0,29 M MACs (-33 %) | 0,641 | +0,006 |
| Distillation | TC-ResNet4 distillé | 3,9 Ko (int8) | 0,16 M MACs (-63 %) | 0,635 | +0,001 |
| PTQ uniforme int8 | Poids + activations int8 | 25,7 Ko | 0,43 M MACs | 0,636 | +0,002 |
| PTQ mixte (2-8 bits) | Budget 11 Ko (3,0 bits moy.) | 10,7 Ko (-58 %) | 0,43 M MACs | 0,632 | -0,002 |
| Élagage 30 % + int8 | Poids les plus faibles à zéro | 21,7 Ko (zlib) | 0,43 M MACs | 0,641 | +0,006 |
| Élagage 50 % + int8 | Poids les plus faibles à zéro | 17,9 Ko (zlib) | 0,43 M MACs | 0,611 | -0,023 |
| Élagage de filtres 30 % + int8 | 1re convolution de chaque bloc | 22,3 Ko (zlib) | 0,32 M MACs (-26 %) | 0,546 | -0,089 |
| Décision anticipée (complète) | k_min et marge sur val. | 25,7 Ko | 5,6 fen./enreg. (-73 %) | 0,625 | -0,009 |
| Décision anticipée (causale) | Norm. causale, filtre non causal | 25,7 Ko | 3,4 fen./enreg. (-84 %) | 0,599 | -0,036 |
| int8 + décision anticipée | Normalisation complète | 25,7 Ko | 6,8 fen./enreg. (-67 %) | 0,628 | -0,007 |
| Mixte + décision anticipée | Budget 11 Ko, norm. complète | 10,7 Ko | 2,6 fen./enreg. (-87 %) | 0,604 | -0,030 |

*Écarts calculés par rapport à la seconde série (0,634) ; par rapport à la première (0,642), les deux premières lignes donneraient -0,001 et -0,007. Tailles : 24,5 Ko compte un octet par paramètre, biais compris (`cout_modeles.csv`), 25,7 Ko inclut les échelles et biais float32 par canal (`optimisation_quantification.csv`), et 34,5 Ko est la taille totale du fichier `models/tcresnet8_int8.pt`. Les tailles « zlib » sont celles des poids, échelles et biais compressés ; le modèle int8 non élagué fait alors 24,8 Ko.*

Le prétraitement (5,05 ms de filtrage et 0,29 ms de MFCC par fenêtre) prend environ 10 ms par enregistrement sur PC. Compresser le réseau ne réduit pas cette part.

## Ce que l'on retient

1. L'évaluation change beaucoup le score : 0,818 en plis aléatoires, 0,634 quand une base entière est laissée de côté. La somme MD5 confirme qu'aucun fichier n'est à la fois dans l'entraînement et dans le test.
2. Parmi les 15 modèles entraînés de la même façon, les convolutions 1D d'au moins 6 couches obtiennent les meilleurs MAcc, mais six bases ne suffisent pas pour les départager. TC-ResNet8 (0,642, 41 ms) reste le modèle principal. En comparaison, le CNN 1D sans raccourcis obtient 0,651 (28 ms), TC-ResNet6 0,641 (27 ms) et une régression logistique à 79 paramètres 0,624.
3. La normalisation par enregistrement apporte +0,195 de MAcc en LODO (0,442 à 0,637, sur un réseau plus étroit). Les premiers essais, dont les fichiers sont perdus, donnaient +0,17 (voir `docs/ablation.md`). Elle ne supprime pas toute trace de la base d'origine, qu'un classifieur retrouve encore avec une exactitude équilibrée de 0,58.

## Limites

- 3 240 enregistrements ici contre 3 153 annoncés dans le sujet (87 de plus dans la base e, non expliqués). Pas d'identifiant patient.
- Résultat modeste en LODO : la base f est classée presque entièrement « anormale », a et b restent autour de 0,6, c (31 enregistrements) et d (55) sont très instables.
- Le modèle livré n'a pas de vrai test et sa sensibilité est de 0,41 au seuil 0,5.
- Les réglages ont été faits en LODO sur ces mêmes bases : le résultat est un peu optimiste.
- Mesures de coût sur PC uniquement ; quantification simulée.
- Le prétraitement (filtre sur le signal entier, normalisation par enregistrement) devra être adapté pour tourner au fil de l'eau sur la carte.
- Reste à faire : réentraîner le réseau après élagage pour voir si la perte se récupère, distillation confirmée sur plus de données, version en flux (filtre et normalisation causaux), profilage matériel sur carte (`embarque/`).

## Interface de démonstration

Une interface web locale ([`app.py`](app.py)) teste le modèle livré (`models/meilleur_modele.pt`) sur un fichier `.wav`, en `fp32` et en `int8`. Elle utilise le même prétraitement que `pcg/predire.py` et n'a pas besoin du dossier `data/`. Elle a trois onglets :

- Démonstration audio : choix du fichier, seuil de décision, nombre de fenêtres analysées, normalisation par enregistrement ; puis lecteur audio, verdict, probabilités et graphiques (signal filtré, spectre, enveloppe, MFCC).
- Compression et code embarqué : taille et MACs de chaque configuration (`results/compression_profil.csv`).
- Évaluation LODO : résultats par base (`results/metriques_lodo.csv`), ablation et comparaison des familles de modèles.

Pour la lancer :

1. Se placer dans le dossier du projet :
```bash
cd Projet-Detection-d-anomalies-cardiaques-partir-de-signaux-PCG
```

2. Lancer l'interface web Streamlit :
```bash
streamlit run app.py
```
> Si `streamlit` ou `torch` est introuvable, activez d'abord l'environnement virtuel où les dépendances sont installées.

3. Ouvrir l'interface dans votre navigateur :
- Page d'ouverture : `http://localhost:8501`
- Ou ouvrir directement un enregistrement dans le démonstrateur (exemples) :
  - Anormal : `http://localhost:8501/?exemple=physionet_a0002_anormal.wav`
  - Normal : `http://localhost:8501/?exemple=physionet_a0007_normal.wav`

4. Autres commandes utiles (en ligne de commande) :
```bash
# Prédiction sans interface
python -m pcg.predire exemples/physionet_a0002_anormal.wav
python -m pcg.predire exemples/physionet_a0007_normal.wav

# Tester l'élagage + quantification sans data/
python -m pcg.compression --profil

# Générer et compiler le code C99 embarqué (sans malloc)
python -m pcg.deploiement
gcc -O2 -Wall -Wextra embarque/tcresnet8_infer.c embarque/main_test.c -lm -o test_embarque
./test_embarque
```

Le dossier [`exemples/`](exemples/) contient dix enregistrements PhysioNet et un signal synthétique (`exemple_synthetique.wav`, 10 s, 0,05 : normal) :

| Fichier | Étiquette | `fp32` | `int8` | Verdict (seuil 0,5) | Rôle de la base |
|---|---|---|---|---|---|
| [`physionet_a0001_anormal.wav`](exemples/physionet_a0001_anormal.wav) | anormal | 0,439 | 0,435 | normal (erreur) | validation |
| [`physionet_a0002_anormal.wav`](exemples/physionet_a0002_anormal.wav) | anormal | 0,985 | 0,985 | anormal | validation |
| [`physionet_a0006_anormal.wav`](exemples/physionet_a0006_anormal.wav) | anormal | 0,937 | 0,937 | anormal | validation |
| [`physionet_a0014_anormal.wav`](exemples/physionet_a0014_anormal.wav) | anormal | 0,840 | 0,840 | anormal | validation |
| [`physionet_c0001_anormal.wav`](exemples/physionet_c0001_anormal.wav) | anormal | 0,759 | 0,760 | anormal | entraînement |
| [`physionet_a0007_normal.wav`](exemples/physionet_a0007_normal.wav) | normal | 0,155 | 0,153 | normal | validation |
| [`physionet_a0016_normal.wav`](exemples/physionet_a0016_normal.wav) | normal | 0,489 | 0,487 | normal | validation |
| [`physionet_a0025_normal.wav`](exemples/physionet_a0025_normal.wav) | normal | 0,266 | 0,263 | normal | validation |
| [`physionet_b0002_normal.wav`](exemples/physionet_b0002_normal.wav) | normal | 0,294 | 0,293 | normal | entraînement |
| [`physionet_d0001_normal.wav`](exemples/physionet_d0001_normal.wav) | normal | 0,161 | 0,156 | normal | entraînement |

Aucun de ces enregistrements n'est un vrai test : la base a a servi à l'arrêt anticipé du modèle livré, et les bases b, c et d à son entraînement. Ils montrent comment fonctionne la démonstration, pas sa performance. Le modèle se trompe sur `a0001`, ce qui correspond à sa sensibilité de 0,41 sur la base a.

Les bruits du cœur sont surtout entre 20 et 150 Hz : mieux vaut les écouter avec un casque.

<table>
  <tr>
    <td align="center"><img src="results/figures/21_interface_audio_verdict_anormal.png" alt="Verdict anormal" width="440"/><br/><sub><code>physionet_a0002_anormal.wav</code> : anormal (int8 : 0,985)</sub></td>
    <td align="center"><img src="results/figures/22_interface_audio_verdict_normal.png" alt="Verdict normal" width="440"/><br/><sub><code>physionet_a0007_normal.wav</code> : normal (int8 : 0,153)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="results/figures/18_interface_anormal.png" alt="Page complète, enregistrement anormal" width="440"/><br/><sub>Page complète, enregistrement anormal</sub></td>
    <td align="center"><img src="results/figures/19_interface_normal.png" alt="Page complète, enregistrement normal" width="440"/><br/><sub>Page complète, enregistrement normal</sub></td>
  </tr>
</table>

<p align="center">
  <img src="results/figures/20_interface_compression.png" alt="Onglet compression et code embarqué" width="760"/><br/>
  <sub>Onglet compression et code embarqué</sub>
</p>

## Conclusion

Le but était de classer des enregistrements PCG en normal ou anormal avec un modèle assez petit pour un microcontrôleur, et de vérifier s'il fonctionne encore sur des enregistrements d'une autre source.

Côté taille, le résultat est bon : TC-ResNet8 en `int8` tient dans 25,7 Ko sans perte de précision mesurable. En comparaison, TC-ResNet6 obtient 0,641 avec 10,5 Ko. Le code C99 est généré, mais il calcule encore en `float32` et n'a pas été testé sur une carte. Le prétraitement reste à écrire en C.

Côté précision, le MAcc est de 0,634 en LODO. C'est plus que l'algorithme de référence du challenge (0,59), mais loin des 0,818 obtenus en plis aléatoires, et trop peu pour un usage clinique autonome. Prendre un réseau plus gros ou d'une autre famille n'a pas aidé. Choisir le seuil sur la validation non plus. Il faudrait plutôt réduire l'écart entre les bases et réentraîner avec une normalisation causale pour un usage en flux.

## Livrables
Article scientifique IEEE (`article/main.tex`), code source, présentation orale avec démonstration.

## Articles
Voici l'article du projet : [`article/IEEE_Article_PCG_Rania_Steve_Adrien.pdf`](article/IEEE_Article_PCG_Rania_Steve_Adrien.pdf) (dernière mise à jour : 25 décembre 2026).

Sources LaTeX : [`article/main.tex`](article/main.tex) et [`article/references.bib`](article/references.bib) (25 références).

<details open>
<summary>Aperçu des pages de l'article</summary>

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
  </tr>
</table>

</details>

---

Réalisé par ANTON NELCON Steve, MOULAI HACENE Rania et LIMACHE Adrien dans le cadre du module Optimisation des modèles, Master 2 Ingénierie en Intelligence Artificielle, Université Paris 8 (décembre 2026).

