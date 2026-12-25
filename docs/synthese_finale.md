# Synthèse du projet : TC-ResNet8 sur des sons cardiaques

Ce document résume les choix, les résultats et les limites. Les détails sont dans l'article ([`article/main.tex`](../article/main.tex)).

## 1. Choix du modèle et compression

TC-ResNet8 prend les 13 MFCC comme canaux d'entrée et applique des convolutions sur le temps seulement. Il compte 25 056 paramètres et demande 0,43 M de MACs par fenêtre de 2,5 s. Son pic d'activations est de 1,7 Ko en `int8`, contre 8,6 à 16,2 Ko pour les trois réseaux de comparaison. Une moyenne sur le temps évite de segmenter les bruits S1 et S2.

Résultats en LODO sur 18 exécutions. Les écarts sont calculés par rapport à la seconde série d'entraînements (0,634). Par rapport à la première (0,642), les deux premières lignes donneraient -0,001 et -0,007.

| Stratégie | Configuration | Taille poids | Calcul / Fenêtres | MAcc | Δ MAcc |
|---|---|---|---|---|---|
| Réduction de profondeur | TC-ResNet6 (2 blocs) | 10,5 Ko (`int8`) | 0,29 M MACs (-33 %) | 0,641 | +0,006 |
| Distillation | TC-ResNet4 distillé | 3,9 Ko (`int8`) | 0,16 M MACs (-63 %) | 0,635 | +0,001 |
| PTQ uniforme `int8` | Poids + activations `int8` | 25,7 Ko | 0,43 M MACs | 0,636 | +0,002 |
| PTQ mixte (2 à 8 bits) | Budget 11 Ko (3,0 bits moy.) | 10,7 Ko (-58 %) | 0,43 M MACs | 0,632 | -0,002 |
| Élagage 30 % + `int8` | Poids les plus faibles à zéro | 21,7 Ko (zlib) | 0,43 M MACs | 0,641 | +0,006 |
| Élagage 50 % + `int8` | Poids les plus faibles à zéro | 17,9 Ko (zlib) | 0,43 M MACs | 0,611 | -0,023 |
| Élagage de filtres 30 % + `int8` | 1re convolution de chaque bloc | 22,3 Ko (zlib) | 0,32 M MACs (-26 %) | 0,546 | -0,089 |
| Décision anticipée (complète) | $k_{\min}$ et marge sur val. | 25,7 Ko | 5,6 fen./enreg. (-73 %) | 0,625 | -0,009 |
| Décision anticipée (causale) | Fenêtres déjà vues, sans réentr. | 25,7 Ko | 3,4 fen./enreg. (-84 %) | 0,599 | -0,036 |
| `int8` + décision anticipée | Normalisation complète | 25,7 Ko | 6,8 fen./enreg. (-67 %) | 0,628 | -0,007 |
| Mixte + décision anticipée | Budget 11 Ko, norm. complète | 10,7 Ko | 2,6 fen./enreg. (-87 %) | 0,604 | -0,030 |

« zlib » : taille des poids, échelles et biais compressés ; le modèle `int8` non élagué fait alors 24,8 Ko.

![Comparaison des techniques de compression](../results/figures/17_compression_synthese.png)

Nous gardons la quantification `int8` uniforme : elle ne fait rien perdre de mesurable. TC-ResNet8 est le modèle principal : sa largeur avait été choisie avant l'étude de profondeur. À titre de comparaison, TC-ResNet6 obtient 0,641 avec 57 % de paramètres en moins. Le gain de la distillation sur TC-ResNet4 n'est pas significatif (p = 0,094).

L'élagage n'est pas retenu. À 30 %, le MAcc est conservé, mais on ne gagne que 3 Ko une fois le fichier compressé. À 50 % et 70 %, le MAcc tombe à 0,611 et 0,538. Retirer 30 % des filtres réduit les MACs de 25,7 %, mais le MAcc tombe à 0,546. Sans réentraînement, la quantification mixte fait mieux (10,7 Ko, 0,632).

La décision anticipée se combine bien avec l'`int8` (0,628 avec 6,8 fenêtres au lieu de 21,0), moins bien avec la quantification mixte (0,604).

## 2. Résultats par base

En plis aléatoires, le MAcc est de 0,818, mais un même patient peut être dans l'entraînement et dans le test. En LODO, il est de 0,634, contre 0,59 pour l'algorithme de référence du challenge. Une première série, dont les poids n'ont pas été conservés, donnait 0,642 ± 0,089 ; elle sert à comparer les réseaux. Le tableau porte sur la seconde série.

| Base | Enreg. | % anorm. | MAcc [IC 95 %] | Se | Sp | AUC | VP / FN / VN / FP |
|---|---|---|---|---|---|---|---|
| a | 409 | 71,4 | 0,601 [0,565 ; 0,629] | 0,326 | 0,875 | 0,657 | 95,3 / 196,7 / 102,3 / 14,7 |
| b | 490 | 21,2 | 0,585 [0,542 ; 0,624] | 0,737 | 0,434 | 0,668 | 76,7 / 27,3 / 167,3 / 218,7 |
| c | 31 | 77,4 | 0,794 [0,694 ; 0,886] | 0,778 | 0,810 | 0,923 | 18,7 / 5,3 / 5,7 / 1,3 |
| d | 55 | 50,9 | 0,665 [0,551 ; 0,775] | 0,762 | 0,568 | 0,726 | 21,3 / 6,7 / 15,3 / 11,7 |
| e | 2 141 | 8,5 | 0,619 [0,592 ; 0,644] | 0,601 | 0,637 | 0,676 | 110,0 / 73,0 / 1 247,3 / 710,7 |
| f | 114 | 29,8 | 0,542 [0,521 ; 0,571] | 1,000 | 0,083 | 0,600 | 34,0 / 0,0 / 6,7 / 73,3 |

Les erreurs changent de sens selon la base. Sur `a`, les probabilités sont trop basses et beaucoup d'anormaux sont manqués. Sur `f` et `b`, elles sont trop hautes et il y a beaucoup de faux positifs. La base `e` produit 69 % des faux positifs (710,7 sur 1 030,3), car elle contient 66 % des enregistrements.

L'AUC reste au-dessus de 0,5 partout, donc le réseau sépare en partie les deux classes, avec des scores décalés d'une base à l'autre. Ce décalage n'explique pas tout : l'AUC moyenne passe de 0,913 en plis aléatoires à 0,708 en LODO.

Choisir le seuil sur la base de validation ne change pas ce constat : +0,009 ± 0,007 de MAcc (`results/seuil_validation.csv`).

## 3. Coût

Un enregistrement prend 41 ms sur PC, dont environ 10 ms de prétraitement (5,05 ms de filtrage pour 20 s de signal, 0,29 ms de MFCC par fenêtre). Le fichier [`models/tcresnet8_int8.pt`](../models/tcresnet8_int8.pt) pèse 34,5 Ko, dont 25,8 Ko de données et 8,7 Ko ajoutés par le format PyTorch.

Six bases ne suffisent pas pour départager statistiquement les 15 modèles. Le CNN 1D sans raccourcis (0,651, 28 ms), TC-ResNet6 (0,641, 27 ms) et la régression logistique (0,624, 79 paramètres) sont proches pour un coût plus faible, mais aucun ne fait nettement mieux que TC-ResNet8 (0,642, 41 ms), que nous gardons comme modèle principal. Le GRU (0,624) est près de six fois plus lent avec un lot de 1.

## 4. Code C et démonstration

`python -m pcg.deploiement` génère le code C99 dans [`embarque/`](../embarque/README.md) : 24 645 octets de poids `int8`, 1 648 octets d'échelles et de biais, 104 octets de normalisation, et quatre tampons statiques (12 000 octets, car les calculs restent en `float32`). Il n'a pas été testé sur une carte.

`streamlit run app.py` lance la démonstration. Elle utilise le même prétraitement que `pcg/predire.py`. Le dossier `exemples/` contient dix enregistrements PhysioNet et un signal synthétique. Par exemple, `a0002` (anormal) obtient 0,985 et `a0007` (normal) 0,153 en `int8`. Le modèle se trompe sur `a0001`, un anormal classé normal (0,435). Ces enregistrements viennent des bases de validation et d'entraînement du modèle livré, donc ils ne mesurent pas sa performance.

<table>
  <tr>
    <td align="center"><img src="../results/figures/18_interface_anormal.png" alt="Enregistrement anormal" width="420"/><br/><sub><code>physionet_a0002_anormal.wav</code> : anormal (int8 : 0,985)</sub></td>
    <td align="center"><img src="../results/figures/19_interface_normal.png" alt="Enregistrement normal" width="420"/><br/><sub><code>physionet_a0007_normal.wav</code> : normal (int8 : 0,153)</sub></td>
  </tr>
</table>

## 5. Limites et suite

- La largeur de TC-ResNet8 a été choisie en LODO sur les mêmes bases, ce qui l'avantage. Son avance sur des réseaux plus étroits (0,648 contre 0,626 et 0,639) n'est pas retrouvée quand on refait les essais (0,633 contre 0,637 et 0,636, voir `docs/ablation.md`).
- Les temps sont ceux d'un PC et varient d'environ 30 %. La quantification est simulée.
- Le filtre et la normalisation utilisent tout l'enregistrement, donc le modèle ne fonctionne pas en flux.
- Il n'y a pas d'identifiant patient, et l'étiquette porte sur l'enregistrement entier.
- L'entraînement sur GPU n'est pas déterministe : les deux séries diffèrent de 0,008 en moyenne, mais une même exécution change de 0,046 en moyenne et de 0,135 au plus.
- La base a (71 % d'anormaux) sert de validation pour cinq bases de test sur six ; ce choix n'a pas été varié.

La suite est d'écrire le prétraitement en C, de mesurer la latence, l'énergie et la RAM sur une carte, puis de réentraîner le réseau après élagage et avec une normalisation causale.
