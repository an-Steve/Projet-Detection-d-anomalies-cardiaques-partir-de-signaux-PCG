# Synthèse finale — Analyse critique et optimisation de TC-ResNet8 sur PCG

> **Note** : Ce document complète le rapport détaillé [`docs/rapport.docx`](rapport.docx) (53 484 caractères, 9 sections) et l'article scientifique [`article/main.tex`](../article/main.tex) en résumant de façon directement lisible sur GitHub les points clés attendus pour le dépôt final.

---

## 1. Optimisation : choix architecturaux et stratégies

### Pourquoi TC-ResNet8 (convolutions temporelles 1D sur 13 MFCC) ?
- **Invariance et dimension cepstrale** : contrairement aux CNN 2D (Rubin, Noman) qui traitent la carte MFCC ($13 \times 75$) comme une image, les 13 coefficients MFCC ne sont pas invariants par translation sur l'axe fréquentiel. Les traiter comme des canaux d'entrée d'une convolution 1D temporelle supprime les calculs 2D redondants et réduit le pic mémoire d'activations à **1,7 Ko** en `int8` (contre 8,6 à 16,2 Ko en 2D).
- **Champ récepteur et absence de segmentation** : la convolution d'entrée (noyau 3) et les 3 blocs résiduels (noyau 9, pas 2 ; canaux `10 → 15 → 20 → 30`) couvrent plusieurs cycles cardiaques, tandis que le *Global Average Pooling* temporel rend la sortie invariante à la phase du cycle sans segmentation S1/S2.
- **Fusion Conv+BN et spectre PCG** : toutes les convolutions utilisent `bias=False` avant `BatchNorm1d` pour une fusion exacte à l'inférence ; 13 MFCC (sous 400 Hz) suffisent et réduisent le modèle de 66 K à **25 056 paramètres** (0,43 M MACs).

### Comparaison des stratégies d'optimisation (LODO, 18 exécutions)

| Stratégie | Configuration | Taille poids | Calcul / Fenêtres | MAcc | Δ MAcc |
|---|---|---|---|---|---|
| Réduction de profondeur | TC-ResNet6 (2 blocs) | 10,5 Ko (`int8`) | 0,29 M MACs (-33 %) | 0,641 | -0,001 |
| Distillation | TC-ResNet4 distillé | 3,9 Ko (`int8`) | 0,16 M MACs (-63 %) | 0,635 | -0,007 |
| PTQ uniforme `int8` | Poids + activations `int8` | 25,7 Ko (34,5 Ko total) | 0,43 M MACs | 0,636 | +0,002 |
| PTQ mixte (2–8 bits) | Budget 11 Ko (3,0 bits moy.) | 10,7 Ko (-58 %) | 0,43 M MACs | 0,632 | -0,002 |
| Décision anticipée (complète) | $k_{\min}$ et marge sur val. | 25,7 Ko | 5,6 fen./enreg. (-73 %) | 0,625 | -0,009 |
| Décision anticipée (causale) | Flux déployable sans réentr. | 25,7 Ko | 3,4 fen./enreg. (-84 %) | 0,599 | -0,036 |

### Élagage (`torch.nn.utils.prune`), combinaisons et meilleur résultat

![Synthèse comparative des techniques de compression](../results/figures/17_compression_synthese.png)

- **Techniques combinées** (`pcg/compression.py`) :
  - **Élagage non structuré L1 (`global_unstructured`) + `int8`** : à 50 % et 70 % de parcimonie, la taille compressée `zlib` passe de **24,8 Ko** à **17,9 Ko (-28 %)** et **12,8 Ko (-48,5 %)** avec une perturbation modérée des logits sur entrée synthétique.
  - **Élagage structuré de filtres (`ln_structured` sur `bloc.conv[0]`) + `int8`** : réduit les MACs actifs de **429 630 à 319 020 (-25,7 %)** à 30 % d'élagage (et 233 880 à 50 %), mais nécessite un réentraînement pour limiter la dérive des logits.
- **Quel est le meilleur résultat ?**
  - **Meilleur résultat sans perte ni réentraînement (référence embarquée)** : **PTQ uniforme `int8`** (MAcc LODO **0,636**, $+0{,}002$ vs `fp32`, 25,7 Ko poids+échelles, 1,7 Ko d'activations), exporté en C99 autonome sans `malloc` dans [`embarque/`](../embarque/README.md).
  - **Meilleur compromis global précision / taille / calcul** : **TC-ResNet6** (MAcc **0,641**, 10,5 Ko en `int8`, 0,29 M MACs).
  - **Taille minimale** : **TC-ResNet4 distillé** (3,9 Ko en `int8`, MAcc **0,635**, $p=0{,}094$) ou **PTQ mixte 3 bits** (10,7 Ko, MAcc **0,632**).

---

## 2. Performances : généralisation inter-bases et analyse des erreurs

En validation croisée aléatoire (5 plis), TC-ResNet8 atteint **0,818** de MAcc, mais ce protocole est optimiste faute d'identifiant patient. En protocole strict **LODO** (*Leave-One-Database-Out*), il obtient **0,642 ± 0,089** (et **0,634** sur le jeu réentraîné pour la sauvegarde des probabilités), au-dessus des 0,59 de la référence du challenge.

| Base | Enreg. | % anorm. | MAcc [IC 95 %] | Se | Sp | AUC | VP / FN / VN / FP |
|---|---|---|---|---|---|---|---|
| a | 409 | 71,4 | 0,601 [0,565 ; 0,629] | 0,326 | 0,875 | 0,657 | 95,3 / 196,7 / 102,3 / 14,7 |
| b | 490 | 21,2 | 0,585 [0,542 ; 0,624] | 0,737 | 0,434 | 0,668 | 76,7 / 27,3 / 167,3 / 218,7 |
| c | 31 | 77,4 | 0,794 [0,694 ; 0,886] | 0,778 | 0,810 | 0,923 | 18,7 / 5,3 / 5,7 / 1,3 |
| d | 55 | 50,9 | 0,665 [0,551 ; 0,775] | 0,762 | 0,568 | 0,726 | 21,3 / 6,7 / 15,3 / 11,7 |
| e | 2 141 | 8,5 | 0,619 [0,592 ; 0,644] | 0,601 | 0,637 | 0,676 | 110,0 / 73,0 / 1 247,3 / 710,7 |
| f | 114 | 29,8 | 0,542 [0,521 ; 0,571] | 1,000 | 0,083 | 0,600 | 34,0 / 0,0 / 6,7 / 73,3 |

- **Deux régimes d'erreur opposés** : sous-prédiction sur `a` ($\bar{p}_0 = 0{,}270$, $\bar{p}_1 = 0{,}396$, dominance de faux négatifs) et sur-prédiction sur `f` ($\bar{p}_0 = 0{,}813$, $\bar{p}_1 = 0{,}886$, $\text{Sp}=0{,}083$) et `b` ($\text{Sp}=0{,}434$, dominance de faux positifs).
- **Impact volumétrique de `e`** : 66 % des enregistrements pour 8,5 % d'anormaux ; `e` génère **69 % des faux positifs cumulés** (710,7 / 1 030,3).
- **Séparabilité vs calibration** : l'AUC reste $\ge 0{,}600$ et $\bar{p}_1 > \bar{p}_0$ sur toutes les bases. La chute en LODO s'explique donc autant par un **décalage de calibration du seuil 0,5** entre bases que par une perte de pouvoir discriminant.

---

## 3. Coût computationnel et compromis embarqué

- **SRAM vs Flash** : sur microcontrôleur (ARM Cortex-M4/M7, ESP32), la contrainte critique est la RAM d'activations (**1,7 Ko** pour TC-ResNet8 en `int8`, soit 5 à 10× moins que les CNN 2D). Le fichier complet [`models/tcresnet8_int8.pt`](../models/tcresnet8_int8.pt) pèse **34,5 Ko**.
- **Plancher du prétraitement** : le filtrage (5,05 ms / 20 s) et les MFCC (0,29 ms / fenêtre) représentent **14,4 %** du temps total en lot de 1 et jusqu'à **65 %** en lot de 64 (~10 ms incompressibles par enregistrement).
- **Front de Pareto** : parmi les 15 modèles de 5 familles testés, se détachent la régression logistique (79 params, 0,624), **TC-ResNet6** (10,8 K params, 27 ms, 0,641), **TC-ResNet8** (25,1 K params, 41 ms, 0,642) et le CNN 1D sans raccourcis (23,9 K params, 28 ms, 0,651). Le GRU (0,624) est 5,5× plus lent en lot de 1 (9,5 ms vs 1,7 ms) à cause de la séquentialité.

---

## 4. Déploiement embarqué (C99) et interface de démonstration

- **Export C99 autonome ([`embarque/`](../embarque/README.md))** : généré par `python -m pcg.deploiement` à partir de `models/meilleur_modele.pt` (BatchNorm fusionnées, poids `int8`). Empreinte : **24 645 octets** de poids `int8_t` + **1 648 octets** d'échelles/biais `float32` + 104 octets (`mu`/`sd`), et 4 tampons statiques sans `malloc`, prêt pour ARM Cortex-M (CMSIS-NN) ou ESP32.
- **Interface web de démonstration ([`app.py`](../app.py))** : lancée par `streamlit run app.py` (`http://localhost:8501`), elle compare en direct **TC-ResNet8 `fp32` vs `int8`** (signal filtré, probabilités par fenêtre, carte MFCC) sur les deux enregistrements réels PhysioNet 2016 placés dans `exemples/` :
  - [`exemples/physionet_a0001_anormal.wav`](../exemples/physionet_a0001_anormal.wav) (`label = 1`) → **ANORMAL** (`fp32 = 0,5185` | `int8 = 0,5137`)
  - [`exemples/physionet_a0007_normal.wav`](../exemples/physionet_a0007_normal.wav) (`label = -1`) → **NORMAL** (`fp32 = 0,2704` | `int8 = 0,2671`)

<table>
  <tr>
    <td align="center"><img src="../results/figures/18_interface_anormal.png" alt="Interface — physionet_a0001_anormal.wav" width="420"/><br/><sub><b>physionet_a0001_anormal.wav</b> → ANORMAL (int8 : 0,514)</sub></td>
    <td align="center"><img src="../results/figures/19_interface_normal.png" alt="Interface — physionet_a0007_normal.wav" width="420"/><br/><sub><b>physionet_a0007_normal.wav</b> → NORMAL (int8 : 0,267)</sub></td>
  </tr>
</table>

---

## 5. Contributions, limites et perspectives

- **Contributions** : (1) quantification stricte de l'écart aléatoire/LODO avec contrôle MD5 ; (2) banc d'essai équitable et testé statistiquement sur 15 modèles ; (3) démonstration du rôle majeur de la normalisation par enregistrement (+0,136 en LODO) et de sa limite (signature de source résiduelle et décalage de calibration) ; (4) cartographie complète des compromis compression/latence (quantification, distillation, élagage `torch.nn.utils.prune`, décision anticipée), export C99 autonome et démonstrateur Streamlit.
- **Limites** : largeur de TC-ResNet8 réglée en LODO ; mesures sur PC (~30 % de variance) et quantification simulée ; prétraitement de référence non causal ; absence d'identifiant patient ; étiquetage au niveau de l'enregistrement entier ; non-déterminisme GPU (~0,03).
- **Perspectives** : réentraînement avec normalisation causale glissante et filtre IIR causal, portage C / CMSIS-NN sur carte pour mesurer RAM, latence et énergie réelles, et élagage structuré + QAT (*Quantization-Aware Training*).
