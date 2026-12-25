# Ablation, largeur et prédiction de la base : comparaison avec l'article

Les fichiers bruts des premiers essais sont perdus. Il en reste les tableaux de `docs/DECISIONS.docx` (historique Git, commit `ed4e1bf`). Les expériences ont été refaites en décembre 2026 avec `pcg/ablation.py`, écrit d'après le protocole de ce document. Ce n'est pas le script d'origine.

LODO, 6 bases x 3 graines, soit 18 exécutions par ligne. Les écarts sont appariés avec la configuration complète (± erreur standard sur les 18 exécutions). Cette erreur est indicative : les 18 exécutions ne portent que sur 6 bases.

| Configuration | MAcc d'origine | MAcc recalculé | Écart d'origine | Écart recalculé |
|---|---|---|---|---|
| Complète (largeur x0,5, 16 169 paramètres) | 0,626 | 0,637 | | |
| Sans normalisation par enregistrement | 0,454 | 0,442 | -0,171 | -0,195 ± 0,044 |
| Sans poids par base | 0,627 | 0,624 | +0,002 | -0,013 ± 0,014 |
| Sans validation par base entière | 0,620 | 0,612 | -0,006 | -0,025 ± 0,014 |
| Sans poids par enregistrement | 0,621 | 0,643 | -0,005 | +0,006 ± 0,012 |
| Modèle de départ (graines 10, 11, 12) | 0,506 | 0,515 | | |
| Largeur x0,375 (9 220 paramètres) | 0,639 | 0,636 | +0,014 | -0,001 ± 0,010 |
| Largeur x0,625 (25 056 paramètres, retenue) | 0,648 | 0,633 | +0,023 | -0,004 ± 0,013 |

| Prédiction de la base (exactitude équilibrée, hasard 0,17) | Origine | Recalcul |
|---|---|---|
| Moyenne et écart-type des MFCC bruts | 0,65 | 0,63 |
| Forme de la distribution | 0,57 | 0,58 |

## Lecture

- L'effet de la normalisation par enregistrement est confirmé. C'est le seul qui dépasse nettement l'erreur.
- Les autres réglages n'ont pas d'effet établi, mais leurs écarts ne sont plus tous inférieurs à 0,01 : la validation par base entière atteint 0,025.
- L'avantage de la largeur x0,625 n'est pas retrouvé. Les trois largeurs sont équivalentes à la précision de la mesure.
- Sans normalisation, le modèle est moins bon que le modèle de départ, comme dans les premiers essais. Les graines diffèrent, donc la cause n'est pas établie.

Fichiers : `results/ablation_runs.csv` (une ligne par exécution), `results/ablation_resume.csv`, `results/prediction_base.csv`.
