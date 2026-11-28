#!/bin/bash
# Régénère tout ce qui répond au retour de l'enseignant (coût du modèle, analyse statistique, comparaison avec la littérature, figures 3 à 9). Le rapport (docs/rapport.docx) est ensuite édité directement dans Word.
# Ne réentraîne rien : lit results/resultats.csv. Usage (depuis la racine du projet) : bash scripts/lancer_cout.sh
python -m pcg.cout          # results/cout_modeles.csv, figure 6
python -m pcg.analyse       # results/couches.csv, results/tests_appaires.csv, figures 7 et 8
python -m pcg.litterature   # results/litterature.csv, figure 9
python -m pcg.figures       # figures 1 à 5 (la 5 est conservée si les données d'ablation sont absentes)
