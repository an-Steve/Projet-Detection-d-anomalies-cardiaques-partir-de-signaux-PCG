#!/bin/bash
# Distillation en LODO : l'élève (TC-ResNet4 ou TC-ResNet6) imite la moyenne des 3 TC-ResNet8 du même pli
# (models/comparaison/lodo_x_g10..12.pt, à produire d'abord avec scripts/lancer_comparaison.sh ou pcg.train).
# 6 processus (2 élèves x 3 graines), chacun sur les 6 plis ; un CSV par processus.
# Usage (depuis la racine du projet) : nohup bash scripts/lancer_distillation.sh > distillation.log 2>&1 &
mkdir -p results/distillation
for modele in tcresnet4 tcresnet6; do
  for graine in 10 11 12; do
    (
      export OMP_NUM_THREADS=2
      for pli in lodo_a lodo_b lodo_c lodo_d lodo_e lodo_f; do
        echo "=== $modele $pli graine $graine"
        python -m pcg.train --modele $modele --pli $pli --graine $graine --distiller --sans-sauvegarde --fichier results/distillation/${modele}_g${graine}.csv
      done
      echo "FINI $modele $graine"
    ) > results/distillation/${modele}_g${graine}.log 2>&1 &
  done
done
wait
echo FINI
