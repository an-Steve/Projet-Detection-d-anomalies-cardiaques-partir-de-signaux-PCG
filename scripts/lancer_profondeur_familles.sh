#!/bin/bash
# Entraîne, en LODO (6 plis x graines 10, 11, 12), les réseaux de l'étude de profondeur et des autres familles.
# Un processus par réseau, chacun avec 2 threads ; un CSV par réseau (pas d'écriture concurrente).
# Usage (depuis la racine du projet) : nohup bash scripts/lancer_profondeur_familles.sh > profondeur.log 2>&1 &
mkdir -p results/profondeur
for modele in tcresnet4 tcresnet6 tcresnet10 tcresnet12 mlp cnn1d gru transformeur; do
  (
    export OMP_NUM_THREADS=2
    for graine in 10 11 12; do
      for pli in lodo_a lodo_b lodo_c lodo_d lodo_e lodo_f; do
        echo "=== $modele $pli graine $graine"
        python -m pcg.train --modele $modele --pli $pli --graine $graine --sans-sauvegarde --fichier results/profondeur/$modele.csv
      done
    done
    echo "FINI $modele"
  ) > results/profondeur/$modele.log 2>&1 &
done
wait
echo FINI
