#!/usr/bin/env bash
# Évaluation LODO complète de l'élagage (torch.nn.utils.prune) et des combinaisons de compression.
# Nécessite data/ et data/mfcc_2.5/ (ou exécuter `python -m pcg.compression --profil` sans data/).
set -e
python -m pcg.compression --profil
python -m pcg.compression
python -m pcg.deploiement
