# Déploiement embarqué de TC-ResNet8 (C99 autonome)

Généré par `python -m pcg.deploiement` à partir de `models/meilleur_modele.pt` (BatchNorm fusionnées, poids `int8`).

## Empreinte mémoire

- **Flash (constantes)** : 24645 octets de poids `int8_t` (24.1 Ko) + 1648 octets d'échelles/biais `float32` (1.6 Ko) + 104 octets (`mu`/`sd`), soit **25.8 Ko** au total.
- **SRAM (activations)** : 4 tampons statiques de 750 `float` = 12 000 octets (11,7 Ko) en `float32`, réductibles à ~3,0 Ko avec des tampons `int8_t` sous CMSIS-NN / TFLite Micro (pic instantané : 1,7 Ko). Zéro `malloc`.

## Compilation et vérification sur PC

```bash
gcc -O2 -Wall -Wextra embarque/tcresnet8_infer.c embarque/main_test.c -lm -o test_embarque
./test_embarque
```

## Cibles microcontrôleurs

- **ARM Cortex-M4 / M7** : compiler avec `arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard` ; pour exploiter le SIMD `SMLAD`, remplacer `conv1d_int8` par `arm_convolve_1xN_s8_fast` (CMSIS-NN).
- **ESP32 / ESP32-S3** : intégrer `tcresnet8_int8.h` et `tcresnet8_infer.c` comme composant ESP-IDF (ou convertir `models/tcresnet8.onnx` via `esp-dl`).
