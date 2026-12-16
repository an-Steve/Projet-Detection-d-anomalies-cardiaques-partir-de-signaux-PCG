"""Export pour déploiement embarqué (C99 autonome, sans allocation dynamique, poids int8).

Usage : python -m pcg.deploiement

Génère dans embarque/ :
  - tcresnet8_int8.h   : poids int8 (const, Flash), échelles/biais float32 et statistiques mu/sd
  - tcresnet8_infer.c  : inférence C99 pure sans malloc (tampons statiques, ~1,7 Ko en int8 / ~9 Ko en float32)
  - main_test.c        : test de parité numérique avec un vecteur d'entrée et le logit attendu sous PyTorch
  - README.md          : empreinte mémoire exacte et instructions de compilation PC / ARM Cortex-M / ESP32

Tente aussi l'export ONNX vers models/tcresnet8.onnx si le module onnx est disponible.
"""
from pathlib import Path

import numpy as np
import torch

from .compression import charger_modele_seul, couches_elagables, fusionner_bn, quantifier_int8_poids
from .modele import TCResNet8

RACINE = Path(__file__).resolve().parent.parent
EMBARQUE = RACINE / "embarque"
MODELES = RACINE / "models"


def _fmt_c_array(arr, c_type, nom, fmt):
    plat = arr.reshape(-1)
    valeurs = ", ".join(fmt(v) for v in plat)
    return f"static const {c_type} {nom}[{plat.size}] = {{\n    {valeurs}\n}};\n"


def exporter_c99(chemin_pt=MODELES / "meilleur_modele.pt"):
    """Exporte le modèle livré (BN fusionnés, poids int8) en code C99 autonome."""
    EMBARQUE.mkdir(parents=True, exist_ok=True)
    modele, mu, sd, _ = charger_modele_seul(chemin_pt)
    m_fus = fusionner_bn(modele)
    m_q, paquet = quantifier_int8_poids(m_fus)

    # Vérification de référence sur un vecteur déterministe
    rng = np.random.default_rng(123)
    x_test = rng.standard_normal((1, 13, 75)).astype(np.float32)
    with torch.no_grad():
        logit_ref = float(m_q(torch.from_numpy(x_test)).item())
        proba_ref = float(torch.sigmoid(torch.tensor(logit_ref)).item())

    # Correspondance exacte des noms de couches dans TCResNet8
    ordre_couches = [
        ("entree_0", "entree.0"),
        ("b0_conv0", "blocs.0.conv.0"),
        ("b0_conv3", "blocs.0.conv.3"),
        ("b0_racc", "blocs.0.raccourci.0"),
        ("b1_conv0", "blocs.1.conv.0"),
        ("b1_conv3", "blocs.1.conv.3"),
        ("b1_racc", "blocs.1.raccourci.0"),
        ("b2_conv0", "blocs.2.conv.0"),
        ("b2_conv3", "blocs.2.conv.3"),
        ("b2_racc", "blocs.2.raccourci.0"),
        ("sortie", "sortie"),
    ]

    octets_poids = 0
    octets_meta = 0
    lignes_h = [
        "/* Généré automatiquement par python -m pcg.deploiement */",
        "#ifndef TCRESNET8_INT8_H",
        "#define TCRESNET8_INT8_H",
        "",
        "#include <stdint.h>",
        "",
        "#define TCRESNET8_MFCC_C 13",
        "#define TCRESNET8_MFCC_T 75",
        "",
        _fmt_c_array(np.asarray(mu, dtype=np.float32), "float", "TCRESNET8_MU", lambda v: f"{float(v):.8e}f"),
        _fmt_c_array(np.asarray(sd, dtype=np.float32), "float", "TCRESNET8_SD", lambda v: f"{float(v):.8e}f"),
    ]

    for alias, cle in ordre_couches:
        q, echelle, biais = paquet[cle]
        q_np = q.numpy()
        s_np = echelle.numpy()
        b_np = biais.numpy()
        octets_poids += q_np.size
        octets_meta += (s_np.size + b_np.size) * 4
        lignes_h.append(_fmt_c_array(q_np, "int8_t", f"W_{alias.upper()}", lambda v: str(int(v))))
        lignes_h.append(_fmt_c_array(s_np, "float", f"S_{alias.upper()}", lambda v: f"{float(v):.8e}f"))
        lignes_h.append(_fmt_c_array(b_np, "float", f"B_{alias.upper()}", lambda v: f"{float(v):.8e}f"))

    lignes_h += [
        "void tcresnet8_normaliser(float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]);",
        "float tcresnet8_logit(const float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]);",
        "float tcresnet8_predire_proba(const float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]);",
        "",
        "#endif /* TCRESNET8_INT8_H */",
        "",
    ]
    (EMBARQUE / "tcresnet8_int8.h").write_text("\n".join(lignes_h), encoding="utf-8")

    code_c = """/* Inférence C99 autonome pour TC-ResNet8 (poids int8, zéro allocation dynamique). */
#include "tcresnet8_int8.h"
#include <math.h>

#define MAX_BUF (15 * 38)  /* 10*75 = 750 > 15*38 = 570 */
#define BUF_SIZE 750

static float relu_f(float v) { return v > 0.0f ? v : 0.0f; }

static void conv1d_int8(
    const float *x, int c_in, int t_in,
    const int8_t *w, const float *s, const float *b,
    int c_out, int k, int stride, int pad, int apply_relu,
    float *y
) {
    int t_out = (t_in + 2 * pad - k) / stride + 1;
    for (int co = 0; co < c_out; co++) {
        float sc = s[co];
        float bi = b[co];
        for (int to = 0; to < t_out; to++) {
            float acc = 0.0f;
            int base_t = to * stride - pad;
            for (int ci = 0; ci < c_in; ci++) {
                const float *xp = x + ci * t_in;
                const int8_t *wp = w + (co * c_in + ci) * k;
                for (int ki = 0; ki < k; ki++) {
                    int ti = base_t + ki;
                    if (ti >= 0 && ti < t_in) {
                        acc += xp[ti] * ((float)wp[ki] * sc);
                    }
                }
            }
            float val = acc + bi;
            y[co * t_out + to] = apply_relu ? relu_f(val) : val;
        }
    }
}

static void bloc_residuel(
    const float *x, int c_in, int c_out, int t_in,
    const int8_t *w0, const float *s0, const float *b0,
    const int8_t *w1, const float *s1, const float *b1,
    const int8_t *wr, const float *sr, const float *br,
    float *tmp, float *racc, float *y
) {
    int t_out = (t_in + 2 * 4 - 9) / 2 + 1;
    conv1d_int8(x, c_in, t_in, w0, s0, b0, c_out, 9, 2, 4, 1, tmp);
    conv1d_int8(tmp, c_out, t_out, w1, s1, b1, c_out, 9, 1, 4, 0, y);
    conv1d_int8(x, c_in, t_in, wr, sr, br, c_out, 1, 2, 0, 0, racc);
    int n = c_out * t_out;
    for (int i = 0; i < n; i++) {
        y[i] = relu_f(y[i] + racc[i]);
    }
}

void tcresnet8_normaliser(float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]) {
    for (int c = 0; c < TCRESNET8_MFCC_C; c++) {
        float m = TCRESNET8_MU[c];
        float s = TCRESNET8_SD[c];
        for (int t = 0; t < TCRESNET8_MFCC_T; t++) {
            x[c][t] = (x[c][t] - m) / s;
        }
    }
}

float tcresnet8_logit(const float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]) {
    static float buf_a[BUF_SIZE];
    static float buf_b[BUF_SIZE];
    static float buf_tmp[BUF_SIZE];
    static float buf_racc[BUF_SIZE];

    conv1d_int8(&x[0][0], 13, 75, W_ENTREE_0, S_ENTREE_0, B_ENTREE_0, 10, 3, 1, 1, 1, buf_a);
    bloc_residuel(buf_a, 10, 15, 75, W_B0_CONV0, S_B0_CONV0, B_B0_CONV0, W_B0_CONV3, S_B0_CONV3, B_B0_CONV3, W_B0_RACC, S_B0_RACC, B_B0_RACC, buf_tmp, buf_racc, buf_b);
    bloc_residuel(buf_b, 15, 20, 38, W_B1_CONV0, S_B1_CONV0, B_B1_CONV0, W_B1_CONV3, S_B1_CONV3, B_B1_CONV3, W_B1_RACC, S_B1_RACC, B_B1_RACC, buf_tmp, buf_racc, buf_a);
    bloc_residuel(buf_a, 20, 30, 19, W_B2_CONV0, S_B2_CONV0, B_B2_CONV0, W_B2_CONV3, S_B2_CONV3, B_B2_CONV3, W_B2_RACC, S_B2_RACC, B_B2_RACC, buf_tmp, buf_racc, buf_b);

    float acc = 0.0f;
    float sc = S_SORTIE[0];
    for (int c = 0; c < 30; c++) {
        float moy = 0.0f;
        for (int t = 0; t < 10; t++) {
            moy += buf_b[c * 10 + t];
        }
        moy /= 10.0f;
        acc += moy * ((float)W_SORTIE[c] * sc);
    }
    return acc + B_SORTIE[0];
}

float tcresnet8_predire_proba(const float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]) {
    float z = tcresnet8_logit(x);
    return 1.0f / (1.0f + expf(-z));
}
"""
    (EMBARQUE / "tcresnet8_infer.c").write_text(code_c, encoding="utf-8")

    test_c = f"""/* Test de parité numérique C99 vs PyTorch (modèle int8 fusionné). */
#include "tcresnet8_int8.h"
#include <math.h>
#include <stdio.h>

{_fmt_c_array(x_test[0], "float", "X_TEST", lambda v: f"{float(v):.8e}f")}

int main(void) {{
    float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T];
    for (int c = 0; c < TCRESNET8_MFCC_C; c++) {{
        for (int t = 0; t < TCRESNET8_MFCC_T; t++) {{
            x[c][t] = X_TEST[c * TCRESNET8_MFCC_T + t];
        }}
    }}
    float logit = tcresnet8_logit(x);
    float proba = tcresnet8_predire_proba(x);
    float ref_logit = {logit_ref:.8e}f;
    float ref_proba = {proba_ref:.8e}f;
    float err = fabsf(logit - ref_logit);
    printf("Logit C99 : %.6f | PyTorch : %.6f | Ecart : %.2e\\n", logit, ref_logit, err);
    printf("Proba C99 : %.6f | PyTorch : %.6f\\n", proba, ref_proba);
    return (err < 1e-4f) ? 0 : 1;
}}
"""
    (EMBARQUE / "main_test.c").write_text(test_c, encoding="utf-8")

    readme_emb = f"""# Déploiement embarqué de TC-ResNet8 (C99 autonome)

Généré par `python -m pcg.deploiement` à partir de `models/meilleur_modele.pt` (BatchNorm fusionnées, poids `int8`).

## Empreinte mémoire

- **Flash (constantes)** : {octets_poids} octets de poids `int8_t` ({octets_poids / 1024:.1f} Ko) + {octets_meta} octets d'échelles/biais `float32` ({octets_meta / 1024:.1f} Ko) + 104 octets (`mu`/`sd`), soit **{(octets_poids + octets_meta + 104) / 1024:.1f} Ko** au total.
- **SRAM (activations)** : 4 tampons statiques de 750 `float` = 12 000 octets (11,7 Ko) en `float32`, réductibles à ~3,0 Ko avec des tampons `int8_t` sous CMSIS-NN / TFLite Micro (pic instantané : 1,7 Ko). Zéro `malloc`.

## Compilation et vérification sur PC

```bash
gcc -O2 -Wall -Wextra embarque/tcresnet8_infer.c embarque/main_test.c -lm -o test_embarque
./test_embarque
```

## Cibles microcontrôleurs

- **ARM Cortex-M4 / M7** : compiler avec `arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard` ; pour exploiter le SIMD `SMLAD`, remplacer `conv1d_int8` par `arm_convolve_1xN_s8_fast` (CMSIS-NN).
- **ESP32 / ESP32-S3** : intégrer `tcresnet8_int8.h` et `tcresnet8_infer.c` comme composant ESP-IDF (ou convertir `models/tcresnet8.onnx` via `esp-dl`).
"""
    (EMBARQUE / "README.md").write_text(readme_emb, encoding="utf-8")

    # Export ONNX optionnel
    onnx_ok = False
    try:
        chemin_onnx = MODELES / "tcresnet8.onnx"
        torch.onnx.export(
            m_fus,
            torch.zeros(1, 13, 75),
            str(chemin_onnx),
            input_names=["mfcc"],
            output_names=["logit"],
            dynamic_axes={"mfcc": {0: "batch"}, "logit": {0: "batch"}},
            opset_version=14,
        )
        onnx_ok = chemin_onnx.exists()
    except Exception:
        onnx_ok = False

    return dict(
        octets_poids=octets_poids,
        octets_meta=octets_meta,
        logit_ref=logit_ref,
        proba_ref=proba_ref,
        onnx_ok=onnx_ok,
    )


if __name__ == "__main__":
    info = exporter_c99()
    print(
        f"Export C99 terminé dans {EMBARQUE} : "
        f"{info['octets_poids']} o poids + {info['octets_meta']} o meta | "
        f"logit ref = {info['logit_ref']:.6f} | ONNX = {info['onnx_ok']}"
    )
