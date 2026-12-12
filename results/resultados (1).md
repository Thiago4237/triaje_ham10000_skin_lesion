# Resultados comparativos HAM10000 (conjunto de TEST, split por lesion_id)

IC 95% por bootstrap remuestreando lesiones. Variante `+TTA` = promedio de 4 vistas (flips). `ENSEMBLE` = promedio de probabilidades de los modelos entrenados.

## 1. Clasificacion en 7 clases (comparable a los papers)
| Modelo | Accuracy | Balanced acc. | F1 macro | F1 weighted | Precision macro | Recall macro | AUC macro |
|---|---|---|---|---|---|---|---|
| effb0 | 0.831 [0.807-0.852] | 0.695 [0.642-0.743] | 0.684 [0.624-0.726] | 0.830 | 0.703 | 0.695 | 0.961 |
| effb0+TTA | 0.843 [0.820-0.862] | 0.699 [0.641-0.747] | 0.696 [0.634-0.739] | 0.843 | 0.719 | 0.699 | 0.965 |
| effb0_strong | 0.831 [0.807-0.852] | 0.660 [0.605-0.707] | 0.665 [0.611-0.705] | 0.825 | 0.704 | 0.660 | 0.952 |
| effb0_strong+TTA | 0.834 [0.812-0.856] | 0.682 [0.629-0.725] | 0.686 [0.634-0.728] | 0.830 | 0.724 | 0.682 | 0.958 |
| effb0_focal | 0.801 [0.776-0.824] | 0.642 [0.591-0.685] | 0.649 [0.592-0.690] | 0.801 | 0.695 | 0.642 | 0.942 |
| effb0_focal+TTA | 0.811 [0.786-0.833] | 0.647 [0.599-0.691] | 0.651 [0.597-0.695] | 0.809 | 0.702 | 0.647 | 0.949 |
| effb0_meta | 0.810 [0.786-0.834] | 0.663 [0.610-0.717] | 0.656 [0.596-0.699] | 0.813 | 0.671 | 0.663 | 0.957 |
| effb0_meta+TTA | 0.821 [0.797-0.844] | 0.690 [0.632-0.737] | 0.676 [0.612-0.717] | 0.824 | 0.685 | 0.690 | 0.962 |
| baseline | 0.823 [0.799-0.845] | 0.720 [0.666-0.773] | 0.692 [0.637-0.735] | 0.828 | 0.681 | 0.720 | 0.963 |
| baseline+TTA | 0.836 [0.811-0.857] | 0.742 [0.690-0.791] | 0.715 [0.659-0.758] | 0.839 | 0.698 | 0.742 | 0.965 |
| ENSEMBLE+TTA | 0.852 [0.827-0.872] | 0.711 [0.660-0.756] | 0.713 [0.653-0.755] | 0.849 | 0.743 | 0.711 | 0.968 |

> Los papers reportan accuracy global con split aleatorio (posible fuga por lesion). Aqui el accuracy es menos informativo que balanced accuracy y F1 macro por el desbalance (nv ~67%).

## 2. Riesgo binario (peligrosa = mel + bcc + akiec) y calibracion
| Modelo | AUC triaje | AUPRC | ECE triaje | Brier triaje | ECE top-1 |
|---|---|---|---|---|---|
| effb0 | 0.924 [0.904-0.943] | 0.792 | 0.037 | 0.077 | 0.039 |
| effb0+TTA | 0.928 [0.908-0.947] | 0.808 | 0.029 | 0.074 | 0.024 |
| effb0_strong | 0.907 [0.885-0.930] | 0.754 | 0.038 | 0.084 | 0.038 |
| effb0_strong+TTA | 0.918 [0.896-0.940] | 0.776 | 0.039 | 0.080 | 0.044 |
| effb0_focal | 0.897 [0.872-0.921] | 0.731 | 0.062 | 0.094 | 0.080 |
| effb0_focal+TTA | 0.907 [0.885-0.930] | 0.757 | 0.070 | 0.091 | 0.088 |
| effb0_meta | 0.915 [0.894-0.935] | 0.767 | 0.029 | 0.082 | 0.054 |
| effb0_meta+TTA | 0.921 [0.899-0.941] | 0.783 | 0.023 | 0.079 | 0.035 |
| baseline | 0.930 [0.910-0.947] | 0.780 | 0.056 | 0.084 | 0.069 |
| baseline+TTA | 0.935 [0.915-0.952] | 0.794 | 0.046 | 0.079 | 0.047 |
| ENSEMBLE+TTA | 0.937 [0.916-0.955] | 0.827 | 0.036 | 0.071 | 0.050 |

## 3. Punto de operacion de seguridad: umbral elegido en VALIDACION para sensibilidad >= 98%
| Modelo | Umbral | Sensibilidad | Especificidad | VPN | PPV | FN | FP |
|---|---|---|---|---|---|---|---|
| effb0 | 0.039 | 0.952 [0.926-0.977] | 0.645 [0.612-0.674] | 0.983 | 0.379 | 13 | 419 |
| effb0+TTA | 0.046 | 0.944 [0.919-0.969] | 0.645 [0.614-0.678] | 0.981 | 0.378 | 15 | 418 |
| effb0_strong | 0.016 | 0.963 [0.934-0.985] | 0.567 [0.533-0.599] | 0.985 | 0.336 | 10 | 511 |
| effb0_strong+TTA | 0.037 | 0.941 [0.906-0.970] | 0.627 [0.594-0.662] | 0.979 | 0.365 | 16 | 440 |
| effb0_focal | 0.085 | 0.978 [0.956-0.996] | 0.480 [0.451-0.515] | 0.990 | 0.300 | 6 | 613 |
| effb0_focal+TTA | 0.126 | 0.967 [0.937-0.992] | 0.539 [0.509-0.572] | 0.986 | 0.323 | 9 | 544 |
| effb0_meta | 0.036 | 0.929 [0.886-0.967] | 0.648 [0.616-0.681] | 0.976 | 0.376 | 19 | 415 |
| effb0_meta+TTA | 0.052 | 0.933 [0.893-0.970] | 0.678 [0.647-0.708] | 0.978 | 0.398 | 18 | 380 |
| baseline | 0.004 | 0.989 [0.970-1.000] | 0.549 [0.515-0.580] | 0.995 | 0.333 | 3 | 532 |
| baseline+TTA | 0.004 | 0.993 [0.981-1.000] | 0.531 [0.499-0.565] | 0.997 | 0.326 | 2 | 553 |
| ENSEMBLE+TTA | 0.095 | 0.952 [0.919-0.979] | 0.662 [0.627-0.695] | 0.984 | 0.391 | 13 | 399 |

Falsos negativos por clase peligrosa (no marcadas / total en test):
| Modelo | mel | bcc | akiec |
|---|---|---|---|
| effb0 | 10/146 | 1/75 | 2/48 |
| effb0+TTA | 11/146 | 1/75 | 3/48 |
| effb0_strong | 9/146 | 0/75 | 1/48 |
| effb0_strong+TTA | 12/146 | 0/75 | 4/48 |
| effb0_focal | 5/146 | 0/75 | 1/48 |
| effb0_focal+TTA | 8/146 | 0/75 | 1/48 |
| effb0_meta | 16/146 | 0/75 | 3/48 |
| effb0_meta+TTA | 15/146 | 0/75 | 3/48 |
| baseline | 3/146 | 0/75 | 0/48 |
| baseline+TTA | 2/146 | 0/75 | 0/48 |
| ENSEMBLE+TTA | 10/146 | 0/75 | 3/48 |

## 4. Sensibilidad en test segun la sensibilidad objetivo fijada en validacion
| Modelo | >= 90% | >= 95% | >= 98% | >= 99% |
|---|---|---|---|---|
| effb0 | 0.855 | 0.926 | 0.952 | 0.978 |
| effb0+TTA | 0.836 | 0.892 | 0.944 | 0.959 |
| effb0_strong | 0.851 | 0.881 | 0.963 | 0.967 |
| effb0_strong+TTA | 0.870 | 0.907 | 0.941 | 0.974 |
| effb0_focal | 0.881 | 0.941 | 0.978 | 0.978 |
| effb0_focal+TTA | 0.881 | 0.918 | 0.967 | 0.978 |
| effb0_meta | 0.862 | 0.892 | 0.929 | 0.952 |
| effb0_meta+TTA | 0.848 | 0.896 | 0.933 | 0.941 |
| baseline | 0.862 | 0.944 | 0.989 | 0.996 |
| baseline+TTA | 0.896 | 0.941 | 0.993 | 0.993 |
| ENSEMBLE+TTA | 0.855 | 0.907 | 0.952 | 0.981 |

Si la sensibilidad en test queda por debajo del objetivo, el umbral de validacion es optimista: usar un objetivo mas alto o un umbral mas bajo.

## 5. Modelo para la demo
Elegido en validacion: **effb0** (solo imagen, sin TTA). Archivos en `deploy/`: `skin_v2.keras` y `triage_threshold.json`. Usar `ATTENTION_THRESHOLD=0.039` en app_demo.py (sens. test 0.952, esp. 0.645, FN=13).