# Apoyo al triaje de lesiones de piel (HAM10000)

Aplicación web de **apoyo a la priorización** de lesiones cutáneas. Recibe una imagen dermatoscópica y entrega:

1. **Nivel de riesgo** (bajo, moderado o alto) según la probabilidad de lesión maligna o premaligna (melanoma, carcinoma basocelular y queratosis actínica/Bowen).
2. **Tipos más probables**: top-3 de las 7 categorías de HAM10000, con su probabilidad.
3. **Explicación visual**: mapa de calor Grad-CAM con las zonas que más influyeron en la predicción.

> **Aviso:** es una herramienta de investigación y apoyo. **No es un diagnóstico médico.** Toda lesión sospechosa debe ser evaluada por un dermatólogo. El modelo se entrenó con HAM10000 (predominio de piel clara) y su rendimiento puede caer en otras poblaciones o con otros equipos de imagen.

---

## Estructura de la carpeta

```
triaje-piel/
├── app_demo.py            # servidor Flask + interfaz web
├── requirements.txt
├── README.md
└── models/
    ├── skin_v2.keras      # modelo EfficientNet-B0 entrenado
    └── class_order.json   # orden de salida del modelo, nombre y grupo de riesgo
```

La app solo necesita estos dos archivos dentro de `models/`.

## Instalación y ejecución con entorno virtual

Requiere **Python 3.10 a 3.12** (compatible con TensorFlow). Desde la carpeta `triaje-piel/`:

**1. Crear el entorno**

```bash
python -m venv .venv
```

**2. Activarlo**

| Sistema | Comando |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (CMD) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

Verá `(.venv)` al inicio de la terminal. Si PowerShell bloquea el script, ejecute una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**3. Instalar dependencias**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**4. Verificar que existen los archivos del modelo** (`models/skin_v2.keras` y `models/class_order.json`).

**5. Ejecutar**

```bash
python app_demo.py
```

Abra **http://127.0.0.1:5000** en el navegador. Para detener el servidor, `Ctrl + C`; para salir del entorno, `deactivate`.

La primera carga tarda unos segundos porque TensorFlow carga el modelo. Para comprobar que todo está bien, abra http://127.0.0.1:5000/health: debe mostrar `"status": "ok"`.

## Cómo se usa

1. **Imagen:** seleccione o arrastre una imagen dermatoscópica (JPG o PNG, máximo 10 MB).
2. **Sensibilidad:** elija el nivel de triaje (ver tabla). Se puede cambiar después de analizar y el riesgo se actualiza al instante, sin volver a correr el modelo.
3. **Analizar imagen** y revise el resultado: riesgo, medidor de probabilidad con el umbral marcado, top-3 de tipos y alternador entre imagen original y mapa de calor.

### Niveles de sensibilidad

El umbral de cada nivel se fijó en el conjunto de **validación** según una sensibilidad objetivo; las métricas son las medidas en **test** (HAM10000, split por `lesion_id`). El umbral se aplica a la probabilidad de riesgo: `P(mel) + P(bcc) + P(akiec)`.

| Nivel | Objetivo (val.) | Umbral | Sensibilidad (test) | Especificidad (test) | Peligrosas no marcadas |
|---|---|---|---|---|---|
| Equilibrado | 90% | 0.142 | 85.5% | 80.6% | 39 |
| Sensible | 95% | 0.067 | 92.6% | 70.6% | 20 |
| **Seguro (recomendado)** | 98% | 0.039 | 95.2% | 64.5% | 13 |
| Máxima sensibilidad | 99% | 0.023 | 97.8% | 59.9% | 6 |
| Personalizado | — | 0.005 a 0.5 | sin validar | sin validar | — |

En test hay 269 lesiones peligrosas (146 melanomas, 75 carcinomas basocelulares y 48 queratosis actínicas). La sensibilidad en test queda por debajo del objetivo de validación, así que los umbrales son algo optimistas.

## Qué hace la app internamente

1. **Preprocesa** la imagen: la convierte a RGB y la redimensiona al tamaño de entrada del modelo (se lee del propio modelo). El modelo recibe valores 0–255 y normaliza por dentro.
2. **Predice** con EfficientNet-B0 (solo imagen, sin TTA) y obtiene las probabilidades de las 7 clases.
3. **Calcula el riesgo** sumando las probabilidades de las clases marcadas como `peligrosa` en `class_order.json`, y lo compara con el umbral elegido:
   - por debajo del umbral: **riesgo bajo**;
   - desde el umbral: **riesgo moderado**, valoración por especialista;
   - desde 0.5: **riesgo alto**, derivación prioritaria (corte visual no validado).
4. **Avisa de baja confianza** cuando la probabilidad de la clase top-1 es menor a 0.5.
5. **Genera el Grad-CAM** de la clase más probable y lo superpone a la imagen. Si no se puede construir, la app sigue funcionando sin el mapa.

Un riesgo bajo **no descarta** una lesión peligrosa.

## API

| Ruta | Método | Descripción |
|---|---|---|
| `/` | GET | Interfaz web |
| `/health` | GET | Estado, modelo cargado y tamaño de entrada |
| `/api/config` | GET | Niveles de sensibilidad y parámetros de la interfaz |
| `/api/predict` | POST | Campo `file` (imagen) y campo opcional `threshold` (0.005 a 0.5). Devuelve riesgo, top-3, probabilidades y mapa de calor en base64 |

Ejemplo:

```bash
curl -F "file=@lesion.jpg" -F "threshold=0.0388" http://127.0.0.1:5000/api/predict
```

## Configuración opcional (variables de entorno)

| Variable | Por defecto | Uso |
|---|---|---|
| `MODEL_PATH` | `models/skin_v2.keras` | Ruta alternativa del modelo |
| `CLASS_ORDER_PATH` | `models/class_order.json` | Ruta alternativa del orden de clases |
| `HIGH_RISK_THRESHOLD` | `0.5` | Corte del nivel visual "alto" |
| `LOW_CONFIDENCE` | `0.5` | Confianza mínima antes de avisar |

Ejemplo (Linux/macOS): `HIGH_RISK_THRESHOLD=0.6 python app_demo.py`. En PowerShell: `$env:HIGH_RISK_THRESHOLD="0.6"; python app_demo.py`.

## Solución de problemas

| Problema | Causa probable y solución |
|---|---|
| `No encuentro el modelo...` | Falta `models/skin_v2.keras`. |
| `No encuentro ...class_order.json` | Falta `models/class_order.json`. |
| Error al cargar el modelo | Versión de TensorFlow/Keras distinta a la del entrenamiento. Use la misma versión mayor con la que se guardó el modelo. |
| Probabilidades sin sentido (todo una sola clase) | El modelo puede esperar otra normalización. Revise con `model.summary()` que la normalización esté dentro del modelo. |
| `/health` muestra `"gradcam": false` | No se encontró una capa convolucional utilizable. La app funciona, pero sin mapa de calor. |
| Puerto 5000 ocupado | Cambie `port=5000` al final de `app_demo.py`. |

## Notas para quien reentrene el modelo

- **`class_order.json` es el contrato entre el entrenamiento y la app:** la posición de cada clase es el índice de salida del modelo. No la reordene sin reentrenar.
- `train_ham10000.py` guarda `class_order.json` como una lista simple (`["nv","mel",...]`). La app espera el formato con `classes`, `name` y `risk`, así que conserve el archivo de `models/` en lugar de sobrescribirlo con el del entrenamiento.
- Si cambia el modelo, recalcule los umbrales en validación y actualice `OPERATING_POINTS` en `app_demo.py`.

## Limitaciones

- Entrenado y evaluado solo con HAM10000 (dermatoscopía, predominio de piel clara). No se validó en datos externos.
- Los umbrales son optimistas respecto a lo medido en test.
- El mapa de calor es una ayuda visual, no una delimitación de la lesión.
- No sustituye la valoración clínica ni es un dispositivo médico regulado.
