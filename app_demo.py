"""Apoyo al triaje de lesiones cutaneas (HAM10000) - app final.

Modelo: EfficientNet-B0 (experimento 'effb0', solo imagen, sin TTA), elegido en validacion.
Los niveles de sensibilidad (umbrales) estan definidos mas abajo en OPERATING_POINTS: cada
umbral se fijo en VALIDACION y sus metricas (sens/esp/FN/FP) se midieron en TEST.

Estructura esperada:
    app_demo.py
    models/skin_v2.keras      (modelo entrenado)
    models/class_order.json   (orden de salida del modelo + nombre y grupo de riesgo)

Ejecucion:  python app_demo.py   ->  http://127.0.0.1:5000

Variables de entorno opcionales:
    MODEL_PATH, CLASS_ORDER_PATH
    HIGH_RISK_THRESHOLD   (por defecto 0.5; solo para el nivel visual "alto", NO validado)
    LOW_CONFIDENCE        (por defecto 0.5; confianza top-1 por debajo de la cual se avisa)
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR / "skin_v2.keras"))
CLASS_ORDER_PATH = Path(os.getenv("CLASS_ORDER_PATH", MODEL_DIR / "class_order.json"))

HIGH_RISK_THRESHOLD = float(os.getenv("HIGH_RISK_THRESHOLD", "0.5"))
LOW_CONFIDENCE = float(os.getenv("LOW_CONFIDENCE", "0.5"))

DISCLAIMER = (
    "Herramienta de investigación y apoyo al triaje, NO es un diagnóstico médico. "
    "Cualquier lesión sospechosa debe ser evaluada por un dermatólogo. "
    "El modelo fue entrenado con HAM10000 (predominio de piel clara) y su rendimiento "
    "puede caer en otras poblaciones o equipos de imagen."
)

# --------------------------------------------------------------------------- #
# Carga de configuracion y modelo
# --------------------------------------------------------------------------- #
if not MODEL_PATH.exists():
    raise SystemExit(f"No encuentro el modelo en {MODEL_PATH}. Copia skin_v2.keras a models/.")

if not CLASS_ORDER_PATH.exists():
    raise SystemExit(f"No encuentro {CLASS_ORDER_PATH}. Debe estar junto al modelo en models/.")

# class_order.json: lista ordenada tal como las emite el modelo (indice de salida = posicion).
_raw = json.loads(CLASS_ORDER_PATH.read_text(encoding="utf-8"))["classes"]
CLASSES: list[str] = [c["code"] for c in _raw]
LESION_NAMES: dict[str, str] = {c["code"]: c["name"] for c in _raw}
ATTENTION_CLASSES = tuple(c["code"] for c in _raw if c["risk"] == "peligrosa")
ATTENTION_IDX = [CLASSES.index(c) for c in ATTENTION_CLASSES]
if len(CLASSES) != 7 or not ATTENTION_IDX:
    raise SystemExit("class_order.json debe tener 7 clases y al menos una de riesgo 'peligrosa'.")

# Puntos de operacion del effb0 (puntos_operacion_triaje.csv): el umbral se fijo en
# VALIDACION segun la sensibilidad objetivo; sens/esp/FN/FP son los medidos en TEST.
OPERATING_POINTS = [
    {"id": "equilibrado", "label": "Equilibrado", "target": 0.90, "threshold": 0.142437,
     "sens_test": 0.855, "spec_test": 0.806, "fn_test": 39, "fp_test": 229},
    {"id": "sensible", "label": "Sensible", "target": 0.95, "threshold": 0.066507,
     "sens_test": 0.926, "spec_test": 0.706, "fn_test": 20, "fp_test": 347},
    {"id": "seguro", "label": "Seguro", "target": 0.98, "threshold": 0.038792,
     "sens_test": 0.952, "spec_test": 0.645, "fn_test": 13, "fp_test": 419},
    {"id": "maximo", "label": "Máxima sensibilidad", "target": 0.99, "threshold": 0.022862,
     "sens_test": 0.978, "spec_test": 0.599, "fn_test": 6, "fp_test": 473},
]
DEFAULT_POINT = "seguro"
DEFAULT_THRESHOLD = next(p["threshold"] for p in OPERATING_POINTS if p["id"] == DEFAULT_POINT)
N_DANGEROUS_TEST = 269  # mel 146 + bcc 75 + akiec 48 en el conjunto de test
CUSTOM_RANGE = (0.005, 0.5)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
CORS(app)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
# Tamano de entrada tomado del propio modelo (evita desajustes si no es 224).
IMG_H, IMG_W = int(model.input_shape[1]), int(model.input_shape[2])


# --------------------------------------------------------------------------- #
# Grad-CAM (generico: backbone anidado o modelo plano)
# --------------------------------------------------------------------------- #
def _last_conv_layer(layers):
    return next((l for l in reversed(layers) if len(l.output.shape) == 4), None)


def _build_gradcam():
    """Devuelve una funcion (x, class_idx) -> mapa 0-1, o None si no se puede construir."""
    try:
        backbone = next((l for l in model.layers if isinstance(l, tf.keras.Model)), None)
        if backbone is not None:
            idx = model.layers.index(backbone)
            pre = [l for l in model.layers[:idx] if not isinstance(l, tf.keras.layers.InputLayer)]
            post = model.layers[idx + 1:]
            conv = _last_conv_layer(backbone.layers)
            feat = tf.keras.Model(backbone.input, [conv.output, backbone.output])

            def run(x, k):
                with tf.GradientTape() as tape:
                    h = tf.convert_to_tensor(x)
                    for l in pre:
                        h = l(h, training=False)
                    conv_out, h = feat(h, training=False)
                    for l in post:
                        h = l(h, training=False)
                    score = h[:, k]
                return conv_out, tape.gradient(score, conv_out)
        else:
            conv = _last_conv_layer(model.layers)
            gm = tf.keras.Model(model.inputs, [conv.output, model.output])

            def run(x, k):
                with tf.GradientTape() as tape:
                    conv_out, preds = gm(tf.convert_to_tensor(x), training=False)
                    score = preds[:, k]
                return conv_out, tape.gradient(score, conv_out)

        def cam(x, k):
            conv_out, grads = run(x, k)
            w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
            m = tf.nn.relu(tf.reduce_sum(w * conv_out, axis=-1))[0].numpy()
            return m / m.max() if m.max() > 0 else m

        cam(np.zeros((1, IMG_H, IMG_W, 3), np.float32), 0)  # prueba de humo
        return cam
    except Exception as exc:  # la app sigue funcionando sin mapa de calor
        print(f"[aviso] Grad-CAM no disponible: {exc}")
        return None


GRADCAM = _build_gradcam()


def heatmap_overlay(img: Image.Image, cam: np.ndarray) -> str:
    """Superpone el mapa (colormap tipo jet) sobre la imagen; devuelve PNG en base64."""
    base = img.copy()
    base.thumbnail((512, 512))
    m = Image.fromarray((cam * 255).astype(np.uint8)).resize(base.size, Image.BICUBIC)
    v = np.asarray(m, dtype=np.float32) / 255.0
    rgb = np.stack(
        [np.clip(1.5 - np.abs(4 * v - 3), 0, 1),
         np.clip(1.5 - np.abs(4 * v - 2), 0, 1),
         np.clip(1.5 - np.abs(4 * v - 1), 0, 1)], axis=-1)
    alpha = (0.15 + 0.45 * v)[..., None]  # zonas poco relevantes casi no se tiñen
    out = (np.asarray(base, dtype=np.float32) * (1 - alpha) + rgb * 255 * alpha).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- #
# Inferencia
# --------------------------------------------------------------------------- #
def load_image(stream) -> Image.Image:
    return Image.open(stream).convert("RGB")


def to_tensor(img: Image.Image) -> np.ndarray:
    """RGB 0-255, tamano del modelo. Se asume que el modelo normaliza internamente."""
    return np.asarray(img.resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.float32)[None, ...]


def risk_level(p_attention: float, threshold: float) -> tuple[str, str]:
    if p_attention >= HIGH_RISK_THRESHOLD:
        return "alto", "Derivación prioritaria a dermatología."
    if p_attention >= threshold:
        return "moderado", "Se recomienda valoración por un especialista."
    return "bajo", "Baja probabilidad de lesión peligrosa. Ante cualquier cambio o duda, consulte."


def parse_threshold(raw: str | None) -> float:
    """Umbral elegido en la interfaz; si falta o es invalido, usa el validado por defecto."""
    try:
        t = float(raw) if raw not in (None, "") else DEFAULT_THRESHOLD
    except ValueError:
        t = DEFAULT_THRESHOLD
    return min(max(t, CUSTOM_RANGE[0]), CUSTOM_RANGE[1])


@app.get("/api/config")
def config():
    return jsonify(operating_points=OPERATING_POINTS, default=DEFAULT_POINT,
                   custom_range=CUSTOM_RANGE, high_risk=HIGH_RISK_THRESHOLD,
                   low_confidence=LOW_CONFIDENCE, n_dangerous_test=N_DANGEROUS_TEST)


@app.get("/health")
def health():
    return jsonify(status="ok", model=MODEL_PATH.name, input_size=[IMG_H, IMG_W],
                   attention_threshold=DEFAULT_THRESHOLD, gradcam=GRADCAM is not None)


@app.post("/api/predict")
def predict():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify(error="Envía una imagen en el campo 'file'."), 400
    try:
        img = load_image(file.stream)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="El archivo no es una imagen válida."), 400

    x = to_tensor(img)
    probs = model.predict(x, verbose=0)[0]
    probs = probs / probs.sum()

    order = np.argsort(probs)[::-1]
    top3 = [{"code": CLASSES[i], "label": LESION_NAMES[CLASSES[i]], "probability": float(probs[i])}
            for i in order[:3]]
    p_attention = float(probs[ATTENTION_IDX].sum())
    threshold = parse_threshold(request.form.get("threshold"))
    level, advice = risk_level(p_attention, threshold)
    confidence = float(probs[order[0]])

    heatmap = None
    if GRADCAM is not None:
        try:
            heatmap = heatmap_overlay(img, GRADCAM(x, int(order[0])))
        except Exception as exc:
            print(f"[aviso] fallo Grad-CAM en inferencia: {exc}")

    return jsonify(
        risk_level=level,
        needs_attention=p_attention >= threshold,
        attention_probability=p_attention,
        attention_threshold=threshold,
        high_risk_threshold=HIGH_RISK_THRESHOLD,
        recommendation=advice,
        top3=top3,
        probabilities={LESION_NAMES[c]: float(p) for c, p in zip(CLASSES, probs)},
        confidence=confidence,
        low_confidence=confidence < LOW_CONFIDENCE,
        heatmap_png_base64=heatmap,
        disclaimer=DISCLAIMER,
    )


# --------------------------------------------------------------------------- #
# Interfaz
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Triaje dermatoscópico · Apoyo a la priorización</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --primary: #0f5c6e; --primary-dark: #0a4352; --primary-soft: #e3f1f4;
    --bg: #f4f6f7; --surface: #ffffff; --text: #14262b; --muted: #4d6168; --border: #d5dfe2;
    --ok: #17703f; --ok-bg: #e4f4ea;
    --warn: #8a4f00; --warn-bg: #fff0d1;
    --danger: #a62019; --danger-bg: #fde4e2;
    --radius: 14px;
    --font-display: "Fraunces", Georgia, serif;
    --font-body: "Source Sans 3", "Segoe UI", Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--font-body); font-size: 1rem; line-height: 1.5; }
  h1, h2, h3 { font-family: var(--font-display); margin: 0; line-height: 1.2; }
  p { margin: 0; }
  .wrap { max-width: 1100px; margin: 0 auto; padding: 0 1rem; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  :focus-visible { outline: 3px solid var(--primary); outline-offset: 2px; }

  /* Encabezado */
  .top { background: var(--surface); border-bottom: 1px solid var(--border); }
  .top .wrap { display: flex; align-items: center; justify-content: space-between; gap: 1rem; padding-top: .9rem; padding-bottom: .9rem; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: .75rem; }
  .brand svg { flex: none; color: var(--primary); }
  .brand h1 { font-size: 1.25rem; }
  .brand p { font-size: .875rem; color: var(--muted); }
  .pill { font-size: .8rem; font-weight: 600; color: var(--primary-dark); background: var(--primary-soft); padding: .3rem .7rem; border-radius: 999px; }

  /* Layout */
  .grid { display: grid; gap: 1.25rem; padding-top: 1.25rem; padding-bottom: 1.25rem; grid-template-columns: 1fr; }
  @media (min-width: 900px) { .grid { grid-template-columns: 400px 1fr; align-items: start; } .controls { position: sticky; top: 1rem; } }
  .panel { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.25rem; }
  .step-title { display: flex; align-items: center; gap: .6rem; font-size: 1.05rem; margin-bottom: .75rem; }
  .step-title + .hint { margin-top: -.4rem; }
  .step { display: inline-grid; place-items: center; width: 1.7rem; height: 1.7rem; border-radius: 50%; background: var(--primary); color: #fff; font-family: var(--font-body); font-weight: 700; font-size: .9rem; }
  .section + .section { margin-top: 1.5rem; padding-top: 1.5rem; border-top: 1px solid var(--border); }
  .hint { font-size: .875rem; color: var(--muted); margin-bottom: .75rem; }

  /* Carga de imagen */
  .drop { display: flex; flex-direction: column; align-items: center; gap: .4rem; text-align: center; padding: 1.5rem 1rem; min-height: 140px; justify-content: center;
          border: 2px dashed var(--border); border-radius: var(--radius); cursor: pointer; color: var(--muted); transition: border-color 150ms ease, background 150ms ease; }
  .drop:hover, .drop.over, .sr:focus-visible + .drop { border-color: var(--primary); background: var(--primary-soft); }
  .drop strong { color: var(--text); }
  .drop svg { color: var(--primary); }
  .preview { margin-top: .75rem; display: flex; gap: .75rem; align-items: center; }
  .preview img { width: 84px; height: 84px; object-fit: cover; border-radius: 10px; border: 1px solid var(--border); }
  .preview .meta { flex: 1; min-width: 0; font-size: .875rem; color: var(--muted); overflow-wrap: anywhere; }

  /* Selector de umbral */
  .opts { display: grid; gap: .5rem; border: 0; padding: 0; margin: 0; }
  .opt { position: relative; display: flex; align-items: center; gap: .75rem; min-height: 52px; padding: .6rem .8rem; border: 2px solid var(--border); border-radius: 10px; cursor: pointer; transition: border-color 150ms ease, background 150ms ease; }
  .opt:hover { border-color: var(--primary); }
  .opt input { position: absolute; opacity: 0; }
  .opt .dot { flex: none; width: 18px; height: 18px; border-radius: 50%; border: 2px solid var(--muted); display: grid; place-items: center; }
  .opt input:checked ~ .dot { border-color: var(--primary); }
  .opt input:checked ~ .dot::after { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--primary); }
  .opt:has(input:checked) { border-color: var(--primary); background: var(--primary-soft); }
  .opt:has(input:focus-visible) { outline: 3px solid var(--primary); outline-offset: 2px; }
  .opt .t { flex: 1; font-weight: 600; }
  .opt .t small { display: block; font-weight: 400; color: var(--muted); font-size: .8rem; }
  .badge { font-size: .7rem; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: var(--primary-dark); background: #fff; border: 1px solid var(--primary); padding: .1rem .45rem; border-radius: 999px; }
  .custom { margin-top: .75rem; padding: .75rem; background: var(--bg); border-radius: 10px; }
  .custom label { display: flex; justify-content: space-between; font-size: .875rem; font-weight: 600; }
  .custom input[type=range] { width: 100%; margin-top: .5rem; accent-color: var(--primary); min-height: 32px; }
  .custom p { font-size: .8rem; color: var(--warn); margin-top: .35rem; }
  .tradeoff { margin-top: .9rem; padding: .85rem; border-radius: 10px; background: var(--bg); font-size: .9rem; }
  .stats { display: flex; gap: 1.25rem; margin-bottom: .4rem; }
  .stat b { display: block; font-family: var(--font-display); font-size: 1.4rem; line-height: 1.1; }
  .stat span { font-size: .78rem; color: var(--muted); }

  /* Botones */
  .btn { display: inline-flex; align-items: center; justify-content: center; gap: .5rem; width: 100%; min-height: 48px; margin-top: 1.25rem; padding: .7rem 1.25rem; border: 0; border-radius: 10px;
         background: var(--primary); color: #fff; font: 700 1rem var(--font-body); cursor: pointer; transition: background 150ms ease, transform 150ms ease; }
  .btn:hover:not(:disabled) { background: var(--primary-dark); transform: translateY(-1px); }
  .btn:disabled { background: #9db4ba; cursor: not-allowed; }
  .link { background: none; border: 0; color: var(--primary); font: 600 .875rem var(--font-body); cursor: pointer; padding: .5rem; min-height: 44px; }
  .link:hover { text-decoration: underline; }

  /* Resultados */
  .results h2 { font-size: 1.2rem; margin-bottom: 1rem; }
  .empty { text-align: center; padding: 3rem 1rem; color: var(--muted); }
  .empty svg { color: var(--border); margin-bottom: .75rem; }
  .risk { display: flex; gap: .9rem; align-items: flex-start; padding: 1rem; border-radius: 12px; }
  .risk svg { flex: none; }
  .risk h3 { font-size: 1.35rem; }
  .risk.bajo { background: var(--ok-bg); color: var(--ok); }
  .risk.moderado { background: var(--warn-bg); color: var(--warn); }
  .risk.alto { background: var(--danger-bg); color: var(--danger); }
  .risk p { color: var(--text); margin-top: .25rem; }
  .note { margin-top: .6rem; font-size: .875rem; color: var(--muted); }
  .block { margin-top: 1.5rem; }
  .block h3 { font-size: 1.05rem; margin-bottom: .6rem; }
  .meter-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
  .meter-head b { font-family: var(--font-display); font-size: 1.9rem; }
  .meter-head span { font-size: .875rem; color: var(--muted); }
  .track { position: relative; height: 14px; background: #e6ecee; border-radius: 999px; margin: .6rem 0 .4rem; }
  .fill { height: 100%; border-radius: 999px; background: var(--primary); }
  .mark { position: absolute; top: -5px; width: 3px; height: 24px; background: var(--text); border-radius: 2px; transform: translateX(-1px); }
  .mark.hi { background: var(--danger); }
  .legend { display: flex; gap: 1rem; flex-wrap: wrap; font-size: .8rem; color: var(--muted); }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: .3rem; background: var(--text); }
  .legend i.hi { background: var(--danger); }
  .row { display: grid; grid-template-columns: 1fr auto; gap: .1rem .75rem; margin-bottom: .6rem; font-size: .95rem; }
  .row .bar { grid-column: 1 / -1; height: 10px; background: #e6ecee; border-radius: 999px; overflow: hidden; }
  .row .bar div { height: 100%; background: var(--primary); }
  .row.first { font-weight: 700; }
  .seg { display: inline-flex; border: 2px solid var(--border); border-radius: 10px; overflow: hidden; margin-bottom: .6rem; }
  .seg button { min-height: 44px; padding: .4rem 1rem; border: 0; background: var(--surface); font: 600 .9rem var(--font-body); color: var(--muted); cursor: pointer; }
  .seg button[aria-pressed=true] { background: var(--primary); color: #fff; }
  .viewer img { display: block; width: 100%; max-height: 420px; object-fit: contain; background: #0e1a1d; border-radius: 12px; }
  .viewer .cap { font-size: .8rem; color: var(--muted); margin-top: .4rem; }
  .err { padding: 1rem; border-radius: 12px; background: var(--danger-bg); color: var(--danger); font-weight: 600; }

  .skeleton { border-radius: 10px; background: linear-gradient(90deg, #eef2f3 25%, #e1e8ea 50%, #eef2f3 75%); background-size: 200% 100%; }
  .skeleton.a { height: 90px; } .skeleton.b { height: 22px; margin-top: 1rem; } .skeleton.c { height: 220px; margin-top: 1rem; }
  @media (prefers-reduced-motion: no-preference) {
    .skeleton { animation: shimmer 1.4s infinite; }
    @keyframes shimmer { from { background-position: 200% 0; } to { background-position: -200% 0; } }
    .reveal { animation: up .35s ease both; }
    @keyframes up { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
    .fill, .row .bar div { transition: width .5s ease; }
  }

  .foot { padding: 0 1rem 2rem; }
  .disclaimer { display: flex; gap: .75rem; padding: 1rem; background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--warn); border-radius: 10px; font-size: .875rem; color: var(--muted); }
  .disclaimer svg { flex: none; color: var(--warn); }
</style>
</head>
<body>
<header class="top">
  <div class="wrap">
    <div class="brand">
      <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6M8 11h6"/></svg>
      <div>
        <h1>Triaje dermatoscópico</h1>
        <p>Apoyo a la priorización de lesiones de piel</p>
      </div>
    </div>
    <span class="pill">Herramienta de investigación</span>
  </div>
</header>

<main class="wrap grid">
  <section class="panel controls" aria-label="Configuración del análisis">
    <div class="section">
      <h2 class="step-title"><span class="step" aria-hidden="true">1</span>Imagen de la lesión</h2>
      <input class="sr" type="file" id="file" accept="image/*">
      <label class="drop" id="drop" for="file">
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/><path d="M12 3v12"/></svg>
        <span><strong>Seleccione</strong> o arrastre una imagen</span>
        <span style="font-size:.8rem">Dermatoscópica · JPG o PNG · máx. 10 MB</span>
      </label>
      <div class="preview" id="preview" hidden>
        <img id="pvimg" alt="Vista previa de la imagen cargada">
        <div class="meta"><div id="pvname"></div><button type="button" class="link" id="clear">Quitar imagen</button></div>
      </div>
    </div>

    <div class="section">
      <h2 class="step-title"><span class="step" aria-hidden="true">2</span>Sensibilidad del triaje</h2>
      <p class="hint">Más sensibilidad detecta más lesiones peligrosas, pero marca más lesiones benignas para revisión.</p>
      <fieldset class="opts" id="presets"><legend class="sr">Nivel de sensibilidad</legend></fieldset>
      <div class="custom" id="custom" hidden>
        <label for="slider"><span>Umbral</span><span id="slval"></span></label>
        <input type="range" id="slider" min="0" max="100" step="1">
        <p>Umbral personalizado: no está validado, no hay métricas medidas para este valor.</p>
      </div>
      <div class="tradeoff" id="tradeoff" aria-live="polite"></div>
      <button class="btn" id="go" type="button" disabled>
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 12 5 5L20 7"/></svg>
        <span id="gotxt">Analizar imagen</span>
      </button>
    </div>
  </section>

  <section class="panel results" id="results" aria-live="polite" aria-busy="false">
    <div class="empty">
      <svg width="56" height="56" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="9" cy="9" r="1.6"/><path d="m21 15-5-5L5 21"/></svg>
      <p><strong>Sin resultados todavía</strong></p>
      <p>Cargue una imagen y elija la sensibilidad para ver el nivel de riesgo, los tipos más probables y las zonas que influyeron.</p>
    </div>
  </section>
</main>

<div class="wrap foot">
  <div class="disclaimer" role="note">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg>
    <p>__DISCLAIMER__</p>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v; else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) e.append(c);
  return e;
}
const ICON = {
  bajo: '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/></svg>',
  moderado: '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg>',
  alto: '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M12 7v6M12 16.5h.01"/></svg>'
};
const LEVEL = {
  bajo: ['Riesgo bajo', 'Baja probabilidad de lesión peligrosa.'],
  moderado: ['Riesgo moderado', 'Se recomienda valoración por un especialista.'],
  alto: ['Riesgo alto', 'Derivación prioritaria a dermatología.']
};

let cfg = null, file = null, previewUrl = null, last = null, sel = null, customT = 0.04, view = 'orig';

const point = () => cfg.operating_points.find(p => p.id === sel);
const threshold = () => sel === 'custom' ? customT : point().threshold;
const sliderToT = v => { const [a, b] = cfg.custom_range; return a * Math.pow(b / a, v / 100); };
const tToSlider = t => { const [a, b] = cfg.custom_range; return Math.round(100 * Math.log(t / a) / Math.log(b / a)); };

function buildPresets() {
  const box = $('presets');
  const items = cfg.operating_points.map(p => ({ id: p.id, name: p.label, sub: 'Objetivo de sensibilidad ' + Math.round(p.target * 100) + '%', rec: p.id === cfg.default }));
  items.push({ id: 'custom', name: 'Personalizado', sub: 'Elegir el umbral manualmente', rec: false });
  for (const it of items) {
    const input = h('input', { type: 'radio', name: 'op', value: it.id });
    if (it.id === sel) input.checked = true;
    input.addEventListener('change', () => {
      sel = it.id;
      $('custom').hidden = sel !== 'custom';
      refreshThreshold();
    });
    box.append(h('label', { class: 'opt' }, input, h('span', { class: 'dot' }),
      h('span', { class: 't' }, it.name, h('small', { text: it.sub })),
      it.rec ? h('span', { class: 'badge', text: 'Recomendado' }) : null));
  }
}

function refreshThreshold() {
  const t = $('tradeoff'); t.replaceChildren();
  if (sel === 'custom') {
    $('slval').textContent = pct(customT);
    t.append(h('p', { text: 'Sin métricas validadas para este umbral. Úselo solo para exploración.' }));
  } else {
    const p = point();
    t.append(
      h('div', { class: 'stats' },
        h('div', { class: 'stat' }, h('b', { text: pct(p.sens_test) }), h('span', { text: 'Sensibilidad (test)' })),
        h('div', { class: 'stat' }, h('b', { text: pct(p.spec_test) }), h('span', { text: 'Especificidad (test)' }))),
      h('p', { text: 'En ' + cfg.n_dangerous_test + ' lesiones peligrosas de prueba, no marcó ' + p.fn_test + '; marcó ' + p.fp_test + ' benignas por precaución. Umbral: ' + pct(p.threshold) + '.' }));
  }
  if (last) renderResult();
}

// --- Carga de imagen ---
function setFile(f) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  file = f && f.type.startsWith('image/') ? f : null;
  previewUrl = file ? URL.createObjectURL(file) : null;
  $('preview').hidden = !file;
  if (file) { $('pvimg').src = previewUrl; $('pvname').textContent = file.name; }
  $('go').disabled = !file || !cfg;
}
$('file').addEventListener('change', e => setFile(e.target.files[0]));
$('clear').addEventListener('click', () => { $('file').value = ''; setFile(null); });
const drop = $('drop');
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => { if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });
$('slider').addEventListener('input', e => { customT = sliderToT(+e.target.value); refreshThreshold(); });

// --- Analisis ---
function showLoading() {
  const r = $('results'); r.setAttribute('aria-busy', 'true');
  r.replaceChildren(h('div', { class: 'skeleton a' }), h('div', { class: 'skeleton b' }), h('div', { class: 'skeleton c' }));
}
$('go').addEventListener('click', async () => {
  const fd = new FormData(); fd.append('file', file); fd.append('threshold', threshold());
  $('go').disabled = true; $('gotxt').textContent = 'Analizando…';
  showLoading();
  try {
    const r = await fetch('/api/predict', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Error del servidor');
    last = d; view = 'orig'; renderResult(true);
  } catch (e) {
    last = null;
    $('results').replaceChildren(h('div', { class: 'err', role: 'alert', text: 'No se pudo analizar la imagen: ' + e.message }));
  } finally {
    $('results').setAttribute('aria-busy', 'false');
    $('go').disabled = !file; $('gotxt').textContent = 'Analizar imagen';
  }
});

function renderResult(focus) {
  const d = last, t = threshold(), p = d.attention_probability;
  const level = p >= cfg.high_risk ? 'alto' : p >= t ? 'moderado' : 'bajo';
  const [title, advice] = LEVEL[level];

  const riskBox = h('div', { class: 'risk ' + level });
  riskBox.innerHTML = ICON[level];
  riskBox.append(h('div', {}, h('h3', { text: title }), h('p', { text: advice })));

  const heading = h('h2', { text: 'Resultado del análisis', tabindex: '-1' });
  const out = [heading, riskBox];
  if (level === 'bajo') out.push(h('p', { class: 'note', text: 'Un resultado de riesgo bajo no descarta una lesión peligrosa. Ante cualquier cambio o duda, consulte.' }));
  if (d.low_confidence) out.push(h('p', { class: 'note', text: 'Confianza baja en el tipo de lesión (' + pct(d.confidence) + '): el modelo no distingue con claridad entre varias categorías. Priorice la valoración humana.' }));

  // Medidor con umbral
  const track = h('div', { class: 'track', role: 'img', 'aria-label': 'Probabilidad ' + pct(p) + ', umbral ' + pct(t) },
    h('div', { class: 'fill', style: 'width:' + Math.min(p * 100, 100).toFixed(1) + '%' }),
    h('div', { class: 'mark', style: 'left:' + (t * 100).toFixed(1) + '%' }),
    h('div', { class: 'mark hi', style: 'left:' + (cfg.high_risk * 100).toFixed(1) + '%' }));
  const leg = h('div', { class: 'legend' }, h('span', {}, h('i'), 'Umbral de triaje ' + pct(t)), h('span', {}, h('i', { class: 'hi' }), 'Riesgo alto desde ' + pct(cfg.high_risk, 0)));
  out.push(h('div', { class: 'block' },
    h('div', { class: 'meter-head' }, h('b', { text: pct(p) }), h('span', { text: 'Probabilidad de lesión maligna o premaligna' })), track, leg));

  // Top 3
  const rows = d.top3.map((x, i) => h('div', { class: 'row' + (i === 0 ? ' first' : '') },
    h('span', { text: x.label }), h('span', { text: pct(x.probability) }),
    h('div', { class: 'bar' }, h('div', { style: 'width:' + (x.probability * 100).toFixed(1) + '%' }))));
  out.push(h('div', { class: 'block' }, h('h3', { text: 'Tipos más probables' }), rows));

  // Imagen / mapa de calor
  if (previewUrl) {
    const img = h('img', { alt: view === 'heat' ? 'Mapa de calor sobre la lesión' : 'Imagen original de la lesión' });
    img.src = view === 'heat' && d.heatmap_png_base64 ? 'data:image/png;base64,' + d.heatmap_png_base64 : previewUrl;
    const blk = h('div', { class: 'block viewer' }, h('h3', { text: 'Zonas que influyeron en la predicción' }));
    if (d.heatmap_png_base64) {
      const mk = (k, txt) => { const b = h('button', { type: 'button', 'aria-pressed': String(view === k), text: txt }); b.addEventListener('click', () => { view = k; renderResult(); }); return b; };
      blk.append(h('div', { class: 'seg' }, mk('orig', 'Original'), mk('heat', 'Mapa de calor')));
    }
    blk.append(img, h('p', { class: 'cap', text: d.heatmap_png_base64 ? 'Grad-CAM para la clase más probable. Las zonas cálidas pesaron más en la predicción; es una ayuda visual, no una delimitación de la lesión.' : 'El mapa de calor no está disponible para este modelo.' }));
    out.push(blk);
  }

  const r = $('results'); r.replaceChildren(...out); r.classList.add('reveal');
  if (focus) {
    heading.focus({ preventScroll: true });
    if (window.matchMedia('(max-width: 899px)').matches) r.scrollIntoView({ block: 'start', behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }
}

// --- Inicio ---
fetch('/api/config').then(r => r.json()).then(c => {
  cfg = c; sel = c.default; customT = point().threshold;
  $('slider').value = tToSlider(customT);
  buildPresets(); refreshThreshold(); $('go').disabled = !file;
}).catch(() => { $('tradeoff').textContent = 'No se pudo cargar la configuración del servidor.'; });
</script>
</body>
</html>"""


@app.get("/")
def index():
    return Response(INDEX_HTML.replace("__DISCLAIMER__", html.escape(DISCLAIMER)), mimetype="text/html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
