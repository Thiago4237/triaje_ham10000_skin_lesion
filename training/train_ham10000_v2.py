#!/usr/bin/env python
"""Entrenamiento COMPARATIVO sobre HAM10000 orientado a triaje (minimizar falsos negativos).

Parte de `train_ham10000.py` (mismo split por lesion_id, mismo orden de clases,
misma entrada RGB 0-255, mismo nombre de salida `lesion_probs`) y agrega:

  * Varios experimentos (baseline DenseNet, EfficientNet-B0, aumento fuerte,
    Focal Loss, fusion de metadatos) entrenados con EXACTAMENTE el mismo split.
  * TTA (flips) y ensamble por promedio de probabilidades (idea de Kabir et al.).
  * Umbral de triaje elegido en VALIDACION para alcanzar una sensibilidad objetivo
    (90/95/98/99 %) y aplicado UNA vez a test. Reporta FN absolutos y por clase.
  * Metricas tipo papers (accuracy, F1, precision, recall, AUC) + las de seguridad
    clinica (sensibilidad/especificidad/VPN, AUPRC, calibracion ECE/Brier).
  * Intervalos de confianza por bootstrap agrupado por lesion_id.
  * Graficas comparativas y tablas (CSV, Markdown, PNG).
  * Reanudable: si Colab se desconecta, vuelve a ejecutar el mismo comando y se
    saltan los experimentos ya terminados.

Uso en Colab (datos en Drive):
    !python train_ham10000_v2.py \
        --data-dir /content/drive/MyDrive/HAM10000 \
        --out-dir  /content/drive/MyDrive/ham_resultados \
        --copy-local

Solo regenerar tablas y graficas con lo ya entrenado:
    !python train_ham10000_v2.py --data-dir ... --out-dir ... --report-only
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

SEED = 42
IMG_SIZE = 224
CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]  # mismo orden que app_demo.py
N_CLASSES = len(CLASSES)
ATTENTION_CLASSES = ["mel", "bcc", "akiec"]  # malignas / premalignas = "peligrosa"
ATTN_IDX = [CLASSES.index(c) for c in ATTENTION_CLASSES]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

layers = tf.keras.layers
AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------- #
# Configuracion de experimentos
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExpConfig:
    backbone: str
    loss: str = "ce"  # ce | focal
    aug: str = "basic"  # basic (script original) | strong (papers: rotacion +-180, color)
    meta: bool = False  # fusion de edad/sexo/localizacion (H2, Adebiyi et al.)
    cw_power: float = 0.5
    focal_gamma: float = 2.0
    description: str = ""


# backbone -> (nombre en tf.keras.applications, incluye preprocesamiento interno)
BACKBONES = {
    "densenet201": ("DenseNet201", False),
    "densenet121": ("DenseNet121", False),
    "efficientnetb0": ("EfficientNetB0", True),  # espera RGB 0-255, normaliza por dentro
    "convnext_tiny": ("ConvNeXtTiny", True),
}

EXPERIMENTS: dict[str, ExpConfig] = {
    "baseline": ExpConfig("densenet201", description="Script original (DenseNet201, CE, aumento basico)"),
    "effb0": ExpConfig("efficientnetb0", description="EfficientNet-B0, CE, aumento basico"),
    "effb0_strong": ExpConfig("efficientnetb0", aug="strong", description="EfficientNet-B0 + aumento fuerte"),
    "effb0_focal": ExpConfig(
        "efficientnetb0", loss="focal", aug="strong", description="EfficientNet-B0 + aumento fuerte + Focal Loss"
    ),
    "effb0_meta": ExpConfig(
        "efficientnetb0", aug="strong", meta=True, description="effb0_strong + metadatos (edad, sexo, localizacion)"
    ),
    # Opcionales (no se ejecutan por defecto):
    "dense_focal": ExpConfig("densenet201", loss="focal", aug="strong", description="DenseNet201 + Focal + aumento fuerte"),
    "convnext_strong": ExpConfig("convnext_tiny", aug="strong", description="ConvNeXt-Tiny + aumento fuerte"),
}
DEFAULT_EXPERIMENTS = ["baseline", "effb0", "effb0_strong", "effb0_focal", "effb0_meta"]


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
def maybe_copy_local(data_dir: Path, enabled: bool) -> Path:
    """Copia el dataset del Drive al disco local de Colab (leer de Drive en cada epoca es lento)."""
    if not enabled:
        return data_dir
    base = Path("/content") if Path("/content").exists() else Path("/tmp")
    dest = base / "ham10000_local"
    if not dest.exists():
        print(f"Copiando {data_dir} -> {dest} (una sola vez)...")
        shutil.copytree(data_dir, dest)
    return dest


def load_metadata(data_dir: Path) -> pd.DataFrame:
    meta_path = next(data_dir.rglob("HAM10000_metadata*.csv"), None)
    if meta_path is None:
        raise FileNotFoundError(f"No encontre HAM10000_metadata.csv dentro de {data_dir}")
    df = pd.read_csv(meta_path)
    required = {"image_id", "lesion_id", "dx"}
    if not required.issubset(df.columns):
        raise ValueError(f"Al CSV le faltan columnas: {required - set(df.columns)}")

    paths = {p.stem: str(p) for p in data_dir.rglob("*.jpg")}
    df["path"] = df["image_id"].map(paths)
    if df["path"].isna().any():
        raise FileNotFoundError(f"{int(df['path'].isna().sum())} imagenes del CSV no estan en {data_dir}")

    df["label"] = df["dx"].map({c: i for i, c in enumerate(CLASSES)})
    if df["label"].isna().any():
        raise ValueError(f"Clases desconocidas en 'dx': {sorted(df.loc[df['label'].isna(), 'dx'].unique())}")
    df["label"] = df["label"].astype("int32")
    return df


def validate_metadata(df: pd.DataFrame, out_dir: Path) -> dict:
    """Validacion de datos antes de entrenar: aborta si hay problemas graves."""
    if df["image_id"].duplicated().any():
        raise ValueError("image_id duplicados en el CSV de metadatos")
    report: dict = {
        "n_images": int(len(df)),
        "n_lesions": int(df["lesion_id"].nunique()),
        "class_counts": df["dx"].value_counts().to_dict(),
        "images_per_lesion_max": int(df.groupby("lesion_id").size().max()),
    }
    if "age" in df:
        age = pd.to_numeric(df["age"], errors="coerce")
        report["age_nulls"] = int(age.isna().sum())
        report["age_out_of_range"] = int(((age < 0) | (age > 110)).sum())
    for col in ("sex", "localization", "dx_type"):
        if col in df:
            report[f"{col}_counts"] = df[col].fillna("NaN").value_counts().to_dict()
    (out_dir / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Datos validados: {report['n_images']} imagenes, {report['n_lesions']} lesiones, "
          f"edad nula={report.get('age_nulls', 'n/d')}")
    return report


def split_by_lesion(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ~72/14/14 estratificado por clase y agrupado por lesion_id (igual que el script original)."""
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [idx for _, idx in sgkf.split(df, df["label"], groups=df["lesion_id"])]
    test_df = df.iloc[folds[0]]
    val_df = df.iloc[folds[1]]
    train_df = df.iloc[np.concatenate(folds[2:])]
    sets = {"train": set(train_df["lesion_id"]), "val": set(val_df["lesion_id"]), "test": set(test_df["lesion_id"])}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise RuntimeError(f"Fuga de datos: {len(overlap)} lesiones compartidas entre {a} y {b}")
    return train_df, val_df, test_df


class MetaEncoder:
    """Codifica edad/sexo/localizacion. Se ajusta SOLO con train (sin fuga de datos)."""

    def fit(self, df: pd.DataFrame) -> MetaEncoder:
        age = pd.to_numeric(df["age"], errors="coerce")
        self.age_median = float(age.median())
        filled = age.fillna(self.age_median)
        self.age_mean = float(filled.mean())
        self.age_std = float(filled.std()) or 1.0
        self.sex_cats = sorted(set(self._clean(df["sex"])) | {"unknown"})
        self.loc_cats = sorted(set(self._clean(df["localization"])) | {"unknown"})
        return self

    @staticmethod
    def _clean(s: pd.Series) -> pd.Series:
        return s.fillna("unknown").astype(str).str.lower()

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        age = pd.to_numeric(df["age"], errors="coerce")
        missing = age.isna().astype(float)
        age = age.fillna(self.age_median)
        cols = [(age - self.age_mean) / self.age_std, missing]
        sex, loc = self._clean(df["sex"]), self._clean(df["localization"])
        cols += [(sex == c).astype(float) for c in self.sex_cats]
        cols += [(loc == c).astype(float) for c in self.loc_cats]
        return np.stack([np.asarray(c, dtype=np.float32) for c in cols], axis=1)

    @property
    def dim(self) -> int:
        return 2 + len(self.sex_cats) + len(self.loc_cats)

    def to_dict(self) -> dict:
        return {k: v for k, v in vars(self).items()}


def _load_uint8(path: tf.Tensor) -> tf.Tensor:
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), antialias=True)
    return tf.cast(tf.round(tf.clip_by_value(img, 0.0, 255.0)), tf.uint8)


def _color_jitter(img_u8: tf.Tensor) -> tf.Tensor:
    x = tf.cast(img_u8, tf.float32) / 255.0
    x = tf.image.random_brightness(x, 0.1)
    x = tf.image.random_saturation(x, 0.8, 1.2)
    x = tf.image.random_hue(x, 0.03)
    return tf.clip_by_value(x, 0.0, 1.0) * 255.0


def make_dataset(
    df: pd.DataFrame,
    batch_size: int,
    shuffle: bool,
    *,
    meta: np.ndarray | None = None,
    color_aug: bool = False,
    cache: bool = True,
) -> tf.data.Dataset:
    paths, labels = df["path"].to_numpy(), df["label"].to_numpy()
    if meta is None:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        ds = ds.map(lambda p, y: (_load_uint8(p), y), num_parallel_calls=AUTOTUNE)
    else:
        ds = tf.data.Dataset.from_tensor_slices((paths, meta, labels))
        ds = ds.map(lambda p, m, y: ({"image": _load_uint8(p), "meta": m}, y), num_parallel_calls=AUTOTUNE)
    if cache:  # uint8 224x224: ~1.5 GB para todo HAM10000
        ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)

    def _finalize(x, y):
        img = x["image"] if isinstance(x, dict) else x
        img = _color_jitter(img) if color_aug else tf.cast(img, tf.float32)
        return ({**x, "image": img} if isinstance(x, dict) else img), y

    return ds.map(_finalize, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def build_augmentation(kind: str) -> tf.keras.Sequential:
    if kind == "basic":  # igual que el script original
        stack = [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.25),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
        ]
    else:  # rotacion completa +-180 (Kabir), zoom/traslacion; el color va en tf.data
        stack = [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.5, fill_mode="reflect"),
            layers.RandomZoom(0.2, fill_mode="reflect"),
            layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
            layers.RandomContrast(0.2),
        ]
    return tf.keras.Sequential(stack, name="augmentation")  # solo activa en entrenamiento


def build_model(cfg: ExpConfig, weights: str | None, meta_dim: int = 0) -> tuple[tf.keras.Model, tf.keras.Model]:
    app_name, internal_norm = BACKBONES[cfg.backbone]
    base = getattr(tf.keras.applications, app_name)(
        include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base.trainable = False

    img_in = layers.Input((IMG_SIZE, IMG_SIZE, 3), name="image" if cfg.meta else "rgb_0_255")
    x = build_augmentation(cfg.aug)(img_in)
    if not internal_norm:  # EfficientNet/ConvNeXt ya normalizan: no duplicar
        x = layers.Rescaling(1.0 / 255.0)(x)
        x = layers.Normalization(mean=IMAGENET_MEAN, variance=[s**2 for s in IMAGENET_STD])(x)
    x = base(x, training=False)  # BatchNorm en inferencia tambien durante el fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    if cfg.meta:
        meta_in = layers.Input((meta_dim,), name="meta")
        m = layers.Dense(32, activation="relu")(meta_in)
        m = layers.Dropout(0.2)(m)
        m = layers.Dense(16, activation="relu")(m)
        x = layers.Concatenate()([x, m])
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        inputs: object = {"image": img_in, "meta": meta_in}
    else:
        inputs = img_in
    outputs = layers.Dense(N_CLASSES, activation="softmax", name="lesion_probs")(x)
    return tf.keras.Model(inputs, outputs, name=f"ham10000_{cfg.backbone}"), base


def focal_loss(gamma: float):
    """Focal Loss (Lin et al., 2017) para etiquetas enteras. Los pesos de clase se aplican en fit()."""

    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        p_t = tf.gather(y_pred, y_true, batch_dims=1)
        return -tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t)

    return loss


def compile_model(model: tf.keras.Model, lr: float, loss: str = "ce", gamma: float = 2.0) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=focal_loss(gamma) if loss == "focal" else "sparse_categorical_crossentropy",
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


# --------------------------------------------------------------------------- #
# Prediccion (con TTA)
# --------------------------------------------------------------------------- #
def _on_image(x, fn):
    return {**x, "image": fn(x["image"])} if isinstance(x, dict) else fn(x)


def predict_probs(model: tf.keras.Model, ds: tf.data.Dataset, tta: bool) -> np.ndarray:
    """TTA = promedio de 4 vistas (original, flip H, flip V, ambos): las lesiones no tienen orientacion."""
    fns = [lambda i: i]
    if tta:
        fns += [
            lambda i: tf.image.flip_left_right(i),
            lambda i: tf.image.flip_up_down(i),
            lambda i: tf.image.flip_up_down(tf.image.flip_left_right(i)),
        ]
    chunks = []
    for x, _ in ds:
        chunks.append(np.mean([model(_on_image(x, f), training=False).numpy() for f in fns], axis=0))
    p = np.concatenate(chunks).astype("float64")
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# Entrenamiento de un experimento
# --------------------------------------------------------------------------- #
def train_experiment(
    name: str,
    cfg: ExpConfig,
    args: argparse.Namespace,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta_enc: MetaEncoder | None,
    exp_dir: Path,
) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    t0 = time.time()
    weights = None if args.weights.lower() == "none" else args.weights
    print(f"\n{'=' * 70}\nEXPERIMENTO {name}: {cfg.description}\n{'=' * 70}")

    def meta_of(df: pd.DataFrame) -> np.ndarray | None:
        return meta_enc.transform(df) if cfg.meta and meta_enc is not None else None

    color = cfg.aug == "strong"
    train_ds = make_dataset(train_df, args.batch_size, True, meta=meta_of(train_df), color_aug=color, cache=not args.no_cache)
    val_ds = make_dataset(val_df, args.batch_size, False, meta=meta_of(val_df), cache=not args.no_cache)
    test_ds = make_dataset(test_df, args.batch_size, False, meta=meta_of(test_df), cache=not args.no_cache)

    balanced = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=train_df["label"].to_numpy())
    class_weight = {i: float(w**cfg.cw_power) for i, w in enumerate(balanced)}

    model, base = build_model(cfg, weights, meta_dim=meta_enc.dim if meta_enc else 0)

    compile_model(model, 1e-3, cfg.loss, cfg.focal_gamma)  # Fase 1: solo la cabeza
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, class_weight=class_weight)

    base.trainable = True  # Fase 2: fine-tuning completo con LR bajo
    compile_model(model, 1e-4, cfg.loss, cfg.focal_gamma)
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.finetune_epochs,
        class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ],
    )
    history = {k: [float(v) for v in h1.history[k] + h2.history.get(k, [])] for k in h1.history}
    history["phase1_epochs"] = len(h1.history["loss"])

    # Probabilidades de validacion y test (sin y con TTA). Test se toca una sola vez, aqui.
    np.save(exp_dir / "val_probs.npy", predict_probs(model, val_ds, tta=False))
    np.save(exp_dir / "test_probs.npy", predict_probs(model, test_ds, tta=False))
    np.save(exp_dir / "val_probs_tta.npy", predict_probs(model, val_ds, tta=True))
    np.save(exp_dir / "test_probs_tta.npy", predict_probs(model, test_ds, tta=True))

    # Se guarda recompilado con CE estandar para que cargue en app_demo sin objetos personalizados.
    compile_model(model, 1e-4, "ce")
    model.save(exp_dir / "model.keras")
    (exp_dir / "history.json").write_text(json.dumps(history, indent=2))
    (exp_dir / "config.json").write_text(
        json.dumps({**asdict(cfg), "class_weight": class_weight, "seed": SEED, "tensorflow": tf.__version__,
                    "args": vars(args), "minutes": round((time.time() - t0) / 60, 1)}, indent=2, default=str)
    )
    if cfg.meta and meta_enc is not None:
        (exp_dir / "meta_encoder.json").write_text(json.dumps(meta_enc.to_dict(), indent=2))
    tf.keras.backend.clear_session()
    print(f"[{name}] listo en {(time.time() - t0) / 60:.1f} min")


# --------------------------------------------------------------------------- #
# Metricas
# --------------------------------------------------------------------------- #
def _div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def op_point(truth: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = score >= thr
    tp, fn = int((pred & truth).sum()), int((~pred & truth).sum())
    tn, fp = int((~pred & ~truth).sum()), int((pred & ~truth).sum())
    return {"thr": float(thr), "sens": _div(tp, tp + fn), "spec": _div(tn, tn + fp),
            "ppv": _div(tp, tp + fp), "npv": _div(tn, tn + fn), "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def pick_threshold(truth: np.ndarray, score: np.ndarray, target_sens: float) -> float:
    """Mayor umbral (menos falsas alarmas) cuya sensibilidad en VALIDACION >= objetivo."""
    _, tpr, thr = roc_curve(truth, score)
    i = int(np.where(tpr >= target_sens)[0][0])
    return float(min(thr[i], 1.0))


def ece_score(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return float(ece)


def _fast_cm_stats(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    cm = np.bincount(y * N_CLASSES + pred, minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
    tp, row, col = np.diag(cm).astype(float), cm.sum(1).astype(float), cm.sum(0).astype(float)
    rec = np.divide(tp, row, out=np.zeros(N_CLASSES), where=row > 0)
    prec = np.divide(tp, col, out=np.zeros(N_CLASSES), where=col > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(N_CLASSES), where=(prec + rec) > 0)
    present = (row > 0) | (col > 0)
    return float(rec[row > 0].mean()), float(f1[present].mean())


def cluster_bootstrap_ci(y: np.ndarray, probs: np.ndarray, thr: float, groups: np.ndarray,
                         n_boot: int, seed: int = SEED) -> dict[str, tuple[float, float]]:
    """IC 95% remuestreando LESIONES (no imagenes), para respetar la correlacion entre fotos de una lesion."""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(groups, return_inverse=True)
    order, counts = np.argsort(inv, kind="stable"), np.bincount(inv)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    idx_by = [order[s:s + c] for s, c in zip(starts, counts)]
    keys = ["accuracy", "balanced_accuracy", "f1_macro", "auc_triaje", "sens", "spec"]
    acc: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[i] for i in rng.integers(0, len(idx_by), len(idx_by))])
        yt, pr = y[idx], probs[idx]
        pred = pr.argmax(1)
        truth, score = np.isin(yt, ATTN_IDX), pr[:, ATTN_IDX].sum(1)
        bal, f1 = _fast_cm_stats(yt, pred)
        op = op_point(truth, score, thr)
        acc["accuracy"].append(float((pred == yt).mean()))
        acc["balanced_accuracy"].append(bal)
        acc["f1_macro"].append(f1)
        acc["auc_triaje"].append(float(roc_auc_score(truth, score)) if truth.any() and not truth.all() else np.nan)
        acc["sens"].append(op["sens"])
        acc["spec"].append(op["spec"])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in acc.items()}


def evaluate_variant(label: str, y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray, p_test: np.ndarray,
                     test_df: pd.DataFrame, args: argparse.Namespace) -> tuple[dict, dict]:
    """Devuelve (fila para la tabla, detalles para graficas). Umbrales fijados en VAL, aplicados a TEST."""
    s_val, s_test = p_val[:, ATTN_IDX].sum(1), p_test[:, ATTN_IDX].sum(1)
    t_val, t_test = np.isin(y_val, ATTN_IDX), np.isin(y_test, ATTN_IDX)
    pred = p_test.argmax(1)
    labels = list(range(N_CLASSES))

    row: dict = {"modelo": label}
    row["accuracy"] = float((pred == y_test).mean())
    row["balanced_accuracy"] = float(balanced_accuracy_score(y_test, pred))
    row["f1_macro"] = float(f1_score(y_test, pred, average="macro", zero_division=0))
    row["f1_weighted"] = float(f1_score(y_test, pred, average="weighted", zero_division=0))
    row["precision_macro"] = float(precision_score(y_test, pred, average="macro", zero_division=0))
    row["recall_macro"] = float(recall_score(y_test, pred, average="macro", zero_division=0))
    try:
        row["auc_macro_ovr"] = float(roc_auc_score(y_test, p_test, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        row["auc_macro_ovr"] = float("nan")
    row["auc_triaje"] = float(roc_auc_score(t_test, s_test))
    row["auprc_triaje"] = float(average_precision_score(t_test, s_test))
    row["brier_triaje"] = float(brier_score_loss(t_test, s_test))
    row["ece_triaje"] = ece_score(s_test, t_test.astype(float))
    row["ece_top1"] = ece_score(p_test.max(1), (pred == y_test).astype(float))

    primary = int(round(args.primary_sens * 100))
    for t in args.targets:
        tag = int(round(t * 100))
        thr = pick_threshold(t_val, s_val, t)
        test_op, val_op = op_point(t_test, s_test, thr), op_point(t_val, s_val, thr)
        row[f"umbral@{tag}"] = thr
        for k in ("sens", "spec", "ppv", "npv", "fn", "fp"):
            row[f"{k}@{tag}"] = test_op[k]
        row[f"val_spec@{tag}"] = val_op["spec"]

    thr_p = row[f"umbral@{primary}"]
    flagged = s_test >= thr_p
    for c in ATTENTION_CLASSES:
        m = y_test == CLASSES.index(c)
        row[f"fn_{c}"], row[f"n_{c}"] = int((~flagged & m).sum()), int(m.sum())

    if "dx_type" in test_df:  # analisis solo con etiquetas por histopatologia (seccion 8.1 del documento)
        h = (test_df["dx_type"].to_numpy() == "histo")
        if h.sum() > 0:
            row["n_histo"] = int(h.sum())
            row["balanced_accuracy_histo"] = float(balanced_accuracy_score(y_test[h], pred[h]))
            oph = op_point(t_test[h], s_test[h], thr_p)
            row[f"sens@{primary}_histo"], row[f"spec@{primary}_histo"] = oph["sens"], oph["spec"]

    ci = cluster_bootstrap_ci(y_test, p_test, thr_p, test_df["lesion_id"].to_numpy(), args.n_boot)
    for k, (lo, hi) in ci.items():
        base = {"sens": f"sens@{primary}", "spec": f"spec@{primary}"}.get(k, k)
        row[f"{base}_lo"], row[f"{base}_hi"] = lo, hi

    cm = confusion_matrix(y_test, pred, labels=labels)
    tp, rowsum, colsum, total = np.diag(cm), cm.sum(1), cm.sum(0), cm.sum()
    per_class = {c: {"sensibilidad": _div(tp[i], rowsum[i]),
                     "especificidad": _div(total - rowsum[i] - colsum[i] + tp[i], total - rowsum[i]),
                     "precision": _div(tp[i], colsum[i]),
                     "f1": _div(2 * tp[i], rowsum[i] + colsum[i]), "soporte": int(rowsum[i])}
                 for i, c in enumerate(CLASSES)}
    details = {"cm": cm, "per_class": per_class, "s_test": s_test, "t_test": t_test, "thr_primary": thr_p}
    return row, details


# --------------------------------------------------------------------------- #
# Graficas y tablas
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(splits: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.27
    for k, (name, d) in enumerate(splits.items()):
        counts = d["dx"].value_counts().reindex(CLASSES).fillna(0)
        ax.bar(np.arange(N_CLASSES) + (k - 1) * w, counts.values, w, label=f"{name} (n={len(d)})")
    ax.set_xticks(range(N_CLASSES), CLASSES)
    ax.set_yscale("log")
    ax.set_ylabel("Imagenes (escala log)")
    ax.set_title("Distribucion de clases por conjunto (split por lesion_id)")
    ax.legend()
    _save(fig, path)


def plot_training_curves(histories: dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i, (name, h) in enumerate(histories.items()):
        c = f"C{i}"
        axes[0].plot(h["val_loss"], color=c, label=name)
        axes[1].plot(h["val_accuracy"], color=c, label=name)
        for ax in axes:
            ax.axvline(h["phase1_epochs"] - 0.5, color=c, ls=":", alpha=0.4)
    axes[0].set(title="Perdida en validacion", xlabel="Epoca")
    axes[1].set(title="Accuracy en validacion", xlabel="Epoca")
    axes[0].legend(fontsize=8)
    fig.suptitle("Curvas de entrenamiento (linea punteada = inicio del fine-tuning)", y=1.02)
    _save(fig, path)


def plot_metric_bars(R: dict[str, dict], path: Path) -> None:
    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."), ("f1_macro", "F1 macro"),
               ("recall_macro", "Recall macro"), ("auc_macro_ovr", "AUC macro")]
    names = list(R)
    fig, ax = plt.subplots(figsize=(max(9, 1.4 * len(names)), 4.5))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [R[n]["row"][m] for m, _ in metrics]
        ax.bar(np.arange(len(metrics)) + (i - (len(names) - 1) / 2) * w, vals, w, label=n, color=f"C{i}")
    ax.set_xticks(range(len(metrics)), [l for _, l in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_title("Comparacion de modelos en TEST (split por lesion)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def plot_triage_ops(R: dict[str, dict], primary: int, path: Path) -> None:
    names = list(R)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(max(13, 1.6 * len(names) * 1.6), 4.5))
    for ax, key, title in ((axes[0], f"sens@{primary}", f"Sensibilidad (objetivo {primary}%)"),
                           (axes[1], f"spec@{primary}", "Especificidad (falsas alarmas)")):
        v = np.array([R[n]["row"][key] for n in names])
        lo = np.array([R[n]["row"][f"{key}_lo"] for n in names])
        hi = np.array([R[n]["row"][f"{key}_hi"] for n in names])
        ax.bar(x, v, color=[f"C{i}" for i in range(len(names))], yerr=[v - lo, hi - v], capsize=3)
        ax.set_xticks(x, names, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].axhline(primary / 100, color="red", ls="--", lw=1)
    fn = [R[n]["row"][f"fn@{primary}"] for n in names]
    axes[2].bar(x, fn, color=[f"C{i}" for i in range(len(names))])
    for xi, f in zip(x, fn):
        axes[2].text(xi, f, int(f), ha="center", va="bottom")
    axes[2].set_xticks(x, names, rotation=45, ha="right", fontsize=8)
    axes[2].set_title("Falsos negativos (peligrosas no marcadas)")
    fig.suptitle(f"Triaje: umbral fijado en validacion para sensibilidad >= {primary}%, aplicado a test", y=1.02)
    _save(fig, path)


def plot_roc_pr(R: dict[str, dict], primary: int, path: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for i, (n, r) in enumerate(R.items()):
        d, t, s = r["details"], r["details"]["t_test"], r["details"]["s_test"]
        fpr, tpr, _ = roc_curve(t, s)
        a1.plot(fpr, tpr, color=f"C{i}", label=f"{n} (AUC={r['row']['auc_triaje']:.3f})")
        a1.plot(1 - r["row"][f"spec@{primary}"], r["row"][f"sens@{primary}"], "o", color=f"C{i}")
        prec, rec, _ = precision_recall_curve(t, s)
        a2.plot(rec, prec, color=f"C{i}", label=f"{n} (AP={r['row']['auprc_triaje']:.3f})")
    a1.plot([0, 1], [0, 1], "k:", lw=0.8)
    a1.set(title=f"ROC 'peligrosa' vs 'benigna' (puntos = operacion a {primary}% sens.)",
           xlabel="1 - especificidad", ylabel="Sensibilidad")
    a2.set(title="Precision-Recall 'peligrosa'", xlabel="Recall (sensibilidad)", ylabel="Precision")
    a1.legend(fontsize=7)
    a2.legend(fontsize=7)
    for a in (a1, a2):
        a.grid(alpha=0.3)
    _save(fig, path)


def plot_confusion_grid(R: dict[str, dict], path: Path) -> None:
    n = len(R)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, r) in zip(axes.ravel(), R.items()):
        ax.axis("on")
        cm = r["details"]["cm"]
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(N_CLASSES), CLASSES, fontsize=8)
        ax.set_yticks(range(N_CLASSES), CLASSES, fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")
    fig.suptitle("Matrices de confusion (color = % por fila, numeros = conteos)", y=1.0)
    fig.tight_layout()
    _save(fig, path)


def plot_per_class_recall(R: dict[str, dict], path: Path) -> None:
    names = list(R)
    mat = np.array([[R[n]["details"]["per_class"][c]["sensibilidad"] for c in CLASSES] for n in names])
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 2))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(N_CLASSES), [f"{c}{'*' if c in ATTENTION_CLASSES else ''}" for c in CLASSES])
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title("Sensibilidad (recall) por clase, prediccion argmax   (* = clase peligrosa)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    _save(fig, path)


def plot_reliability(R: dict[str, dict], path: Path, bins: int = 10) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    edges = np.linspace(0, 1, bins + 1)
    for i, (n, r) in enumerate(R.items()):
        s, t = r["details"]["s_test"], r["details"]["t_test"].astype(float)
        idx = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1)
        xs = [s[idx == b].mean() for b in range(bins) if (idx == b).sum() >= 5]
        ys = [t[idx == b].mean() for b in range(bins) if (idx == b).sum() >= 5]
        ax.plot(xs, ys, "o-", color=f"C{i}", label=f"{n} (ECE={r['row']['ece_triaje']:.3f})")
    ax.plot([0, 1], [0, 1], "k:")
    ax.set(title="Calibracion de P(peligrosa)", xlabel="Probabilidad predicha", ylabel="Fraccion real de peligrosas")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_fn_breakdown(R: dict[str, dict], primary: int, path: Path) -> None:
    names = list(R)
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(names)), 4.5))
    bottom = np.zeros(len(names))
    for c, color in zip(ATTENTION_CLASSES, ("#d62728", "#ff7f0e", "#9467bd")):
        v = np.array([R[n]["row"][f"fn_{c}"] for n in names], dtype=float)
        ax.bar(names, v, bottom=bottom, label=c, color=color)
        bottom += v
    for i, b in enumerate(bottom):
        ax.text(i, b, int(b), ha="center", va="bottom")
    ax.set_title(f"Falsos negativos por tipo de lesion (umbral para sens. >= {primary}% en validacion)")
    ax.set_ylabel("Lesiones peligrosas sin marcar")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    _save(fig, path)


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _ci(row: dict, key: str) -> str:
    return f"{row[key]:.3f} [{row[f'{key}_lo']:.3f}-{row[f'{key}_hi']:.3f}]"


def write_tables(R: dict[str, dict], args: argparse.Namespace, out_dir: Path, deploy_note: str) -> None:
    primary = int(round(args.primary_sens * 100))
    df = pd.DataFrame([r["row"] for r in R.values()])
    df.to_csv(out_dir / "resultados_completos.csv", index=False)

    ops = []
    for r in R.values():
        for t in args.targets:
            tag = int(round(t * 100))
            ops.append({"modelo": r["row"]["modelo"], "sens_objetivo_val": t, "umbral": r["row"][f"umbral@{tag}"],
                        "sens_test": r["row"][f"sens@{tag}"], "esp_test": r["row"][f"spec@{tag}"],
                        "vpn_test": r["row"][f"npv@{tag}"], "ppv_test": r["row"][f"ppv@{tag}"],
                        "FN_test": r["row"][f"fn@{tag}"], "FP_test": r["row"][f"fp@{tag}"]})
    pd.DataFrame(ops).to_csv(out_dir / "puntos_operacion_triaje.csv", index=False)

    main_rows = [[n, _ci(r["row"], "accuracy"), _ci(r["row"], "balanced_accuracy"), _ci(r["row"], "f1_macro"),
                  f"{r['row']['f1_weighted']:.3f}", f"{r['row']['precision_macro']:.3f}",
                  f"{r['row']['recall_macro']:.3f}", f"{r['row']['auc_macro_ovr']:.3f}"] for n, r in R.items()]
    triage_rows = [[n, _ci(r["row"], "auc_triaje"), f"{r['row']['auprc_triaje']:.3f}", f"{r['row']['ece_triaje']:.3f}",
                    f"{r['row']['brier_triaje']:.3f}", f"{r['row']['ece_top1']:.3f}"] for n, r in R.items()]
    op_rows = [[n, f"{r['row'][f'umbral@{primary}']:.3f}", _ci(r["row"], f"sens@{primary}"),
                _ci(r["row"], f"spec@{primary}"), f"{r['row'][f'npv@{primary}']:.3f}",
                f"{r['row'][f'ppv@{primary}']:.3f}", str(r["row"][f"fn@{primary}"]), str(r["row"][f"fp@{primary}"])]
               for n, r in R.items()]
    fn_rows = [[n] + [f"{r['row'][f'fn_{c}']}/{r['row'][f'n_{c}']}" for c in ATTENTION_CLASSES] for n, r in R.items()]
    sens_rows = [[n] + [f"{r['row'][f'sens@{int(round(t * 100))}']:.3f}" for t in args.targets] for n, r in R.items()]

    md = [
        "# Resultados comparativos HAM10000 (conjunto de TEST, split por lesion_id)",
        "",
        "IC 95% por bootstrap remuestreando lesiones. Variante `+TTA` = promedio de 4 vistas (flips). "
        "`ENSEMBLE` = promedio de probabilidades de los modelos entrenados.",
        "",
        "## 1. Clasificacion en 7 clases (comparable a los papers)",
        _md_table(["Modelo", "Accuracy", "Balanced acc.", "F1 macro", "F1 weighted", "Precision macro",
                   "Recall macro", "AUC macro"], main_rows),
        "",
        "> Los papers reportan accuracy global con split aleatorio (posible fuga por lesion). "
        "Aqui el accuracy es menos informativo que balanced accuracy y F1 macro por el desbalance (nv ~67%).",
        "",
        "## 2. Riesgo binario (peligrosa = mel + bcc + akiec) y calibracion",
        _md_table(["Modelo", "AUC triaje", "AUPRC", "ECE triaje", "Brier triaje", "ECE top-1"], triage_rows),
        "",
        f"## 3. Punto de operacion de seguridad: umbral elegido en VALIDACION para sensibilidad >= {primary}%",
        _md_table(["Modelo", "Umbral", "Sensibilidad", "Especificidad", "VPN", "PPV", "FN", "FP"], op_rows),
        "",
        "Falsos negativos por clase peligrosa (no marcadas / total en test):",
        _md_table(["Modelo"] + ATTENTION_CLASSES, fn_rows),
        "",
        "## 4. Sensibilidad en test segun la sensibilidad objetivo fijada en validacion",
        _md_table(["Modelo"] + [f">= {int(round(t * 100))}%" for t in args.targets], sens_rows),
        "",
        "Si la sensibilidad en test queda por debajo del objetivo, el umbral de validacion es optimista: "
        "usar un objetivo mas alto o un umbral mas bajo.",
        "",
        "## 5. Modelo para la demo", deploy_note,
    ]
    (out_dir / "resultados.md").write_text("\n".join(md), encoding="utf-8")

    cols = [("modelo", "Modelo"), ("accuracy", "Acc"), ("balanced_accuracy", "Bal.Acc"), ("f1_macro", "F1 macro"),
            ("auc_macro_ovr", "AUC 7cl"), ("auc_triaje", "AUC triaje"), (f"sens@{primary}", f"Sens@{primary}"),
            (f"spec@{primary}", f"Esp@{primary}"), (f"npv@{primary}", "VPN"), (f"fn@{primary}", "FN"),
            ("ece_triaje", "ECE")]
    cells = [[(f"{r['row'][k]:.3f}" if isinstance(r["row"][k], float) else str(r["row"][k])) for k, _ in cols]
             for r in R.values()]
    fig, ax = plt.subplots(figsize=(13, 0.5 * len(cells) + 1.2))
    ax.axis("off")
    tbl = ax.table(cellText=cells, colLabels=[h for _, h in cols], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#dbe5f1")
    ax.set_title("Tabla comparativa de resultados en TEST", pad=12)
    _save(fig, out_dir / "graficas" / "00_tabla_resultados.png")


# --------------------------------------------------------------------------- #
# Reporte
# --------------------------------------------------------------------------- #
def build_report(names: list[str], args: argparse.Namespace, val_df: pd.DataFrame, test_df: pd.DataFrame,
                 splits: dict[str, pd.DataFrame], out_dir: Path) -> None:
    y_val, y_test = val_df["label"].to_numpy(), test_df["label"].to_numpy()
    plots = out_dir / "graficas"
    plots.mkdir(exist_ok=True)
    primary = int(round(args.primary_sens * 100))

    R: dict[str, dict] = {}
    probs_by_exp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    histories = {}
    for n in names:
        d = out_dir / n
        if not (d / "test_probs_tta.npy").exists():
            print(f"(omito {n}: aun no esta entrenado)")
            continue
        histories[n] = json.loads((d / "history.json").read_text())
        for suffix, tag in (("", ""), ("_tta", "+TTA")):
            pv, pt = np.load(d / f"val_probs{suffix}.npy"), np.load(d / f"test_probs{suffix}.npy")
            row, det = evaluate_variant(n + tag, y_val, pv, y_test, pt, test_df, args)
            R[n + tag] = {"row": row, "details": det, "exp": n, "tta": bool(tag)}
            if tag:
                probs_by_exp[n] = (pv, pt)
    if not R:
        raise SystemExit("No hay experimentos entrenados en --out-dir.")

    if args.ensemble and len(probs_by_exp) >= 2:
        pv = np.mean([p[0] for p in probs_by_exp.values()], axis=0)
        pt = np.mean([p[1] for p in probs_by_exp.values()], axis=0)
        row, det = evaluate_variant("ENSEMBLE+TTA", y_val, pv, y_test, pt, test_df, args)
        R["ENSEMBLE+TTA"] = {"row": row, "details": det, "exp": "ENSEMBLE", "tta": True}
        np.save(out_dir / "ensemble_test_probs.npy", pt)

    # Modelo para la demo: solo imagen (app_demo recibe una imagen), sin TTA (app_demo no lo aplica),
    # elegido por especificidad EN VALIDACION al mismo nivel de sensibilidad (nunca con test).
    cand = {k: v for k, v in R.items() if v["exp"] in EXPERIMENTS and not v["tta"] and not EXPERIMENTS[v["exp"]].meta}
    deploy_note = "No hay candidato solo-imagen entrenado."
    if cand:
        best = max(cand, key=lambda k: cand[k]["row"][f"val_spec@{primary}"])
        dep = out_dir / "deploy"
        dep.mkdir(exist_ok=True)
        shutil.copy(out_dir / best / "model.keras", dep / "skin_v2.keras")
        (dep / "class_order.json").write_text(json.dumps(CLASSES))
        info = {"experimento": best, "sensibilidad_objetivo": args.primary_sens,
                "attention_threshold": cand[best]["row"][f"umbral@{primary}"],
                "sens_test": cand[best]["row"][f"sens@{primary}"], "spec_test": cand[best]["row"][f"spec@{primary}"],
                "fn_test": cand[best]["row"][f"fn@{primary}"]}
        (dep / "triage_threshold.json").write_text(json.dumps(info, indent=2))
        deploy_note = (f"Elegido en validacion: **{best}** (solo imagen, sin TTA). Archivos en `deploy/`: `skin_v2.keras` "
                       f"y `triage_threshold.json`. Usar `ATTENTION_THRESHOLD={info['attention_threshold']:.3f}` en app_demo.py "
                       f"(sens. test {info['sens_test']:.3f}, esp. {info['spec_test']:.3f}, FN={info['fn_test']}).")

    shown = R if args.plot_all else {k: v for k, v in R.items() if v["tta"]}
    plot_class_distribution(splits, plots / "01_distribucion_clases.png")
    plot_training_curves(histories, plots / "02_curvas_entrenamiento.png")
    plot_metric_bars(shown, plots / "03_comparacion_metricas.png")
    plot_triage_ops(shown, primary, plots / "04_triaje_sens_esp_fn.png")
    plot_roc_pr(shown, primary, plots / "05_roc_pr_triaje.png")
    plot_confusion_grid(shown, plots / "06_matrices_confusion.png")
    plot_per_class_recall(shown, plots / "07_recall_por_clase.png")
    plot_reliability(shown, plots / "08_calibracion.png")
    plot_fn_breakdown(shown, primary, plots / "09_falsos_negativos_por_clase.png")
    write_tables(R, args, out_dir, deploy_note)

    print("\n" + "=" * 78 + f"\nRESUMEN EN TEST (umbral para sens. >= {primary}% fijado en validacion)\n" + "=" * 78)
    print(f"{'modelo':<22}{'acc':>7}{'balacc':>8}{'F1mac':>7}{'AUCtri':>8}{'sens':>7}{'esp':>7}{'FN':>5}")
    for n, r in R.items():
        w = r["row"]
        print(f"{n:<22}{w['accuracy']:>7.3f}{w['balanced_accuracy']:>8.3f}{w['f1_macro']:>7.3f}"
              f"{w['auc_triaje']:>8.3f}{w[f'sens@{primary}']:>7.3f}{w[f'spec@{primary}']:>7.3f}{w[f'fn@{primary}']:>5}")
    print(f"\nTablas y graficas en {out_dir}/ (resultados.md, resultados_completos.csv, graficas/)")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Carpeta con HAM10000_metadata.csv y las imagenes .jpg")
    p.add_argument("--out-dir", default="model_out")
    p.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS,
                   help=f"Disponibles: {', '.join(EXPERIMENTS)} (o 'all')")
    p.add_argument("--weights", default="imagenet", help="'imagenet' o 'none' (solo para pruebas)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=5)
    p.add_argument("--finetune-epochs", type=int, default=20)
    p.add_argument("--targets", nargs="+", type=float, default=[0.90, 0.95, 0.98, 0.99],
                   help="Sensibilidades objetivo para elegir el umbral en validacion")
    p.add_argument("--primary-sens", type=float, default=0.98, help="Objetivo usado en graficas/IC/modelo de demo")
    p.add_argument("--n-boot", type=int, default=500, help="Remuestreos bootstrap (por lesion)")
    p.add_argument("--copy-local", action="store_true", help="Copiar datos de Drive al disco local de Colab")
    p.add_argument("--no-cache", action="store_true", help="No cachear imagenes en RAM")
    p.add_argument("--force", action="store_true", help="Reentrenar aunque exista el experimento")
    p.add_argument("--report-only", action="store_true", help="Solo regenerar tablas y graficas")
    p.add_argument("--no-ensemble", dest="ensemble", action="store_false")
    p.add_argument("--plot-all", action="store_true", help="Graficar tambien las variantes sin TTA")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.experiments == ["all"]:
        args.experiments = list(EXPERIMENTS)
    unknown = [e for e in args.experiments if e not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"Experimentos desconocidos: {unknown}. Disponibles: {list(EXPERIMENTS)}")
    if round(args.primary_sens * 100) not in {int(round(t * 100)) for t in args.targets}:
        args.targets = sorted(set(args.targets) | {args.primary_sens})

    tf.keras.utils.set_random_seed(SEED)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"TensorFlow {tf.__version__} | GPUs: {tf.config.list_physical_devices('GPU') or 'ninguna (sera lento)'}")

    data_dir = Path(args.data_dir) if args.report_only else maybe_copy_local(Path(args.data_dir), args.copy_local)
    df = load_metadata(data_dir)
    validate_metadata(df, out_dir)
    train_df, val_df, test_df = split_by_lesion(df)
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)} (split por lesion_id, sin solapamiento)")
    pd.concat([d[["image_id", "lesion_id", "dx"]].assign(split=s)
               for s, d in (("train", train_df), ("val", val_df), ("test", test_df))]).to_csv(
        out_dir / "splits.csv", index=False)

    needs_meta = any(EXPERIMENTS[e].meta for e in args.experiments)
    meta_enc = None
    if needs_meta:
        missing = {"age", "sex", "localization"} - set(df.columns)
        if missing:
            raise ValueError(f"Para fusion de metadatos faltan columnas: {missing}")
        meta_enc = MetaEncoder().fit(train_df)  # ajustado solo con train

    if not args.report_only:
        for name in args.experiments:
            exp_dir = out_dir / name
            if (exp_dir / "test_probs_tta.npy").exists() and not args.force:
                print(f"[{name}] ya entrenado, se omite (usa --force para reentrenar)")
                continue
            train_experiment(name, EXPERIMENTS[name], args, train_df, val_df, test_df, meta_enc, exp_dir)

    build_report(args.experiments, args, val_df, test_df,
                 {"train": train_df, "val": val_df, "test": test_df}, out_dir)


if __name__ == "__main__":
    main()
