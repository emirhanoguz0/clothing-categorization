"""Accuracy, macro-F1, per-class P/R/F1, confusion matrix and provenance breakdowns (numpy only)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .contract import ClassSpec


def confusion(y_true, y_pred, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return matrix


def summarize(y_true, y_pred, spec: ClassSpec, active_codes, *, with_matrix=True) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = int(y_true.size)
    matrix = confusion(y_true, y_pred, spec.num_classes)
    tp = np.diag(matrix).astype(float)
    support = matrix.sum(1).astype(float)
    predicted = matrix.sum(0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    active = set(active_codes)
    per_class = []
    for i, code in enumerate(spec.codes):
        per_class.append({
            "code": code, "en": spec.names_en[i], "status": "ACTIVE" if code in active else "NOT_SUPPORTED",
            "support": int(support[i]), "predicted": int(predicted[i]),
            "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
        })
    scored = [i for i, c in enumerate(spec.codes) if c in active and support[i] > 0]
    codes = spec.codes
    group_ok = sum(spec.group(codes[t]) == spec.group(codes[p]) for t, p in zip(y_true, y_pred))
    lenient_ok = sum(spec.compatible(codes[t], codes[p]) for t, p in zip(y_true, y_pred))
    result = {
        "n": n,
        "accuracy": float(tp.sum() / n) if n else 0.0,
        "macro_f1": float(np.mean(f1[scored])) if scored else 0.0,
        "macro_precision": float(np.mean(precision[scored])) if scored else 0.0,
        "macro_recall": float(np.mean(recall[scored])) if scored else 0.0,
        "macro_classes": [codes[i] for i in scored],
        "group_accuracy": float(group_ok / n) if n else 0.0,
        "hierarchy_compatible_accuracy": float(lenient_ok / n) if n else 0.0,
        "per_class": per_class,
    }
    if with_matrix:
        result["confusion_matrix"] = matrix.tolist()
    return result


def breakdown(y_true, y_pred, groups, spec: ClassSpec, active_codes) -> dict:
    """Same metrics per provenance group (human / auto_keep / auto_relabel)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    out = {}
    for name in ("human", "auto_keep", "auto_relabel"):
        sel = groups == name
        if not sel.any():
            out[name] = {"n": 0}
            continue
        m = summarize(y_true[sel], y_pred[sel], spec, active_codes, with_matrix=False)
        out[name] = {k: m[k] for k in ("n", "accuracy", "macro_f1", "group_accuracy", "hierarchy_compatible_accuracy")}
    return out


def write_reports(out_dir: Path, metrics: dict, spec: ClassSpec, title: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "per_class.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["code", "en", "status", "support", "predicted", "precision", "recall", "f1"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metrics["per_class"])
    matrix = np.asarray(metrics["confusion_matrix"])
    with (out_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\pred"] + list(spec.codes))
        for code, row in zip(spec.codes, matrix):
            writer.writerow([code] + [int(v) for v in row])
    plot_confusion(matrix, spec, out_dir / "confusion_matrix.png", title)


def plot_confusion(matrix, spec: ClassSpec, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matrix = np.asarray(matrix, dtype=float)
    rows = matrix.sum(1, keepdims=True)
    norm = np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(spec.num_classes), spec.codes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(spec.num_classes), spec.codes, fontsize=8)
    for i in range(spec.num_classes):
        for j in range(spec.num_classes):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("label (noisy)")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, label="row-normalized")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_curves(history, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("loss")
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="train")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="val")
    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], label="val macro-F1")
    axes[1].set_title("accuracy / macro-F1")
    axes[2].plot(epochs, [h["lr_head"] for h in history], label="head")
    axes[2].plot(epochs, [h["lr_backbone"] for h in history], label="backbone")
    axes[2].set_yscale("log")
    axes[2].set_title("learning rate")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
