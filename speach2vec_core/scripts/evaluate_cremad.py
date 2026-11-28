"""Zero-shot evaluation of the official emotion2vec+ classifier on CREMA-D.

This script does not train a model.  It evaluates the classifier shipped with
``iic/emotion2vec_plus_base`` on the six CREMA-D voice labels and writes a
reproducible report, predictions, confusion matrix, acoustic evidence windows,
and optional listening clips.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm


MODEL_NAME = "iic/emotion2vec_plus_base"
SAMPLE_RATE = 16_000
CREMA_LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad")
DISPLAY_LABELS = (*CREMA_LABELS, "out_of_set")
FILENAME_RE = re.compile(
    # Most CREMA-D levels use XX, HI, MD, or LO. One released file uses a
    # one-character X suffix, so accept any non-empty alphabetic level code.
    r"^(?P<actor>\d{4})_(?P<sentence>[A-Z]{3})_(?P<emotion>ANG|DIS|FEA|HAP|NEU|SAD)_(?P<level>[A-Z]+)$",
    re.IGNORECASE,
)
EMOTION_CODES = {
    "ANG": "angry",
    "DIS": "disgusted",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/CREMA-D"))
    parser.add_argument("--audio-dir", type=Path, default=None, help="Override data-root/AudioWAV")
    parser.add_argument("--zip", type=Path, default=None, help="Extract this CREMA-D archive into data-root first")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cremad_eval"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--model-local-path", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N sorted files")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--evidence-window-sec", type=float, default=1.5)
    parser.add_argument("--evidence-hop-sec", type=float, default=0.01)
    parser.add_argument("--export-clips", action="store_true")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def select_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def extract_archive(archive: Path, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(root)


def manifest(audio_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    files = sorted(audio_dir.rglob("*.wav"))
    for path in files:
        match = FILENAME_RE.match(path.stem)
        if match is None:
            continue
        fields = {key: value.lower() for key, value in match.groupdict().items()}
        fields["utt_id"] = path.stem
        fields["audio_path"] = str(path.resolve())
        fields["true_label"] = EMOTION_CODES[fields["emotion"].upper()]
        rows.append(fields)
    if not rows:
        raise FileNotFoundError(
            f"No CREMA-D WAV files with standard names were found under {audio_dir}. "
            "Expected files such as 1001_DFA_ANG_XX.wav."
        )
    return pd.DataFrame(rows).sort_values("utt_id").reset_index(drop=True)


def load_audio(path: str) -> tuple[np.ndarray, int]:
    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = np.gcd(rate, SAMPLE_RATE)
        waveform = resample_poly(waveform, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)
        rate = SAMPLE_RATE
    return np.nan_to_num(waveform).astype(np.float32, copy=False), rate


def acoustic_evidence(waveform: np.ndarray, rate: int, window_sec: float, hop_sec: float) -> dict[str, float]:
    frame = max(1, round(window_sec * rate))
    hop = max(1, round(hop_sec * rate))
    if waveform.size <= frame:
        windows = waveform[None, :]
    else:
        count = 1 + (waveform.size - frame) // hop
        windows = np.stack([waveform[index * hop : index * hop + frame] for index in range(count)])
    rms = np.sqrt(np.mean(windows**2, axis=1) + 1e-12)
    weights = rms / max(float(rms.sum()), 1e-12)
    index = int(np.argmax(weights))
    start = index * hop / rate
    end = min(waveform.size / rate, start + frame / rate)
    return {
        "start_sec": float(start),
        "end_sec": float(end),
        "energy_mass": float(weights[index]),
        "rms_dbfs": float(20 * np.log10(max(float(rms[index]), 1e-8))),
        "evidence_type": "short_time_rms_energy",
    }


def normalize_label(value: str) -> str:
    return value.rsplit("/", 1)[-1].strip().lower()


def run_inference(
    model: Any,
    waveform: np.ndarray,
    path: str,
) -> dict[str, Any]:
    result = model.generate(
        input=waveform,
        granularity="utterance",
        extract_embedding=False,
        disable_pbar=True,
    )
    item = result[0] if isinstance(result, list) else result
    labels = [normalize_label(str(label)) for label in item["labels"]]
    scores = np.asarray(item["scores"], dtype=np.float64)
    if scores.ndim != 1 or len(labels) != len(scores) or not np.isfinite(scores).all():
        raise RuntimeError(f"Invalid emotion2vec output for {path}")
    probabilities = dict(zip(labels, scores.tolist()))
    prediction = labels[int(scores.argmax())]
    return {"pred_label": prediction, "probabilities": probabilities, "confidence": float(scores.max())}


def mapped_prediction(label: str) -> str:
    return label if label in CREMA_LABELS else "out_of_set"


def write_confusion(cm: np.ndarray, output_dir: Path) -> None:
    csv = pd.DataFrame(cm, index=DISPLAY_LABELS, columns=DISPLAY_LABELS)
    csv.to_csv(output_dir / "confusion_matrix.csv", index_label="true_label")
    totals = cm.sum(axis=1, keepdims=True)
    percent = np.divide(cm, totals, out=np.zeros_like(cm, dtype=float), where=totals != 0) * 100
    annotations = np.array(
        [[f"{percent[row, col]:.1f}%\n(n={cm[row, col]})" for col in range(cm.shape[1])] for row in range(cm.shape[0])],
        dtype=object,
    )
    size = max(8.0, len(DISPLAY_LABELS) * 1.1)
    fig, ax = plt.subplots(figsize=(size, size * 0.86))
    image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(image, ax=ax, label="Share of true row (%)", fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(DISPLAY_LABELS)), DISPLAY_LABELS, rotation=40, ha="right")
    ax.set_yticks(range(len(DISPLAY_LABELS)), DISPLAY_LABELS)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, annotations[row, col], ha="center", va="center", fontsize=8)
    ax.set(xlabel="Predicted label", ylabel="True label", title="CREMA-D confusion matrix\nrow-normalized recall and sample counts")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def calculate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [record["true_label"] for record in records]
    y_pred = [record["mapped_pred_label"] for record in records]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CREMA_LABELS, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=DISPLAY_LABELS)
    total = max(len(records), 1)
    weighted_f1 = float(np.average(f1, weights=support)) if support.sum() else 0.0
    class_recall = np.divide(np.diag(cm)[: len(CREMA_LABELS)], cm[: len(CREMA_LABELS)].sum(axis=1), out=np.zeros(len(CREMA_LABELS), dtype=float), where=cm[: len(CREMA_LABELS)].sum(axis=1) != 0)
    return {
        "dataset": "CREMA-D",
        "model": MODEL_NAME,
        "test_samples": len(records),
        "WAF": weighted_f1,
        "WA": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "UA": float(class_recall.mean()),
        "Macro-F1": float(f1.mean()),
        "out_of_set_predictions": int(sum(label == "out_of_set" for label in y_pred)),
        "metric_definitions": {
            "WAF": "support-weighted F1 over the six CREMA-D classes",
            "WA": "utterance accuracy after mapping non-CREMA predictions to out_of_set",
            "UA": "mean recall over the six CREMA-D classes",
            "Macro-F1": "unweighted mean F1 over the six CREMA-D classes",
        },
        "per_class": [
            {"label": label, "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(CREMA_LABELS)
        ],
    }


def write_metrics(metrics: dict[str, Any], output_dir: Path) -> None:
    (output_dir / "metrics_summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# CREMA-D zero-shot evaluation", "", f"Model: `{metrics['model']}`", f"Samples: {metrics['test_samples']}", "", "| Metric | Value |", "|---|---:|"]
    for key in ("WAF", "WA", "UA", "Macro-F1"):
        lines.append(f"| {key} | {metrics[key]:.4f} |")
    lines += ["", "## Per-class metrics", "", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    lines.extend(f"| {row['label']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |" for row in metrics["per_class"])
    lines += ["", "## Scope", "", "The official classifier is evaluated without CREMA-D fine-tuning. `out_of_set` predictions count as errors. Acoustic evidence is short-time RMS energy, not model attention.", ""]
    (output_dir / "metrics_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_visualizations(records: list[dict[str, Any]], output_dir: Path) -> None:
    frame = pd.DataFrame(records)
    counts = frame["true_label"].value_counts().reindex(CREMA_LABELS, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    counts.plot.bar(ax=ax, color="#457b9d")
    ax.set(xlabel="True emotion", ylabel="Utterances", title="CREMA-D evaluation class distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    correct = frame["is_correct"].astype(bool)
    ax.hist([frame.loc[correct, "confidence"], frame.loc[~correct, "confidence"]], bins=np.linspace(0, 1, 11), label=["Correct", "Incorrect"], color=["#2a9d8f", "#e76f51"])
    ax.set(xlim=(0, 1), xlabel="Maximum model probability", ylabel="Utterances", title="Prediction confidence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "confidence_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def export_clip(record: dict[str, Any], destination: Path) -> None:
    waveform, rate = load_audio(record["audio_path"])
    window = record["top_evidence_window"]
    start = max(0, round(window["start_sec"] * rate))
    end = min(len(waveform), round(window["end_sec"] * rate))
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, waveform[start:end], rate, subtype="PCM_16")


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    root = args.data_root.resolve()
    if args.zip is not None:
        extract_archive(args.zip.resolve(), root)
    audio_dir = (args.audio_dir or root / "AudioWAV").resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = manifest(audio_dir)
    if args.start:
        frame = frame.iloc[args.start :]
    if args.limit is not None:
        frame = frame.iloc[: args.limit]
    manifest_path = output_dir / "cremad_manifest.csv"
    frame.to_csv(manifest_path, index=False)
    prediction_path = output_dir / "predictions_detailed.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and prediction_path.is_file():
        with prediction_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    existing[row["utt_id"]] = row
    from funasr import AutoModel

    device = select_device(args.device)
    model = AutoModel(model=str(args.model_local_path or args.model), hub="ms", device=str(device), ncpu=4, disable_update=True)
    records: list[dict[str, Any]] = []
    append = prediction_path.open("a", encoding="utf-8")
    try:
        for row in tqdm(frame.to_dict("records"), desc="CREMA-D inference"):
            if row["utt_id"] in existing:
                records.append(existing[row["utt_id"]])
                continue
            waveform, rate = load_audio(row["audio_path"])
            inference = run_inference(model, waveform, row["audio_path"])
            record = {
                "utt_id": row["utt_id"], "audio_path": row["audio_path"], "actor_id": row["actor"], "true_label": row["true_label"],
                "pred_label": inference["pred_label"], "mapped_pred_label": mapped_prediction(inference["pred_label"]),
                "is_correct": mapped_prediction(inference["pred_label"]) == row["true_label"], "confidence": inference["confidence"],
                "probabilities": inference["probabilities"], "top_evidence_window": acoustic_evidence(waveform, rate, args.evidence_window_sec, args.evidence_hop_sec),
            }
            append.write(json.dumps(record, ensure_ascii=False) + "\n")
            append.flush()
            records.append(record)
    finally:
        append.close()
    metrics = calculate_metrics(records)
    metrics["model"] = str(args.model_local_path or args.model)
    write_metrics(metrics, output_dir)
    write_confusion(confusion_matrix([r["true_label"] for r in records], [r["mapped_pred_label"] for r in records], labels=DISPLAY_LABELS), output_dir)
    write_visualizations(records, output_dir)
    if args.export_clips:
        ranked = sorted(records, key=lambda r: r["confidence"], reverse=True)
        for kind, rows in (("correct", [r for r in ranked if r["is_correct"]]), ("errors", [r for r in ranked if not r["is_correct"]])):
            for record in rows[: args.top_n]:
                export_clip(record, output_dir / "audit_clips" / kind / f"{record['utt_id']}.wav")
    print(f"Wrote CREMA-D artifacts to {output_dir}")


if __name__ == "__main__":
    main()
