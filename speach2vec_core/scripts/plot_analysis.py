"""Render classification reports and acoustic evidence from completed runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
from scipy.signal import spectrogram
from sklearn.metrics import average_precision_score, precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_training_curves(log_path: Path, output_path: Path) -> None:
    history = pd.read_csv(log_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy / BCE loss", title="Training loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_waf"], label="train WAF")
    axes[1].plot(history["epoch"], history["val_waf"], label="validation WAF")
    axes[1].set(xlabel="Epoch", ylabel="Weighted F1", title="WAF by epoch")
    axes[1].legend()
    save_figure(fig, output_path)


def plot_class_report(metrics: dict, splits_path: Path, output_dir: Path) -> None:
    classes = pd.DataFrame(metrics["per_class"]).set_index("label")
    display_classes = classes.nlargest(min(40, len(classes)), "support")
    axes = display_classes[["precision", "recall", "f1"]].plot.barh(
        figsize=(9, max(3.5, len(display_classes) * .4)), color=["#457b9d", "#e59866", "#2a9d8f"]
    )
    axes.set(xlim=(0, 1), xlabel="Test score", ylabel="", title="Test metrics by class")
    save_figure(axes.figure, output_dir / "per_class_metrics.png")

    if splits_path.is_file():
        splits = pd.read_csv(splits_path, keep_default_na=False)
        splits["label"] = splits["label"].str.split(",")
        splits = splits.explode("label")
        counts = pd.crosstab(splits["label"], splits["split"])
        counts = counts.reindex(index=classes.index, columns=["train", "val", "test"]).fillna(0)
        display_labels = display_classes.index.intersection(counts.index)
        counts = counts.loc[display_labels]
        axes = counts.plot.barh(figsize=(9, max(3.5, len(counts) * .4)), stacked=True)
        axes.set(xlabel="Labeled utterances", ylabel="", title="Class support by split")
        save_figure(axes.figure, output_dir / "class_distribution.png")


def plot_confidence(records: list[dict], output_dir: Path) -> None:
    classes = list(records[0]["probabilities"])
    scores = np.array([[row["probabilities"][label] for label in classes] for row in records])
    multilabel = isinstance(records[0]["true_label"], list)
    true = np.array([[label in row["true_label"] if multilabel else label == row["true_label"]
                      for label in classes] for row in records])
    exact = np.array([row["is_correct"] for row in records], dtype=bool)
    row = np.arange(len(records))
    top = scores.argmax(axis=1)
    if multilabel:
        predicted = np.array([[label in row["pred_label"] for label in classes] for row in records])
        confidence = np.where(predicted, scores, 1 - scores).ravel()
        correct = (predicted == true).ravel()
    else:
        confidence = scores[row, top]
        correct = exact

    bins = np.linspace(0, 1, 11)
    assignments = np.digitize(confidence, bins[1:-1])
    points = [(confidence[mask].mean(), correct[mask].mean()) for i in range(10)
              if (mask := assignments == i).any()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].hist([confidence[correct], confidence[~correct]], bins=bins, stacked=True,
                 color=["#2a9d8f", "#e76f51"], label=["Correct", "Incorrect"])
    axes[0].legend()
    axes[0].set(xlim=(0, 1), xlabel="Decision confidence", ylabel="Decisions",
                title="Per-label decisions" if multilabel else "Utterance decisions")
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].scatter(*zip(*points), color="#2a9d8f")
    axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Observed accuracy",
                title="Reliability diagram")
    save_figure(fig, output_dir / "confidence_calibration.png")

    fig, ax = plt.subplots(figsize=(7.3, 5))
    supported = true.sum(axis=0)
    indices = np.argsort(-supported)[:min(30, len(classes))]
    for index in indices:
        label = classes[index]
        observed = true[:, index]
        if observed.any() and not observed.all():
            precision, recall, _ = precision_recall_curve(observed, scores[:, index])
            ap = average_precision_score(observed, scores[:, index])
            ax.step(recall, precision, where="post", label=f"{label} (AP {ap:.2f})")
    if ax.lines:
        ax.legend(loc="best")
        ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision",
               title="Test precision–recall by class")
        save_figure(fig, output_dir / "precision_recall.png")
    else:
        plt.close(fig)


def read_audio(record: dict) -> tuple[np.ndarray, int]:
    with sf.SoundFile(record["audio_path"]) as source:
        sample_rate = source.samplerate
        duration = record.get("max_input_duration_sec")
        count = min(len(source), round(duration * sample_rate)) if duration is not None else len(source)
        waveform = source.read(count, dtype="float32", always_2d=True).mean(axis=1)
    return waveform, sample_rate


def pitch_track(waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    if waveform.size / sample_rate < .05:
        return np.array([]), np.array([])
    pitch = parselmouth.Sound(waveform, sampling_frequency=sample_rate).to_pitch(
        time_step=.01, pitch_floor=65, pitch_ceiling=min(550, sample_rate / 2)
    )
    f0 = pitch.selected_array["frequency"].copy()
    f0[f0 == 0] = np.nan
    return pitch.xs(), f0


def plot_acoustic_distributions(records: list[dict], limit: int, output_dir: Path) -> None:
    all_classes = list(records[0]["probabilities"])
    support = {
        label: sum(label in (row["true_label"] if isinstance(row["true_label"], list) else [row["true_label"]])
                  for row in records)
        for label in all_classes
    }
    classes = sorted(all_classes, key=lambda label: (-support[label], label))[:min(30, len(all_classes))]
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(len(records))
    samples = {label: [] for label in classes}
    measured = {}
    for index in shuffled:
        record = records[index]
        truth = record["true_label"]
        labels = truth if isinstance(truth, list) else [truth]
        labels = [label for label in labels if label in samples and len(samples[label]) < limit]
        if not labels:
            continue
        waveform, rate = read_audio(record)
        _, f0 = pitch_track(waveform, rate)
        samples_measured = (
            20 * np.log10(max(float(np.sqrt(np.mean(waveform**2))), 1e-6)),
            float(np.nanmedian(f0)) if np.isfinite(f0).any() else np.nan,
        )
        measured[record["utt_id"]] = samples_measured
        for label in labels:
            samples[label].append(record["utt_id"])
        if all(len(ids) >= limit for ids in samples.values()):
            break
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.8, len(classes) * .55)))
    for i, (ax, title, unit) in enumerate(zip(axes, ("Utterance RMS", "Median voiced F0"), ("dBFS", "Hz"))):
        groups = [(label, [measured[utt][i] for utt in ids if np.isfinite(measured[utt][i])])
                  for label, ids in samples.items()]
        groups = [(label, values) for label, values in groups if values]
        if groups:
            ax.boxplot([values for _, values in groups], vert=False, showfliers=False)
            ax.set_yticks(range(1, len(groups) + 1), [f"{label} (n={len(values)})" for label, values in groups])
        ax.set(xlabel=unit, title=title)
    fig.suptitle(f"Test acoustic distributions · up to {limit} utterances per class")
    save_figure(fig, output_dir / "acoustic_distributions.png")


def plot_sample(record: dict, output_path: Path, frame_rate: float) -> None:
    attention_path = record.get("frame_attention_path")
    if not attention_path or not Path(attention_path).is_file():
        raise FileNotFoundError("The JSONL row has no saved attention array. Enable evidence.export_attention_weights and run evaluate.py again.")
    waveform, sample_rate = read_audio(record)
    if waveform.size == 0:
        raise ValueError(f"Empty audio for {record['utt_id']!r}")
    attention = np.load(attention_path)
    segment = min(waveform.size, max(2, round(.032 * sample_rate)))
    frequencies, times, power = spectrogram(
        waveform,
        fs=sample_rate,
        nperseg=segment,
        noverlap=segment * 3 // 4,
        mode="psd",
    )
    power_db = 10 * np.log10(np.maximum(power, 1e-12))
    attention_times = np.arange(len(attention), dtype=np.float32) / frame_rate
    duration = len(waveform) / sample_rate
    window = record["top_evidence_window"]

    rms_frame = max(1, int(0.025 * sample_rate))
    rms_hop = max(1, int(0.010 * sample_rate))
    if len(waveform) < rms_frame:
        padded_audio = np.pad(waveform, (0, rms_frame - len(waveform)))
        rms_frames = padded_audio[None, :]
    else:
        rms_frames = np.lib.stride_tricks.sliding_window_view(waveform, rms_frame)[::rms_hop]
    rms = np.sqrt(np.mean(rms_frames**2, axis=1) + 1e-12)
    rms_times = (np.arange(len(rms)) * rms_hop + rms_frame / 2) / sample_rate

    fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2, 1, 1, 1]})
    sample_times = np.arange(len(waveform)) / sample_rate
    axes[0].plot(sample_times, waveform, linewidth=0.45, color="#354f52")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(
        f"{record['utt_id']} | true={record['true_label']} | pred={record['pred_label']} | correct={record['is_correct']}"
    )
    axes[1].pcolormesh(times, frequencies, power_db, shading="auto", cmap="magma", vmin=np.percentile(power_db, 5), vmax=np.percentile(power_db, 99))
    axes[1].set_ylim(0, min(8000, sample_rate / 2))
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_title("Short-time power spectrogram")
    axes[2].plot(rms_times, rms, color="#2a9d8f", linewidth=1.0)
    axes[2].set_ylabel("RMS energy")
    axes[2].set_title("Short-time acoustic energy (25 ms window, 10 ms hop)")
    pitch_times, f0 = pitch_track(waveform, sample_rate)
    axes[3].plot(pitch_times, f0, ".", color="#315a8b", markersize=2)
    axes[3].set(ylabel="F0 (Hz)", title="Praat pitch track · voiced frames")
    axes[4].plot(attention_times, attention, color="#0077b6", linewidth=1.2)
    for ax in axes:
        ax.axvspan(window["start_sec"], window["end_sec"], color="#f4a261", alpha=0.28)
    axes[4].set(ylabel="Attention", xlabel="Time (s)", xlim=(0, duration),
                title=f"Frame attention · highlighted window mass {window['attention_mass']:.1%}")
    save_figure(fig, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("outputs/predictions_detailed.jsonl"))
    parser.add_argument("--utt-id", default=None)
    parser.add_argument("--train-log", type=Path, default=Path("outputs/train_log.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/metrics_summary.json"))
    parser.add_argument("--splits", type=Path, default=Path("outputs/splits.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/visualizations"))
    parser.add_argument("--frame-rate", type=float, default=50.0, help="Fallback for older predictions without frame rate")
    parser.add_argument("--top-cases", type=int, default=0, help="Plot this many high-confidence correct and incorrect cases each")
    parser.add_argument("--acoustic-per-class", type=int, default=30, help="Max test audio samples per class, 0 disables boxplots")
    args = parser.parse_args()
    if min(args.top_cases, args.acoustic_per_class) < 0 or args.frame_rate <= 0:
        parser.error("Case counts must be non-negative and frame rate must be positive.")
    if not any(path.is_file() for path in (args.train_log, args.metrics, args.predictions)):
        parser.error("No training or evaluation files found. Run train.py and evaluate.py, or specify their output paths.")
    if args.train_log.is_file():
        plot_training_curves(args.train_log, args.output_dir / "training_curves.png")
    if args.metrics.is_file():
        plot_class_report(json.loads(args.metrics.read_text(encoding="utf-8")), args.splits, args.output_dir)

    records = []
    if args.predictions.is_file():
        with args.predictions.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    if records:
        plot_confidence(records, args.output_dir)
        if args.acoustic_per_class:
            plot_acoustic_distributions(records, args.acoustic_per_class, args.output_dir)

    cases = {}
    if args.utt_id:
        record = next((row for row in records if row["utt_id"] == args.utt_id), None)
        if record is None:
            raise ValueError(f"utt_id {args.utt_id!r} was not found in {args.predictions}")
        cases[record["utt_id"]] = record
    if args.top_cases and not records:
        parser.error("--top-cases needs predictions_detailed.jsonl from evaluation.")
    if args.top_cases:
        for correct in (True, False):
            pool = (row for row in records if row["is_correct"] == correct)
            selected = sorted(pool, key=lambda row: row.get("decision_confidence", max(row["probabilities"].values())),
                              reverse=True)
            for row in selected[:args.top_cases]:
                cases[row["utt_id"]] = row
    for utt_id, record in cases.items():
        safe_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in utt_id)
        plot_sample(record, args.output_dir / f"{safe_id}_evidence.png", record.get("frame_rate_hz", args.frame_rate))


if __name__ == "__main__":
    main()
