"""Evaluate the best validation checkpoint on the held-out test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config, set_seed
from src.dataset import CachedFeatureDataset, MERCaptionDataset, collate_features, feature_cache_name, prepare_dataframe, save_splits
from src.evidence_extractor import export_audio_clip, top_evidence_window
from src.features import cache_directory, ensure_feature_cache
from src.metrics import classification_metrics, save_confusion_matrix
from src.model import EmotionClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mer_caption_base.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--export-clips", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicitly authorize evaluation on the held-out test split after model selection.",
    )
    args = parser.parse_args()
    if not args.allow_test:
        parser.error("Held-out test evaluation requires --allow-test after model and settings are locked.")
    config = load_config(args.config)
    set_seed(int(config.get("seed", 42)))
    if args.output_dir is not None:
        config["train"]["output_dir"] = args.output_dir
    output_dir = Path(config["train"]["output_dir"])
    checkpoint_path = Path(args.checkpoint or output_dir / config["train"].get("checkpoint_name", "best.pt"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    threshold = checkpoint.get("decision_threshold", 0.5)

    frame, _ = prepare_dataframe(config, int(config["data"].get("split_seed", config.get("seed", 42))))
    if list(frame.attrs["label_names"]) != list(classes):
        raise ValueError("Current label mapping/classes differ from the checkpoint. Reuse the training configuration.")
    split_path = output_dir / "splits.csv"
    if not split_path.exists():
        save_splits(frame, split_path)
    test_data = MERCaptionDataset(frame, "test", config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["model"]["num_classes"] = len(classes)
    model = EmotionClassifier(config, len(classes), device=device).to(device)
    model.load_state_dict(checkpoint["head_state"])

    cache_dir = cache_directory(config)
    ensure_feature_cache(
        model.encoder,
        [test_data],
        cache_dir,
        batch_size=int(config["train"].get("feature_batch_size", config["train"]["batch_size"])),
        num_workers=int(config["data"].get("num_workers", 0)),
        device=device,
    )
    feature_data = CachedFeatureDataset(test_data, cache_dir)
    loader = DataLoader(
        feature_data,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 0)),
        pin_memory=bool(config["data"].get("pin_memory", True)),
        collate_fn=collate_features,
    )
    model.eval()

    y_true: list = []
    y_pred: list = []
    records: list[dict] = []
    raw_labels = (
        test_data.frame.set_index("utt_id")["label_tokens"].to_dict() if test_data.mode == "multi" else {}
    )
    window_frames = int(round(float(config["evidence"].get("window_sec", 1.5)) * model.encoder.frame_rate_hz))
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Testing"):
            logits, frame_weights = model.forward_features(
                batch["features"].to(device), batch["padding_mask"].to(device)
            )
            multilabel = batch["labels"].ndim == 2
            probabilities = (torch.sigmoid(logits) if multilabel else torch.softmax(logits, dim=-1)).cpu()
            if multilabel:
                cutoff = torch.as_tensor(threshold, dtype=probabilities.dtype).view(1, -1) if isinstance(threshold, list) else threshold
                predicted = (probabilities >= cutoff).int()
            else:
                predicted = probabilities.argmax(dim=-1)
            true = batch["labels"].int().tolist()
            confidence = (
                torch.where(predicted.bool(), probabilities, 1 - probabilities).min(dim=1).values
                if multilabel else probabilities.max(dim=1).values
            ).tolist()
            predicted = predicted.tolist()
            y_true.extend(true)
            y_pred.extend(predicted)

            for index, (target, prediction) in enumerate(zip(true, predicted)):
                valid_frames = int((~batch["padding_mask"][index]).sum().item())
                evidence = top_evidence_window(
                    frame_weights[index],
                    window_frames=window_frames,
                    frame_rate=model.encoder.frame_rate_hz,
                    valid_frames=valid_frames,
                )
                attention_path = None
                if config["evidence"].get("export_attention_weights", True):
                    attention_dir = output_dir / "attention_weights"
                    attention_dir.mkdir(parents=True, exist_ok=True)
                    attention_path = attention_dir / feature_cache_name(batch["utt_id"][index]).replace(".pt", ".npy")
                    np.save(attention_path, frame_weights[index, :valid_frames].detach().cpu().numpy())
                if multilabel:
                    true_value = [classes[j] for j, value in enumerate(target) if value]
                    pred_value = [classes[j] for j, value in enumerate(prediction) if value]
                    correct = set(true_value) == set(pred_value)
                else:
                    true_value = classes[target]
                    pred_value = classes[prediction]
                    correct = target == prediction
                utt_id = batch["utt_id"][index]
                records.append({
                    "utt_id": utt_id,
                    "audio_path": batch["audio_path"][index],
                    "gt_caption": batch["gt_caption"][index],
                    "true_label": true_value,
                    **({"true_labels_full": raw_labels[utt_id]} if multilabel else {}),
                    "pred_label": pred_value,
                    "is_correct": correct,
                    "probabilities": {name: float(probabilities[index, j]) for j, name in enumerate(classes)},
                    "decision_confidence": confidence[index],
                    **({"decision_threshold": threshold} if multilabel else {}),
                    "top_evidence_window": evidence,
                    "frame_attention_path": str(attention_path) if attention_path else None,
                    "frame_rate_hz": model.encoder.frame_rate_hz,
                    "max_input_duration_sec": test_data.max_samples / test_data.sample_rate,
                })

    if test_data.mode == "multi":
        evaluable_indices = [index for index, row in enumerate(y_true) if any(row)]
        scored_true = [y_true[index] for index in evaluable_indices]
        scored_pred = [y_pred[index] for index in evaluable_indices]
    else:
        scored_true, scored_pred = y_true, y_pred
    metric_data = classification_metrics(scored_true, scored_pred, classes)
    if test_data.mode == "multi":
        metric_data["Metric-Samples-Scored"] = len(scored_true)
        metric_data["Metric-Samples-Excluded-Without-In-Vocabulary-Labels"] = len(y_true) - len(scored_true)
    confusion = metric_data.pop("confusion_matrix")
    if raw_labels:
        class_set = set(classes)
        total_labels = sum(len(labels) for labels in raw_labels.values())
        projected_labels = sum(sum(label in class_set for label in labels) for labels in raw_labels.values())
        fully_covered = [
            row for row in records
            if all(label in class_set for label in raw_labels[row["utt_id"]])
        ]
        in_vocabulary_matches = sum(row["is_correct"] for row in fully_covered)
        metric_data.update({
            "Decision-Threshold": threshold,
            "Test-Samples": len(records),
            "Samples-Without-In-Vocabulary-Labels": sum(not any(label in class_set for label in labels) for labels in raw_labels.values()),
            "Reference-Label-Coverage": projected_labels / total_labels,
            "Samples-With-All-Labels-In-Vocabulary": len(fully_covered),
            "Complete-Label-Subset-Accuracy": in_vocabulary_matches / len(fully_covered) if fully_covered else 0.0,
            "In-Vocabulary-Subset-Accuracy": metric_data.get("Subset-Accuracy", 0.0),
        })
    metric_data["Metrics-Scope"] = "Per-label metrics are computed over test samples with at least one label in the training-derived output vocabulary. Out-of-vocabulary reference labels are excluded and coverage is reported separately. Predictions remain available for all test samples."
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(metric_data, handle, ensure_ascii=False, indent=2)
    with (output_dir / "metrics_summary.md").open("w", encoding="utf-8") as handle:
        handle.write("# MER-Caption test metrics\n\n")
        if raw_labels:
            handle.write("Classification metrics use the training vocabulary. Full references are in the prediction file.\n\n")
        for key, value in metric_data.items():
            if key != "per_class" and not isinstance(value, (dict, list, str)):
                handle.write(f"- {key}: {value:.4f}\n")
        if isinstance(metric_data.get("metric_definitions"), dict):
            handle.write("\n## Metric definitions\n\n")
            for key, description in metric_data["metric_definitions"].items():
                handle.write(f"- {key}: {description}\n")
        handle.write(f"\nEvaluation scope: {metric_data['Metrics-Scope']}\n")
        handle.write("\n| Class | Precision | Recall | F1 | Support |\n|---|---:|---:|---:|---:|\n")
        for row in metric_data["per_class"]:
            handle.write(f"| {row['label']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |\n")
    save_confusion_matrix(confusion, classes, output_dir / "confusion_matrix.png", output_dir / "confusion_matrix.csv")
    with (output_dir / "predictions_detailed.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if args.export_clips or config["evidence"].get("export_clips", False):
        ranked = sorted(records, key=lambda row: row["decision_confidence"], reverse=True)
        correct = [row for row in ranked if row["is_correct"]]
        errors = [row for row in ranked if not row["is_correct"]]
        selected = [("correct", row) for row in correct[:int(config["evidence"].get("top_n_correct", 20))]]
        selected.extend(("error", row) for row in errors[:int(config["evidence"].get("top_n_errors", 20))])
        clip_dir = Path(config["evidence"].get("clips_dir", output_dir / "audit_clips"))
        for category, row in selected:
            window = row["top_evidence_window"]
            safe_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in row["utt_id"])
            export_audio_clip(
                row["audio_path"], clip_dir / category / f"{safe_id}.wav",
                window["start_sec"], window["end_sec"], int(config["data"].get("sample_rate", 16000)),
            )
    print(f"Evaluation artifacts written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
