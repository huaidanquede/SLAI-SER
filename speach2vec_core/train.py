"""Train an attentive MER-Caption classifier on cached emotion2vec frames."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config, set_seed
from src.dataset import CachedFeatureDataset, MERCaptionDataset, class_weights, collate_features, prepare_dataframe, save_splits
from src.features import cache_directory, ensure_feature_cache
from src.metrics import classification_metrics
from src.model import EmotionClassifier


def initialize_task_head(model: EmotionClassifier, seed: int) -> None:
    """Initialize pooling and classifier weights from a reproducible CPU RNG."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    layers = [module for module in model.pooling.modules() if isinstance(module, torch.nn.Linear)]
    layers.extend(module for module in model.classifier.modules() if isinstance(module, torch.nn.Linear))
    with torch.no_grad():
        for layer in layers:
            weight = torch.empty(layer.weight.shape, dtype=torch.float32, device="cpu")
            torch.nn.init.kaiming_uniform_(weight, a=5**0.5, generator=generator)
            layer.weight.copy_(weight.to(device=layer.weight.device, dtype=layer.weight.dtype))
            if layer.bias is not None:
                bound = layer.in_features**-0.5
                bias = torch.empty(layer.bias.shape, dtype=torch.float32, device="cpu")
                bias.uniform_(-bound, bound, generator=generator)
                layer.bias.copy_(bias.to(device=layer.bias.device, dtype=layer.bias.dtype))


def select_threshold(
    targets,
    probabilities: list,
    mode: str = "global",
    min_class_support: int = 10,
) -> float | list[float]:
    truth = np.asarray(targets, dtype=bool)
    scores = np.asarray(probabilities)
    support = truth.sum(axis=0)
    if mode == "per_class":
        global_threshold = select_threshold(targets, probabilities, "global")
        cutoffs = np.arange(5, 76, 5, dtype=np.float32) / 100  # [K]
        decisions = scores[:, :, None] >= cutoffs[None, None, :]  # [N,C,K]
        true_positives = np.logical_and(truth[:, :, None], decisions).sum(axis=0)  # [C,K]
        predicted_count = decisions.sum(axis=0)  # [C,K]
        denominator = support[:, None] + predicted_count  # [C,K]
        f1 = np.divide(2 * true_positives, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
        best_indices = f1.argmax(axis=1)
        thresholds = cutoffs[best_indices].astype(float)
        thresholds[support < min_class_support] = float(global_threshold)
        return thresholds.tolist()
    if mode != "global":
        raise ValueError("train.threshold_mode must be 'global' or 'per_class'.")
    best = (-1.0, 0.0)
    selected = 0.5
    for cutoff in np.arange(5, 76, 5) / 100:
        predicted = scores >= cutoff
        tp = (truth & predicted).sum(axis=0)
        denominator = support + predicted.sum(axis=0)
        f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
        candidate = (float(np.average(f1, weights=support)) if support.sum() else 0.0, -abs(cutoff - 0.5))
        if candidate > best:
            best, selected = candidate, float(cutoff)
    return selected


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    amp=False,
    grad_clip=5.0,
    threshold_mode="global",
    threshold_min_class_support=10,
):
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    targets: list = []
    predictions: list = []
    for batch in tqdm(loader, leave=False):
        features = batch["features"].to(device)  # [B,T,D]
        padding_mask = batch["padding_mask"].to(device)  # [B,T]
        labels = batch["labels"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits, _ = model.forward_features(features, padding_mask)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
        losses.append(float(loss.detach().cpu()))
        if labels.ndim == 2:
            targets.extend(labels.detach().cpu().int().tolist())
            predictions.extend(logits.detach().float().sigmoid().cpu().tolist())
        else:
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.argmax(dim=-1).detach().cpu().tolist())
    threshold = 0.5
    if loader.dataset.mode == "multi":
        if not training:
            threshold = select_threshold(targets, predictions, threshold_mode, threshold_min_class_support)
        cutoffs = np.asarray(threshold) if isinstance(threshold, list) else threshold
        predictions = (np.asarray(predictions) >= cutoffs).astype(int)
    metrics = classification_metrics(targets, predictions, loader.dataset.class_names)
    return sum(losses) / max(1, len(losses)), metrics, threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mer_caption_base.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--threshold-mode", choices=["global", "per_class"], default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--cache-shard-index", type=int, default=0)
    parser.add_argument("--cache-num-shards", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.output_dir is not None:
        config["train"]["output_dir"] = args.output_dir
    if args.dropout is not None:
        config["model"]["dropout"] = args.dropout
    if args.weight_decay is not None:
        config["train"]["weight_decay"] = args.weight_decay
    if args.threshold_mode is not None:
        config["train"]["threshold_mode"] = args.threshold_mode
    if args.max_epochs is not None:
        if args.max_epochs < 1:
            raise ValueError("--max-epochs must be at least 1.")
        config["train"]["epochs"] = min(int(config["train"]["epochs"]), args.max_epochs)
    set_seed(int(config.get("seed", 42)))
    output_dir = Path(config["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    frame, _ = prepare_dataframe(config, int(config["data"].get("split_seed", config.get("seed", 42))))
    save_splits(frame, output_dir / "splits.csv")
    classes = frame.attrs["label_names"]
    config["model"]["num_classes"] = len(classes)
    datasets = [MERCaptionDataset(frame, split, config) for split in ("train", "val", "test")]
    train_data, val_data, _ = datasets
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.cache_num_shards < 1 or not 0 <= args.cache_shard_index < args.cache_num_shards:
        raise ValueError("Cache shard index must be in [0, cache-num-shards).")
    cache_datasets = datasets[:2]
    if args.cache_only and args.cache_num_shards > 1:
        cache_datasets = []
        for split, dataset in zip(("train", "val"), datasets[:2]):
            indices = [
                index for index in range(len(dataset))
                if index % args.cache_num_shards == args.cache_shard_index
            ]
            shard_frame = dataset.frame.iloc[indices].copy()
            shard_frame.attrs["label_names"] = classes
            cache_datasets.append(MERCaptionDataset(shard_frame, split, config))

    # The frozen pretrained encoder is run once. Head training then uses compact cached [T,D] tensors.
    model = EmotionClassifier(config, len(classes), device=device).to(device)
    # FunASR/ModelScope initialization may alter global RNG state. Reinitialize the
    # task head with an explicit CPU generator so independent candidates differ.
    initialize_task_head(model, int(config.get("seed", 42)))
    set_seed(int(config.get("seed", 42)))
    model.encoder.eval()
    cache_dir = cache_directory(config)
    ensure_feature_cache(
        model.encoder,
        cache_datasets,
        cache_dir,
        batch_size=int(config["train"].get("feature_batch_size", config["train"]["batch_size"])),
        num_workers=int(config["data"].get("num_workers", 0)),
        device=device,
    )
    if args.cache_only:
        print(f"Frame feature cache is ready at {cache_dir}")
        return
    train_features = CachedFeatureDataset(train_data, cache_dir)
    val_features = CachedFeatureDataset(val_data, cache_dir)
    loader_args = {
        "batch_size": int(config["train"]["batch_size"]),
        "num_workers": int(config["data"].get("num_workers", 0)),
        "pin_memory": bool(config["data"].get("pin_memory", True)),
        "collate_fn": collate_features,
    }
    train_loader = DataLoader(train_features, shuffle=True, **loader_args)
    val_loader = DataLoader(val_features, shuffle=False, **loader_args)

    if config["labels"].get("mode", "single") == "single":
        weights = class_weights(train_data, len(classes)).to(device) if config["train"].get("class_weighted_loss", True) else None
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        (parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")),
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(config["train"].get("amp", True) and device.type == "cuda"))
    if train_data.mode == "multi" and config["train"].get("class_weighted_loss", True):
        positive_weights = class_weights(train_data, len(classes)).to(device)
        maximum = float(config["train"].get("positive_weight_max", 10.0))
        positive_weights = positive_weights.clamp(max=maximum)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    log_path = output_dir / config["train"].get("log_name", "train_log.csv")
    best_waf = -1.0
    epochs_without_improvement = 0
    patience = int(config["train"].get("early_stopping_patience", 0))
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["epoch", "train_loss", "train_waf", "val_loss", "val_waf", "val_wa", "val_ua", "val_macro_f1", "val_subset_accuracy", "val_threshold"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, int(config["train"]["epochs"]) + 1):
            train_loss, train_metrics, _ = run_epoch(
                model, train_loader, criterion, device, optimizer, scaler,
                bool(config["train"].get("amp", True)), float(config["train"].get("grad_clip_norm", 5.0)),
            )
            val_loss, val_metrics, threshold = run_epoch(
                model, val_loader, criterion, device,
                threshold_mode=config["train"].get("threshold_mode", "global"),
                threshold_min_class_support=int(config["train"].get("threshold_min_class_support", 10)),
            )
            row = {
                "epoch": epoch, "train_loss": train_loss, "train_waf": train_metrics["WAF"],
                "val_loss": val_loss, "val_waf": val_metrics["WAF"], "val_wa": val_metrics["WA"],
                "val_ua": val_metrics["UA"], "val_macro_f1": val_metrics["Macro-F1"],
                "val_subset_accuracy": val_metrics.get("Subset-Accuracy", 0.0),
                "val_threshold": threshold,
            }
            writer.writerow(row)
            handle.flush()
            print(row)
            if val_metrics["WAF"] > best_waf:
                best_waf = val_metrics["WAF"]
                epochs_without_improvement = 0
                torch.save(
                    {"head_state": {key: value for key, value in model.state_dict().items() if not key.startswith("encoder.")},
                     "classes": classes, "config": config, "epoch": epoch, "decision_threshold": threshold,
                     "val_metrics": {key: value for key, value in val_metrics.items() if key != "confusion_matrix"},
                     "feature_cache": str(cache_dir)},
                    output_dir / config["train"].get("checkpoint_name", "best.pt"),
                )
            else:
                epochs_without_improvement += 1
                if patience > 0 and epochs_without_improvement >= patience:
                    print(f"Early stopping after {epoch} epochs. Best validation WAF={best_waf:.4f}.")
                    break
    print(f"Best validation WAF={best_waf:.4f}. Splits saved in {output_dir / 'splits.csv'}")


if __name__ == "__main__":
    main()
