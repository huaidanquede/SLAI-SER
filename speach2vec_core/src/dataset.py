"""MER-Caption labels, deterministic splits, and audio/feature datasets."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


def _clean_label(value: Any) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", str(value).strip().casefold())
    return "_".join(cleaned.split())


def _tokens(value: str) -> list[str]:
    return list(dict.fromkeys(filter(None, map(_clean_label, re.split(r"[,;|/]", value)))))


def _audio_path(value: Any, audio_dir: str | Path) -> str:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return str(path)
    if path.exists():
        return str(path.resolve())
    return str(Path(audio_dir) / path)


def _read_annotations(path: str, id_col: str, required: list[str]) -> pd.DataFrame:
    csv_path = Path(path).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Configured annotation CSV was not found: {csv_path.resolve()}. "
            "Check data.csv_path in the YAML and confirm the dataset is present on the Slurm node."
        )
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = set([id_col, *required]).difference(frame.columns)
    if missing:
        raise ValueError(f"CSV {csv_path} is missing columns {sorted(missing)}. Found: {list(frame.columns)}")
    ids = frame[id_col].str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"CSV {csv_path} contains blank or duplicate sample IDs.")
    return frame.assign(utt_id=ids)


def prepare_dataframe(config: dict[str, Any], seed: int = 42) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    data_cfg = config["data"]
    label_cfg = config["labels"]
    id_col, label_col = data_cfg["id_column"], data_cfg["label_column"]
    frame = _read_annotations(data_cfg["csv_path"], id_col, [label_col])
    test_csv = data_cfg.get("test_csv_path")
    if test_csv:
        if data_cfg.get("split_file"):
            raise ValueError("Configure either data.test_csv_path or data.split_file.")
        test_id_col = data_cfg.get("test_id_column", id_col)
        test = _read_annotations(test_csv, test_id_col, [label_col])
        overlap = set(frame["utt_id"]).intersection(test["utt_id"])
        if overlap:
            if not data_cfg.get("exclude_test_ids_from_train", False):
                raise ValueError(
                    f"Train and test annotation files share {len(overlap)} sample IDs. "
                    "Set data.exclude_test_ids_from_train to reserve those IDs for testing."
                )
            frame = frame.loc[~frame["utt_id"].isin(overlap)]
            print(f"Reserved {len(overlap)} overlapping IDs for the held-out test split.")
        frame = pd.concat([frame.assign(split="train"), test.assign(split="test")], ignore_index=True)
    caption_col = data_cfg.get("caption_column", "caption")
    frame["gt_caption"] = frame[caption_col].fillna("") if caption_col in frame else ""
    if caption_csv := data_cfg.get("caption_csv_path"):
        captions = _read_annotations(caption_csv, data_cfg.get("caption_id_column", id_col), [caption_col])
        fallback = frame["utt_id"].map(captions.set_index("utt_id")[caption_col]).fillna("")
        frame["gt_caption"] = frame["gt_caption"].mask(frame["gt_caption"].eq(""), fallback)
    audio_col = data_cfg.get("audio_column", "audio_path")
    if audio_col in frame:
        def resolve_audio(value: Any, utt_id: str) -> str:
            if pd.isna(value) or not str(value).strip():
                return str(Path(data_cfg["audio_dir"]) / f"{utt_id}.wav")
            return _audio_path(value, data_cfg["audio_dir"])

        frame["audio_path"] = [resolve_audio(value, utt_id) for value, utt_id in zip(frame[audio_col], frame["utt_id"])]
    else:
        frame["audio_path"] = frame["utt_id"].map(lambda value: str(Path(data_cfg["audio_dir"]) / f"{value}.wav"))

    mode = label_cfg.get("mode", "single")
    if mode == "single":
        mapping = {_clean_label(key): _clean_label(value) for key, value in label_cfg.get("mapping", {}).items()}
        classes = [_clean_label(value) for value in label_cfg.get("standard_classes", [])]
        if len(classes) < 2:
            raise ValueError("labels.standard_classes must define at least two classes")
        raw_labels = frame[label_col].map(_clean_label)
        frame["label"] = raw_labels.map(lambda value: mapping.get(value, value if value in classes else None))
        frame = frame[frame["label"].notna()].copy()
        class_to_id = {name: index for index, name in enumerate(classes)}
        frame["label_id"] = frame["label"].map(class_to_id).astype(int)
    elif mode == "multi":
        frame["label_tokens"] = frame[label_col].fillna("").map(_tokens)
        frame = frame[frame["label_tokens"].map(bool)].copy()
        frame["label"] = frame["label_tokens"].map(",".join)
    else:
        raise ValueError("labels.mode must be 'single' or 'multi'")

    split_file = data_cfg.get("split_file")
    if test_csv:
        validation_ratio = float(data_cfg.get("validation_ratio", 0.1))
        if not 0 < validation_ratio < 1:
            raise ValueError("data.validation_ratio must be between 0 and 1.")
        pool = frame.loc[frame["split"] == "train"]
        strata = pool["label"]
        if mode == "multi":
            counts = Counter(token for group in pool["label_tokens"] for token in group)
            primary = pool["label_tokens"].map(lambda group: min(group, key=lambda token: (-counts[token], token)))
            stratum_sizes = primary.value_counts()
            # Pool very rare strata to keep the split feasible and reproducible.
            strata = primary.where(primary.map(stratum_sizes) >= 2 / min(validation_ratio, 1 - validation_ratio), "")
        try:
            _, validation = train_test_split(pool, test_size=validation_ratio, random_state=seed, stratify=strata)
        except ValueError:
            _, validation = train_test_split(pool, test_size=validation_ratio, random_state=seed)
        frame.loc[validation.index, "split"] = "val"
    elif split_file:
        split_frame = pd.read_csv(split_file)
        split_id_col = data_cfg.get("split_id_column", id_col)
        split_col = data_cfg.get("split_file_column", data_cfg.get("split_column", "split"))
        missing = [col for col in (split_id_col, split_col) if col not in split_frame]
        if missing:
            raise ValueError(f"Split file {split_file!r} is missing columns: {missing}")
        split_by_id = dict(zip(split_frame[split_id_col].astype(str), split_frame[split_col].astype(str).str.lower()))
        frame["split"] = frame["utt_id"].map(split_by_id)
        frame = frame[frame["split"].isin(["train", "val", "validation", "dev", "test"])].copy()
        frame["split"] = frame["split"].replace({"validation": "val", "dev": "val"})
        if frame.empty:
            raise ValueError("No labeled samples matched the official split file IDs")
    elif data_cfg.get("split_column") in frame.columns:
        split_names = frame[data_cfg["split_column"]].astype(str).str.lower()
        frame["split"] = split_names.replace({"validation": "val", "dev": "val"})
        frame = frame[frame["split"].isin(["train", "val", "test"])].copy()
    else:
        ratios = [float(value) for value in data_cfg.get("split_ratios", [0.8, 0.1, 0.1])]
        if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6 or min(ratios) <= 0:
            raise ValueError("data.split_ratios must be three positive values summing to 1.0")
        try:
            train_val, test = train_test_split(frame, test_size=ratios[2], random_state=seed, stratify=frame["label"])
            val_fraction = ratios[1] / (ratios[0] + ratios[1])
            train, val = train_test_split(train_val, test_size=val_fraction, random_state=seed, stratify=train_val["label"])
        except ValueError as exc:
            print(f"Warning: seeded random split used because stratification was not possible: {exc}")
            train_val, test = train_test_split(frame, test_size=ratios[2], random_state=seed, shuffle=True)
            val_fraction = ratios[1] / (ratios[0] + ratios[1])
            train, val = train_test_split(train_val, test_size=val_fraction, random_state=seed, shuffle=True)
        frame.loc[train.index, "split"] = "train"
        frame.loc[val.index, "split"] = "val"
        frame.loc[test.index, "split"] = "test"

    if mode == "multi":
        counts = Counter(token for group in frame.loc[frame["split"] == "train", "label_tokens"] for token in group)
        min_train_support = int(label_cfg.get("min_train_support", 0))
        if min_train_support > 0:
            classes = sorted(token for token, count in counts.items() if count >= min_train_support)
        else:
            top_k = int(label_cfg.get("top_k", 8))
            if top_k < 2:
                raise ValueError("labels.top_k must be at least 2.")
            classes = sorted(counts, key=lambda token: (-counts[token], token))[:top_k]
        if len(classes) < 2:
            raise ValueError("Training labels must contain at least two classes under the configured vocabulary policy.")
        class_to_id = {name: index for index, name in enumerate(classes)}
        # Keep the full annotated test set and record which labels fall outside the training vocabulary.
        frame["label_id"] = frame["label_tokens"].map(lambda values: [class_to_id[value] for value in values if value in class_to_id])
        frame["label"] = frame["label_tokens"].map(lambda values: ",".join(value for value in values if value in class_to_id))
        # Rows without any in-vocabulary target cannot provide a supervised signal.
        # Keep them in the held-out test set for detailed predictions and coverage reporting.
        frame = frame[
            frame["split"].eq("test") | frame["label_id"].map(bool)
        ].copy()

    frame = frame.reset_index(drop=True)
    frame.attrs["label_names"] = classes
    counts = {name: int((frame["split"] == name).sum()) for name in ["train", "val", "test"]}
    if any(count == 0 for count in counts.values()):
        raise ValueError(f"One or more data splits are empty: {counts}")
    return frame, {name: frame.loc[frame["split"] == name, "utt_id"].tolist() for name in counts}


def save_splits(frame: pd.DataFrame, output_path: str | Path) -> None:
    columns = ["utt_id", "split", "label", "audio_path", "gt_caption"]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    frame[columns].to_csv(output_path, index=False)


def _target_for_row(row: pd.Series, mode: str, num_classes: int) -> int | torch.Tensor:
    if mode == "single":
        return int(row["label_id"])
    target = torch.zeros(num_classes, dtype=torch.float32)
    target[list(row["label_id"])] = 1.0
    return target


class MERCaptionDataset(Dataset):
    """Waveform dataset used once to materialize frozen frame embeddings."""

    def __init__(self, frame: pd.DataFrame, split: str, config: dict[str, Any]):
        self.frame = frame[frame["split"] == split].reset_index(drop=True)
        self.sample_rate = int(config["data"].get("sample_rate", 16000))
        self.max_samples = int(float(config["data"].get("max_duration_sec", 10.0)) * self.sample_rate)
        self.mode = config["labels"].get("mode", "single")
        self.class_names = list(frame.attrs.get("label_names", config["labels"].get("standard_classes", [])))
        self.num_classes = len(self.class_names)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        path = str(row["audio_path"])
        if not Path(path).is_file():
            raise FileNotFoundError(f"Audio file for utt_id={row['utt_id']!r} does not exist: {path}")
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        waveform = audio.mean(axis=1)
        if sample_rate != self.sample_rate:
            divisor = gcd(int(sample_rate), self.sample_rate)
            waveform = resample_poly(waveform, self.sample_rate // divisor, int(sample_rate) // divisor).astype(np.float32)
        waveform = waveform[: self.max_samples]
        if waveform.size == 0:
            raise ValueError(f"Audio file is empty after preprocessing: {path}")
        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(waveform)),
            "num_samples": int(waveform.size),
            "label": _target_for_row(row, self.mode, self.num_classes),
            "utt_id": str(row["utt_id"]),
            "audio_path": path,
            "gt_caption": str(row.get("gt_caption", "")),
        }


def collate_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    max_samples = max(item["num_samples"] for item in items)
    waveforms = torch.zeros(len(items), max_samples, dtype=torch.float32)  # [B,S]
    sample_lengths = torch.tensor([item["num_samples"] for item in items], dtype=torch.long)  # [B]
    for index, item in enumerate(items):
        waveforms[index, :item["num_samples"]] = item["waveform"]
    labels = (
        torch.stack([item["label"] for item in items]).float()
        if isinstance(items[0]["label"], torch.Tensor)
        else torch.tensor([item["label"] for item in items], dtype=torch.long)
    )
    return {
        "waveform": waveforms,
        "sample_lengths": sample_lengths,
        "labels": labels,
        "utt_id": [item["utt_id"] for item in items],
        "audio_path": [item["audio_path"] for item in items],
        "gt_caption": [item["gt_caption"] for item in items],
    }


def feature_cache_name(utt_id: str) -> str:
    digest = hashlib.sha1(utt_id.encode("utf-8")).hexdigest()
    return f"{digest}.pt"


class CachedFeatureDataset(Dataset):
    def __init__(self, base_dataset: MERCaptionDataset, cache_dir: str | Path):
        self.base_dataset = base_dataset
        self.cache_dir = Path(cache_dir)
        self.class_names = base_dataset.class_names
        self.mode = base_dataset.mode
        self.frame = base_dataset.frame

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.base_dataset.frame.iloc[index]
        cache_path = self.cache_dir / feature_cache_name(str(row["utt_id"]))
        if not cache_path.is_file():
            raise FileNotFoundError(f"Cached emotion2vec frame features are missing: {cache_path}")
        hidden = torch.load(cache_path, map_location="cpu", weights_only=True).float()
        if hidden.ndim != 2:
            raise ValueError(f"Expected cached feature [T,D], got {tuple(hidden.shape)} at {cache_path}")
        return {
            "features": hidden,
            "label": _target_for_row(row, self.mode, self.base_dataset.num_classes),
            "utt_id": str(row["utt_id"]),
            "audio_path": str(row["audio_path"]),
            "gt_caption": str(row.get("gt_caption", "")),
        }


def collate_features(items: list[dict[str, Any]]) -> dict[str, Any]:
    max_frames = max(item["features"].shape[0] for item in items)
    feature_dim = items[0]["features"].shape[1]
    features = torch.zeros(len(items), max_frames, feature_dim, dtype=torch.float32)  # [B,T,D]
    padding_mask = torch.ones(len(items), max_frames, dtype=torch.bool)  # [B,T]
    for index, item in enumerate(items):
        frame_count = item["features"].shape[0]
        features[index, :frame_count] = item["features"]
        padding_mask[index, :frame_count] = False
    labels = (
        torch.stack([item["label"] for item in items]).float()
        if isinstance(items[0]["label"], torch.Tensor)
        else torch.tensor([item["label"] for item in items], dtype=torch.long)
    )
    return {
        "features": features,
        "padding_mask": padding_mask,
        "labels": labels,
        "utt_id": [item["utt_id"] for item in items],
        "audio_path": [item["audio_path"] for item in items],
        "gt_caption": [item["gt_caption"] for item in items],
    }


def class_weights(dataset: MERCaptionDataset, num_classes: int) -> torch.Tensor:
    if dataset.mode == "multi":
        positive_counts = np.zeros(num_classes, dtype=np.float32)
        for label_ids in dataset.frame["label_id"]:
            positive_counts[label_ids] += 1.0
        negative_counts = np.maximum(0, len(dataset) - positive_counts)
        weights = np.sqrt(negative_counts / np.maximum(positive_counts, 1.0))
        return torch.tensor(np.clip(weights, 1.0, 10.0), dtype=torch.float32)
    counts = np.bincount(dataset.frame["label_id"].to_numpy(), minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)
