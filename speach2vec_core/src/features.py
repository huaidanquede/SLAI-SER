"""One-pass emotion2vec feature extraction and reusable on-disk frame cache."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.dataset import MERCaptionDataset, collate_batch, feature_cache_name


def cache_directory(config: dict) -> Path:
    model = config["model"]
    identity = str(model.get("local_path") or model.get("model_name", "iic/emotion2vec_base"))
    key = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:12]
    root = config["train"].get(
        "feature_cache_dir",
        os.environ.get("SER_FEATURE_CACHE_DIR", Path(config["train"]["output_dir"]) / "feature_cache"),
    )
    cache_path = Path(root)
    if cache_path.name != key:
        cache_path = cache_path / key
    return cache_path


def ensure_feature_cache(
    encoder,
    datasets: list[MERCaptionDataset],
    cache_dir: str | Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> None:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_path / "metadata.json"
    metadata = {
        "model": encoder.model_name,
        "embedding_dim": encoder.output_dim,
        "frame_rate_hz": encoder.frame_rate_hz,
        "sample_rate": datasets[0].sample_rate,
        "max_duration_sec": datasets[0].max_samples / datasets[0].sample_rate,
    }
    if metadata_path.exists():
        saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved_metadata != metadata:
            raise ValueError(f"Feature cache metadata mismatch at {cache_path}. Use a new cache directory or clear this cache.")
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    for dataset in datasets:
        missing = [
            index for index, utt_id in enumerate(dataset.frame["utt_id"].astype(str))
            if not (cache_path / feature_cache_name(utt_id)).is_file()
        ]
        if not missing:
            continue
        loader = DataLoader(
            Subset(dataset, missing),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_batch,
        )
        encoder.eval()
        for batch in tqdm(loader, desc=f"Extracting {len(missing)} frame sequences"):
            waveform = batch["waveform"].to(device)
            sample_lengths = batch["sample_lengths"].to(device)
            hidden, padding_mask = encoder.encode_frames(waveform, sample_lengths)
            for index, utt_id in enumerate(batch["utt_id"]):
                valid = int((~padding_mask[index]).sum().item())
                feature = hidden[index, :valid].detach().cpu().contiguous()
                if feature.numel() == 0:
                    raise ValueError(f"Emotion2vec produced an empty sequence for {utt_id!r}")
                output_path = cache_path / feature_cache_name(utt_id)
                temporary_path = output_path.with_suffix(".tmp")
                torch.save(feature, temporary_path)
                temporary_path.replace(output_path)
