"""Frozen frame-level emotion2vec encoder and interpretable SER head."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class Emotion2VecEncoder(nn.Module):
    """FunASR wrapper that extracts 50 Hz frame embeddings without gradients."""

    def __init__(self, config: dict[str, Any], device: torch.device | None = None):
        super().__init__()
        model_cfg = config["model"]
        self.output_dim = int(model_cfg.get("embedding_dim", 768))
        self.frame_rate_hz = float(model_cfg.get("frame_rate_hz", 50.0))
        self.model_name = str(model_cfg.get("local_path") or model_cfg.get("model_name", "iic/emotion2vec_base"))
        object.__setattr__(self, "backend_model", None)

        if model_cfg.get("backend", "funasr") != "funasr":
            raise ValueError("This baseline expects model.backend='funasr' to use real emotion2vec weights.")
        if not bool(model_cfg.get("freeze_backbone", True)) or int(model_cfg.get("unfreeze_last_n", 0)) > 0:
            raise ValueError(
                "The FunASR generate() extraction interface is inference-only. Keep freeze_backbone=true "
                "and unfreeze_last_n=0 for this executable baseline."
            )

        try:
            from funasr import AutoModel  # type: ignore

            selected_device = str(device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
            hub = model_cfg.get("hub", "ms")
            backend_model = AutoModel(
                model=self.model_name,
                hub=hub,
                device=selected_device,
                disable_update=True,
            )
            object.__setattr__(self, "backend_model", backend_model)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load emotion2vec weights from {self.model_name!r}. Install FunASR/ModelScope, "
                "check network access, or set model.local_path to a downloaded model directory."
            ) from exc

    @torch.inference_mode()
    def encode_frames(self, waveform: torch.Tensor, sample_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return hidden [B,T,D] and True-for-padding mask [B,T]."""
        feature_list: list[torch.Tensor] = []
        for index, sample in enumerate(waveform):
            valid_samples = max(1, int(sample_lengths[index].item()))
            audio = sample[:valid_samples].detach().float().cpu().numpy().astype(np.float32, copy=False)
            result = self.backend_model.generate(
                input=audio,
                granularity="frame",
                extract_embedding=True,
                disable_pbar=True,
            )
            item = result[0] if isinstance(result, list) else result
            if isinstance(item, dict):
                raw_features = item.get("feats", item.get("embedding"))
            else:
                raw_features = item
            if raw_features is None:
                raise RuntimeError(
                    "FunASR returned no frame embeddings. Confirm that generate() supports "
                    "granularity='frame' and extract_embedding=True in the installed version."
                )
            feature = torch.as_tensor(raw_features, dtype=torch.float32, device=waveform.device)
            if feature.ndim == 3 and feature.shape[0] == 1:
                feature = feature.squeeze(0)
            if feature.ndim == 1:
                raise RuntimeError("Received utterance-level features, but this baseline requires frame-level [T,D] features.")
            if feature.ndim != 2:
                raise RuntimeError(f"Expected emotion2vec features [T,D], got {tuple(feature.shape)}")
            if feature.shape[-1] != self.output_dim:
                raise RuntimeError(
                    f"Configured model.embedding_dim={self.output_dim}, but emotion2vec returned D={feature.shape[-1]}. "
                    "Set model.embedding_dim to the returned feature dimension."
                )
            feature_list.append(feature)

        max_frames = max(feature.shape[0] for feature in feature_list)
        hidden = waveform.new_zeros((len(feature_list), max_frames, self.output_dim), dtype=torch.float32)  # [B,T,D]
        padding_mask = torch.ones((len(feature_list), max_frames), dtype=torch.bool, device=waveform.device)  # [B,T]
        for index, feature in enumerate(feature_list):
            frame_count = feature.shape[0]
            hidden[index, :frame_count] = feature
            padding_mask[index, :frame_count] = False
        return hidden, padding_mask

    def forward(self, waveform: torch.Tensor, sample_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_frames(waveform, sample_lengths)


class AttentiveStatisticsPooling(nn.Module):
    """Attention pooling with normalized frame weights and weighted statistics."""

    def __init__(self, input_dim: int, attention_hidden: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, attention_hidden),
            nn.Tanh(),
            nn.Linear(attention_hidden, 1),
        )

    def forward(self, hidden: torch.Tensor, padding_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.attention(hidden).squeeze(-1)  # [B,T]
        scores = scores.masked_fill(padding_mask, torch.finfo(scores.dtype).min)
        alpha = torch.softmax(scores, dim=-1).masked_fill(padding_mask, 0.0)  # [B,T]
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mean = torch.sum(alpha.unsqueeze(-1) * hidden, dim=1)  # [B,D]
        variance = torch.sum(alpha.unsqueeze(-1) * (hidden - mean.unsqueeze(1)).pow(2), dim=1)
        pooled = torch.cat([mean, torch.sqrt(variance.clamp_min(1e-8))], dim=-1)  # [B,2D]
        return pooled, alpha


class EmotionClassifier(nn.Module):
    def __init__(self, config: dict[str, Any], num_classes: int, device: torch.device | None = None):
        super().__init__()
        self.encoder = Emotion2VecEncoder(config, device=device)
        self.pooling = AttentiveStatisticsPooling(self.encoder.output_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.encoder.output_dim * 2),
            nn.Dropout(float(config["model"].get("dropout", 0.2))),
            nn.Linear(self.encoder.output_dim * 2, num_classes),
        )

    def forward_features(self, hidden: torch.Tensor, padding_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, frame_weights = self.pooling(hidden, padding_mask)
        return self.classifier(pooled), frame_weights

    def forward(
        self,
        waveform: torch.Tensor,
        sample_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, padding_mask = self.encoder.encode_frames(waveform, sample_lengths)
        return self.forward_features(hidden, padding_mask)


Classifier = EmotionClassifier
