#!/usr/bin/env python3
"""Local HTTP workbench server for human-listening audit & multi-model comparison.

Aligned with 任务书.md (§4.3, §6.1–§6.5):
- Zero external dependencies (Python 3 stdlib only).
- Automatically discovers model prediction files (*.jsonl / *.csv) in results/predictions
  (or results_v2/predictions), ready for both open-weight models and future closed-source API outputs.
- Serves CREMA-D WAV audio with HTTP Range support for smooth seeking.
- Persists human audit scores and audible-cue annotations to <results_dir>/human_audit/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import mimetypes
import os
import re
import socket
import tempfile
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
INTENSITIES = ["Low", "Medium", "High", "Unspecified"]

SENTENCE_TEXTS = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}

PREFERRED_MODEL_ORDER = [
    "Qwen2.5-Omni-7B",
    "MiniCPM-o 2.6",
    "GPT-Audio-1.5",
    "Gemini 3.8 Flash",
]

STEM_TO_DISPLAY_NAME = {
    "qwen2.5_omni_7b": "Qwen2.5-Omni-7B",
    "minicpm_o_2.6": "MiniCPM-o 2.6",
    "gpt_audio_1.5": "GPT-Audio-1.5",
    "gemini_3.8_flash": "Gemini 3.8 Flash",
}


def parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    s = str(val).strip().lower()
    return s in {"1", "true", "yes", "y"}


def parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return None if math.isnan(num) or math.isinf(num) else num
    except (TypeError, ValueError):
        return None


def parse_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def normalize_prediction_record(row: dict[str, Any], fallback_model: str) -> dict[str, Any]:
    """Normalize prediction rows across open-weight and future closed-source formats."""
    sample_id = str(row.get("sample_id") or row.get("id") or "").strip()
    model_name = str(row.get("model_name") or row.get("model") or fallback_model).strip()
    pred_raw = row.get("pred_emotion")
    if pred_raw is None:
        pred_raw = row.get("emotion", "")
    pred_emotion = str(pred_raw or "").strip()

    valid = parse_bool(row.get("valid", pred_emotion in EMOTIONS))
    if not valid and not pred_emotion:
        pred_emotion = "INVALID"

    strict_no_fence = row.get("strict_no_fence_json")
    strict_val = parse_bool(strict_no_fence) if strict_no_fence not in (None, "") else None

    return {
        "sample_id": sample_id,
        "model_name": model_name,
        "pred_emotion": pred_emotion,
        "true_emotion": str(row.get("true_emotion") or "").strip(),
        "evidence": str(row.get("evidence") or "").strip(),
        "confidence": parse_float(row.get("confidence")),
        "valid": valid,
        "latency_ms": parse_float(row.get("latency") if "latency" in row else row.get("latency_ms")),
        "raw_output": str(row.get("raw_output") or ""),
        "strict_no_fence_json": strict_val,
        "error_type": str(row.get("error_type") or "").strip(),
        "error_detail": str(row.get("error_detail") or "").strip(),
        "cost_usd": parse_float(row.get("cost_usd") if "cost_usd" in row else row.get("cost")),
        "total_tokens": parse_int(row.get("total_tokens")),
    }


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_predictions_dir(pred_dir: Path) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    """Discover *.jsonl / *.csv in pred_dir (preferring .jsonl when both stems exist)."""
    if not pred_dir.exists():
        return [], {}

    by_stem: dict[str, Path] = {}
    for p in sorted(pred_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() == ".jsonl":
            by_stem[p.stem] = p
        elif p.suffix.lower() == ".csv" and p.stem not in by_stem:
            by_stem[p.stem] = p

    model_records: dict[str, dict[str, dict[str, Any]]] = {}
    for stem, file_path in by_stem.items():
        fallback_name = STEM_TO_DISPLAY_NAME.get(stem, stem)
        rows: list[dict[str, Any]] = []
        if file_path.suffix.lower() == ".jsonl":
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        else:
            rows = load_csv_rows(file_path)

        if not rows:
            continue

        detected_name = str(rows[0].get("model_name") or rows[0].get("model") or fallback_name).strip()
        per_sample: dict[str, dict[str, Any]] = {}
        for row in rows:
            norm = normalize_prediction_record(row, detected_name)
            if norm["sample_id"]:
                per_sample[norm["sample_id"]] = norm
        model_records[detected_name] = per_sample

    def sort_key(name: str) -> tuple[int, str]:
        if name in PREFERRED_MODEL_ORDER:
            return (PREFERRED_MODEL_ORDER.index(name), name)
        return (len(PREFERRED_MODEL_ORDER), name)

    models = sorted(model_records.keys(), key=sort_key)
    return models, model_records


def compute_classification_metrics(
    samples: list[dict[str, Any]],
    models: list[str],
    preds_by_model: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Compute overall & intensity metrics aligned with 任务书.md §6.1–§6.3."""
    summary: list[dict[str, Any]] = []
    for model in models:
        pmap = preds_by_model.get(model, {})
        n_total = len(samples)
        correct = 0
        valid_count = 0
        strict_json_count = 0
        latencies: list[float] = []
        confs_ok: list[float] = []
        confs_err: list[float] = []
        total_cost = 0.0
        has_cost = False
        unique_evidences: set[str] = set()

        tp = {e: 0 for e in EMOTIONS}
        fp = {e: 0 for e in EMOTIONS}
        fn = {e: 0 for e in EMOTIONS}
        intensity_stats = {i: {"n": 0, "correct": 0} for i in INTENSITIES}
        intensity_non_neutral = {i: {"n": 0, "correct": 0} for i in INTENSITIES}

        for s in samples:
            sid = s["sample_id"]
            true_emo = s["emotion"]
            intensity = s["intensity"]
            rec = pmap.get(sid)
            if not rec:
                fn[true_emo] += 1
                intensity_stats[intensity]["n"] += 1
                if true_emo != "neutral":
                    intensity_non_neutral[intensity]["n"] += 1
                continue

            pred = rec["pred_emotion"]
            is_valid = bool(rec["valid"]) and pred in EMOTIONS
            is_correct = is_valid and (pred == true_emo)
            if is_valid:
                valid_count += 1
            if rec.get("strict_no_fence_json") is True:
                strict_json_count += 1
            if is_correct:
                correct += 1
                tp[true_emo] += 1
            else:
                fn[true_emo] += 1
                if pred in fp:
                    fp[pred] += 1

            if rec["latency_ms"] is not None:
                latencies.append(rec["latency_ms"])
            if rec["confidence"] is not None:
                (confs_ok if is_correct else confs_err).append(rec["confidence"])
            if rec["cost_usd"] is not None:
                total_cost += rec["cost_usd"]
                has_cost = True
            if rec["evidence"]:
                unique_evidences.add(rec["evidence"].strip().lower())

            intensity_stats[intensity]["n"] += 1
            if is_correct:
                intensity_stats[intensity]["correct"] += 1
            if true_emo != "neutral":
                intensity_non_neutral[intensity]["n"] += 1
                if is_correct:
                    intensity_non_neutral[intensity]["correct"] += 1

        f1_list = []
        per_emotion = {}
        for emo in EMOTIONS:
            p = tp[emo] / (tp[emo] + fp[emo]) if (tp[emo] + fp[emo]) > 0 else 0.0
            r = tp[emo] / (tp[emo] + fn[emo]) if (tp[emo] + fn[emo]) > 0 else 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            f1_list.append(f1)
            per_emotion[emo] = {
                "precision": round(p * 100, 2),
                "recall": round(r * 100, 2),
                "f1": round(f1 * 100, 2),
            }

        lat_sorted = sorted(latencies)
        mean_lat = sum(lat_sorted) / len(lat_sorted) if lat_sorted else None
        p95_lat = (
            lat_sorted[min(len(lat_sorted) - 1, math.ceil(0.95 * len(lat_sorted)) - 1)]
            if lat_sorted
            else None
        )

        summary.append(
            {
                "model": model,
                "num_samples": n_total,
                "num_predicted": len(pmap),
                "accuracy_pct": round(correct / n_total * 100, 2) if n_total else 0.0,
                "macro_f1_pct": round(sum(f1_list) / len(EMOTIONS) * 100, 2),
                "valid_rate_pct": round(valid_count / n_total * 100, 2) if n_total else 0.0,
                "valid_count": valid_count,
                "invalid_count": n_total - valid_count,
                "strict_json_rate_pct": round(strict_json_count / n_total * 100, 2) if n_total else 0.0,
                "latency_mean_ms": round(mean_lat, 1) if mean_lat is not None else None,
                "latency_p95_ms": round(p95_lat, 1) if p95_lat is not None else None,
                "mean_conf_correct": round(sum(confs_ok) / len(confs_ok), 3) if confs_ok else None,
                "mean_conf_wrong": round(sum(confs_err) / len(confs_err), 3) if confs_err else None,
                "unique_evidence_count": len(unique_evidences),
                "total_cost_usd": round(total_cost, 4) if has_cost else None,
                "per_emotion": per_emotion,
                "intensity_accuracy": {
                    k: round(v["correct"] / v["n"] * 100, 2) if v["n"] else None
                    for k, v in intensity_stats.items()
                },
                "intensity_non_neutral_accuracy": {
                    k: round(v["correct"] / v["n"] * 100, 2) if v["n"] else None
                    for k, v in intensity_non_neutral.items()
                },
            }
        )
    return summary


class WorkbenchStore:
    """Manages dataset loading, run selection, and atomic human-audit persistence."""

    def __init__(self, root: Path, default_run: str = "results") -> None:
        self.root = root
        self.data_dir = root / "data" / "cremad_eval_120_balanced"
        self.default_run = default_run

    def list_runs(self) -> list[str]:
        runs: list[str] = []
        for candidate in ["results", "results_v2"]:
            p = self.root / candidate
            if (p / "predictions").exists():
                runs.append(candidate)
        for p in sorted(self.root.iterdir()):
            if p.is_dir() and p.name.startswith("results") and p.name not in runs:
                if (p / "predictions").exists():
                    runs.append(p.name)
        return runs or [self.default_run]

    def resolve_run_dir(self, run_name: str | None) -> Path:
        available = self.list_runs()
        target = run_name if run_name in available else (self.default_run if self.default_run in available else available[0])
        return self.root / target

    def load_base_dataset(self) -> tuple[list[dict[str, Any]], set[str], dict[str, str]]:
        ref_rows = load_csv_rows(self.data_dir / "reference.csv")
        audit_ids = {r["sample_id"] for r in load_csv_rows(self.data_dir / "evidence_audit_24.csv")}
        group_map = {r["sample_id"]: r["group_id"] for r in load_csv_rows(self.data_dir / "same_sentence_groups.csv")}

        # Acoustic features (prefer results/tables/acoustic_features_120.csv)
        ac_path = self.root / "results" / "tables" / "acoustic_features_120.csv"
        ac_by_id = {r["sample_id"]: r for r in load_csv_rows(ac_path)}

        samples: list[dict[str, Any]] = []
        for r in ref_rows:
            sid = r["sample_id"]
            ac = ac_by_id.get(sid, {})
            f0_mean = parse_float(ac.get("f0_mean_hz"))
            voiced_ratio = parse_float(ac.get("voiced_ratio"))
            f0_unreliable = (f0_mean == 0.0) or (voiced_ratio is not None and voiced_ratio < 0.15)
            samples.append(
                {
                    "sample_id": sid,
                    "audio_url": f"/audio/{Path(r['audio_path']).name}",
                    "original_filename": r["original_filename"],
                    "emotion": r["emotion"],
                    "intensity": r["intensity"],
                    "sex": r["sex"],
                    "actor_id": r["actor_id"],
                    "sentence_id": r["sentence_id"],
                    "sentence_text": ac.get("sentence_text") or SENTENCE_TEXTS.get(r["sentence_id"], ""),
                    "duration_seconds": parse_float(r["duration_seconds"]),
                    "group_id": group_map.get(sid) or r.get("group_id") or "",
                    "in_audit_24": sid in audit_ids,
                    "acoustics": {
                        "speech_span_s": parse_float(ac.get("speech_span_s")),
                        "rms_mean_db": parse_float(ac.get("rms_mean_db")),
                        "rms_peak_db": parse_float(ac.get("rms_peak_db")),
                        "dyn_range_db": parse_float(ac.get("dyn_range_db")),
                        "rms_mean_db_sex_z": parse_float(ac.get("rms_mean_db_sex_z")),
                        "f0_mean_hz": f0_mean,
                        "f0_mean_hz_sex_z": parse_float(ac.get("f0_mean_hz_sex_z")),
                        "f0_range_semitones": parse_float(ac.get("f0_range_semitones")),
                        "f0_slope_hz": parse_float(ac.get("f0_slope_hz")),
                        "f0_jitter_pct": parse_float(ac.get("f0_jitter_pct")),
                        "voiced_ratio": voiced_ratio,
                        "syllable_rate_hz": parse_float(ac.get("syllable_rate_hz")),
                        "syllable_rate_hz_sex_z": parse_float(ac.get("syllable_rate_hz_sex_z")),
                        "pause_count": parse_int(ac.get("pause_count")),
                        "pause_total_s": parse_float(ac.get("pause_total_s")),
                        "spec_centroid_hz": parse_float(ac.get("spec_centroid_hz")),
                        "f0_unreliable": f0_unreliable,
                    },
                }
            )
        return samples, audit_ids, group_map

    def load_reference_audit(self, run_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
        """Load pre-existing scored table (if present) purely as an optional reference hint."""
        ref_scored: dict[str, dict[str, dict[str, Any]]] = {}
        scored_path = run_dir / "tables" / "evidence_audit_24_scored.csv"
        for row in load_csv_rows(scored_path):
            sid = row.get("sample_id", "")
            model = row.get("model", "")
            if not sid or not model:
                continue
            ref_scored.setdefault(sid, {})[model] = {
                "score": parse_int(row.get("evidence_score")),
                "rationale": row.get("audit_rationale", ""),
            }
        return ref_scored

    def audit_json_path(self, run_dir: Path) -> Path:
        return run_dir / "human_audit" / "human_audit_scores.json"

    def load_human_audit(self, run_dir: Path) -> dict[str, Any]:
        p = self.audit_json_path(run_dir)
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            data.setdefault("scores", {})
            data.setdefault("clip_notes", {})
            return data
        return {
            "version": 1,
            "run": run_dir.name,
            "updated_at": None,
            "scores": {},
            "clip_notes": {},
        }

    def save_human_audit(self, run_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        audit_dir = run_dir / "human_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        now_iso = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        clean = {
            "version": 1,
            "run": run_dir.name,
            "updated_at": now_iso,
            "scores": payload.get("scores", {}),
            "clip_notes": payload.get("clip_notes", {}),
        }
        target = self.audit_json_path(run_dir)
        fd, tmp_name = tempfile.mkstemp(prefix=".audit_", suffix=".json", dir=str(audit_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(clean, f, ensure_ascii=False, indent=2)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)

        self.write_export_csvs(run_dir, clean)
        return clean

    def build_export_rows(self, run_dir: Path, audit_data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        samples, _, _ = self.load_base_dataset()
        models, preds_by_model = load_predictions_dir(run_dir / "predictions")
        sample_by_id = {s["sample_id"]: s for s in samples}
        scores = audit_data.get("scores", {})
        clip_notes = audit_data.get("clip_notes", {})

        # Include all audit_24 clips plus any other clips that have human scores/notes
        target_ids = [s["sample_id"] for s in samples if s["in_audit_24"]]
        extra_ids = [
            s["sample_id"]
            for s in samples
            if not s["in_audit_24"] and (s["sample_id"] in scores or s["sample_id"] in clip_notes)
        ]
        ordered_ids = target_ids + extra_ids

        detail_rows: list[dict[str, Any]] = []
        per_model_buckets: dict[str, list[dict[str, Any]]] = {m: [] for m in models}

        for sid in ordered_ids:
            s = sample_by_id.get(sid)
            if not s:
                continue
            cn = clip_notes.get(sid, {})
            for model in models:
                rec = preds_by_model.get(model, {}).get(sid, {})
                sc_entry = scores.get(sid, {}).get(model, {})
                sc_val = sc_entry.get("score")
                pred = rec.get("pred_emotion", "")
                valid = bool(rec.get("valid", False)) and pred in EMOTIONS
                pred_correct = valid and (pred == s["emotion"])

                row = {
                    "sample_id": sid,
                    "in_audit_24": s["in_audit_24"],
                    "true_emotion": s["emotion"],
                    "intensity": s["intensity"],
                    "sex": s["sex"],
                    "sentence_id": s["sentence_id"],
                    "sentence_text": s["sentence_text"],
                    "group_id": s["group_id"],
                    "model": model,
                    "pred_emotion": pred,
                    "valid_json": valid,
                    "pred_correct": pred_correct,
                    "confidence": rec.get("confidence", ""),
                    "evidence": rec.get("evidence", ""),
                    "human_evidence_score": "" if sc_val is None else sc_val,
                    "issue_tags": "; ".join(sc_entry.get("tags", [])),
                    "human_rationale": sc_entry.get("rationale", ""),
                    "human_heard_cues": "; ".join(cn.get("heard_cues", [])),
                    "human_blind_emotion": cn.get("heard_emotion", ""),
                    "featured_case_6_3": bool(cn.get("is_featured_case", False)),
                    "clip_comment": cn.get("clip_comment", ""),
                    "updated_at": sc_entry.get("updated_at", ""),
                }
                detail_rows.append(row)
                if sc_val in (0, 1, 2):
                    per_model_buckets[model].append(row)

        summary_rows: list[dict[str, Any]] = []
        for model in models:
            scored_list = per_model_buckets[model]
            n = len(scored_list)
            c0 = sum(1 for r in scored_list if r["human_evidence_score"] == 0)
            c1 = sum(1 for r in scored_list if r["human_evidence_score"] == 1)
            c2 = sum(1 for r in scored_list if r["human_evidence_score"] == 2)
            mean_score = round((c1 + 2 * c2) / n, 4) if n else ""
            correct_list = [r for r in scored_list if r["pred_correct"]]
            correct_low = sum(1 for r in correct_list if r["human_evidence_score"] <= 1)
            wrong_high = sum(1 for r in scored_list if (not r["pred_correct"]) and r["human_evidence_score"] == 2)
            summary_rows.append(
                {
                    "model": model,
                    "audited_clips": n,
                    "score_0_count": c0,
                    "score_1_count": c1,
                    "score_2_count": c2,
                    "score_0_rate": round(c0 / n, 4) if n else "",
                    "score_1_rate": round(c1 / n, 4) if n else "",
                    "score_2_rate": round(c2 / n, 4) if n else "",
                    "mean_score_out_of_2": mean_score,
                    "correct_preds_in_audited": len(correct_list),
                    "correct_pred_but_score_le_1": correct_low,
                    "wrong_or_invalid_pred_but_score_2": wrong_high,
                }
            )
        return detail_rows, summary_rows

    def write_export_csvs(self, run_dir: Path, audit_data: dict[str, Any]) -> None:
        audit_dir = run_dir / "human_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        detail_rows, summary_rows = self.build_export_rows(run_dir, audit_data)

        if detail_rows:
            detail_path = audit_dir / "human_audit_scored.csv"
            with detail_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
                writer.writeheader()
                writer.writerows(detail_rows)

        if summary_rows:
            sum_path = audit_dir / "human_audit_summary.csv"
            with sum_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)

    def get_bundle(self, run_name: str | None) -> dict[str, Any]:
        run_dir = self.resolve_run_dir(run_name)
        samples, _, _ = self.load_base_dataset()
        models, preds_by_model = load_predictions_dir(run_dir / "predictions")
        metrics = compute_classification_metrics(samples, models, preds_by_model)
        human_audit = self.load_human_audit(run_dir)
        ref_audit = self.load_reference_audit(run_dir)
        return {
            "runs": self.list_runs(),
            "current_run": run_dir.name,
            "emotions": EMOTIONS,
            "intensities": INTENSITIES,
            "models": models,
            "metrics": metrics,
            "samples": samples,
            "predictions": preds_by_model,
            "human_audit": human_audit,
            "reference_audit": ref_audit,
        }


def make_handler(store: WorkbenchStore, static_dir: Path):
    class AuditHandler(BaseHTTPRequestHandler):
        server_version = "CREMAD-AuditWorkbench/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean; only log errors or startup info.
            return

        def send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_text_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            ctype, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_audio_file(self, filename: str) -> None:
            safe_name = Path(filename).name
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.wav", safe_name):
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid audio filename")
                return
            wav_path = store.data_dir / "audio" / safe_name
            if not wav_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "Audio not found")
                return

            file_size = wav_path.stat().st_size
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", range_header)
                if m:
                    start = int(m.group(1)) if m.group(1) else 0
                    end = int(m.group(2)) if m.group(2) else file_size - 1
                    end = min(end, file_size - 1)
                    if start > end or start >= file_size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.end_headers()
                        return
                    length = end - start + 1
                    with wav_path.open("rb") as f:
                        f.seek(start)
                        chunk = f.read(length)
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

            data = wav_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            run_name = qs.get("run", [None])[0]

            if path == "/api/bundle":
                self.send_json(store.get_bundle(run_name))
                return

            if path == "/api/export/csv":
                run_dir = store.resolve_run_dir(run_name)
                audit_data = store.load_human_audit(run_dir)
                detail_rows, _ = store.build_export_rows(run_dir, audit_data)
                buf = io.StringIO()
                if detail_rows:
                    writer = csv.DictWriter(buf, fieldnames=list(detail_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(detail_rows)
                payload = buf.getvalue().encode("utf-8-sig")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="human_audit_{run_dir.name}.csv"',
                )
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if path == "/api/export/json":
                run_dir = store.resolve_run_dir(run_name)
                audit_data = store.load_human_audit(run_dir)
                payload = json.dumps(audit_data, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="human_audit_{run_dir.name}.json"',
                )
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if path.startswith("/audio/"):
                self.send_audio_file(path[len("/audio/") :])
                return

            if path == "/" or path == "/index.html":
                self.send_text_file(static_dir / "index.html")
                return

            rel = path.lstrip("/")
            candidate = (static_dir / rel).resolve()
            if static_dir.resolve() in candidate.parents and candidate.is_file():
                self.send_text_file(candidate)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            run_name = qs.get("run", [None])[0]

            if parsed.path != "/api/audit":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            run_dir = store.resolve_run_dir(run_name)
            saved = store.save_human_audit(run_dir, payload)
            self.send_json(
                {
                    "ok": True,
                    "updated_at": saved["updated_at"],
                    "saved_dir": str(run_dir / "human_audit"),
                }
            )

    return AuditHandler


def find_open_port(host: str, preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", preferred_port)) != 0:
            return preferred_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="CREMA-D 人工核听评分与多模型对比前端服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（远程 SSH 转发或局域网访问可设为 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8765, help="服务端口（默认 8765，若占用则自动顺延）")
    parser.add_argument("--run", default="results", help="默认加载的结果目录（如 results 或 results_v2）")
    args = parser.parse_args()

    tools_dir = Path(__file__).resolve().parent
    root_dir = tools_dir.parent
    static_dir = tools_dir / "static"

    store = WorkbenchStore(root=root_dir, default_run=args.run)
    port = find_open_port(args.host, args.port)
    handler_cls = make_handler(store, static_dir)
    server = ThreadingHTTPServer((args.host, port), handler_cls)

    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"CREMA-D 人工核听评分工作台已启动: http://{display_host}:{port}")
    print(f"工作区根目录: {root_dir}")
    print(f"可用评测目录: {', '.join(store.list_runs())}")
    print("按 Ctrl+C 停止服务。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
