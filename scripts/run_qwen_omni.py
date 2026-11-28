"""Zero-shot evaluation of Qwen2.5-Omni-7B on the 120 CREMA-D audio clips.

Uses the exact unified prompt and output schema specified in 任务书.md:
sample_id, model_name, pred_emotion, true_emotion, evidence, confidence, valid, latency, raw_output
(Note: true_emotion is NEVER passed into model inference; it is attached from reference.csv
only after model generation completes for output record alignment.)
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from prompts import PROMPT_VARIANTS, parse_model_json

QWEN_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=str,
        default="/mnt/vos-6d37s2q0/users/zqy/models/Qwen2.5-Omni-7B",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "cremad_eval_120_balanced",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "predictions",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=tuple(PROMPT_VARIANTS.keys()),
        default="baseline",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    active_prompt = PROMPT_VARIANTS[args.prompt_variant]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "qwen2.5_omni_7b.jsonl"
    csv_path = args.output_dir / "qwen2.5_omni_7b.csv"
    meta_path = args.output_dir / "qwen2.5_omni_7b_meta.json"

    with (args.data_dir / "inference.jsonl").open("r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    # Load reference labels ONLY for post-inference output logging (never passed to model)
    with (args.data_dir / "reference.csv").open("r", encoding="utf-8") as f:
        true_emotion_map = {row["sample_id"]: row["emotion"] for row in csv.DictReader(f)}

    print(f"Loaded {len(items)} inference items from {args.data_dir / 'inference.jsonl'}")

    t_load0 = time.perf_counter()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.disable_talker()
    model.eval()
    load_seconds = time.perf_counter() - t_load0
    print(f"Loaded Qwen2.5-Omni-7B in {load_seconds:.2f}s on {torch.cuda.get_device_name(0)}")

    # Warmup on synthetic sine wave (never touching evaluation clips)
    sr = 16000
    warm_audio = (0.05 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav") as wf:
        sf.write(wf.name, warm_audio, sr)
        wconv = [
            {"role": "system", "content": [{"type": "text", "text": QWEN_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "audio", "audio": wf.name}, {"type": "text", "text": "Say OK."}]},
        ]
        wtext = processor.apply_chat_template(wconv, add_generation_prompt=True, tokenize=False)
        waudios, wimages, wvideos = process_mm_info(wconv, use_audio_in_video=False)
        winputs = processor(
            text=wtext, audio=waudios, images=wimages, videos=wvideos,
            return_tensors="pt", padding=True, use_audio_in_video=False,
        ).to(model.device).to(model.dtype)
        with torch.inference_mode():
            _ = model.generate(**winputs, use_audio_in_video=False, return_audio=False, do_sample=False, max_new_tokens=16)
        torch.cuda.synchronize()

    records = []
    UNIFIED_ZERO_SHOT_PROMPT = active_prompt
    for idx, item in enumerate(items, 1):
        sample_id = item["sample_id"]
        rel_audio = item["audio_path"]
        abs_audio = str((args.data_dir / rel_audio).resolve())

        conv = [
            {"role": "system", "content": [{"type": "text", "text": QWEN_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": abs_audio},
                    {"type": "text", "text": UNIFIED_ZERO_SHOT_PROMPT},
                ],
            },
        ]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_output = ""
        infer_error = ""
        try:
            text_prompt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(conv, use_audio_in_video=False)
            inputs = processor(
                text=text_prompt,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    use_audio_in_video=False,
                    return_audio=False,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                )
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = out_ids[:, inputs.input_ids.shape[1] :]
            raw_output = processor.batch_decode(
                gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
        except Exception as exc:
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            infer_error = f"{type(exc).__name__}: {exc}"

        parsed = parse_model_json(raw_output)
        if infer_error:
            parsed["valid"] = False
            parsed["error_type"] = "runtime_exception"
            parsed["error_detail"] = infer_error
            parsed["pred_emotion"] = "INVALID"

        rec = {
            "sample_id": sample_id,
            "model_name": "Qwen2.5-Omni-7B",
            "pred_emotion": parsed["pred_emotion"],
            "true_emotion": true_emotion_map[sample_id],
            "evidence": parsed["evidence"],
            "confidence": parsed["confidence"],
            "valid": parsed["valid"],
            "latency": round(latency_ms, 2),
            "raw_output": raw_output,
            "strict_no_fence_json": parsed["strict_no_fence_json"],
            "error_type": parsed["error_type"],
            "error_detail": parsed["error_detail"],
        }
        records.append(rec)
        if idx % 10 == 0 or idx == 1 or idx == len(items):
            print(
                f"[{idx:3d}/{len(items)}] {sample_id} | pred={rec['pred_emotion']:8s} "
                f"(true={rec['true_emotion']:7s}) | valid={rec['valid']} | {rec['latency']:.1f}ms | {rec['evidence'][:55]}"
            )

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fieldnames = list(records[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    latencies = [r["latency"] for r in records]
    valid_cnt = sum(1 for r in records if r["valid"])
    strict_cnt = sum(1 for r in records if r["strict_no_fence_json"])
    acc = sum(1 for r in records if r["pred_emotion"] == r["true_emotion"]) / len(records)
    meta = {
        "model_name": "Qwen2.5-Omni-7B",
        "model_path": args.model_path,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "return_audio": False},
        "system_prompt": QWEN_SYSTEM_PROMPT,
        "user_prompt": UNIFIED_ZERO_SHOT_PROMPT,
        "num_samples": len(records),
        "accuracy": round(acc, 4),
        "valid_json_count": valid_cnt,
        "valid_json_rate": round(valid_cnt / len(records), 4),
        "strict_no_fence_json_count": strict_cnt,
        "strict_no_fence_json_rate": round(strict_cnt / len(records), 4),
        "latency_mean_ms": round(float(np.mean(latencies)), 2),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "model_load_seconds": round(load_seconds, 2),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", jsonl_path, csv_path, meta_path)
    print("Summary:", json.dumps({k: v for k, v in meta.items() if "prompt" not in k}, ensure_ascii=False))


if __name__ == "__main__":
    main()
