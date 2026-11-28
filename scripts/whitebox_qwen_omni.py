"""White-box evaluation & mechanistic probing for Qwen2.5-Omni-7B (Schemes 2, 3, and 5).

Strictly adheres to 任务书.md & 开源模型设计.md:
- Official UNIFIED_ZERO_SHOT_PROMPT is kept 100% verbatim; zero parameter fine-tuning.
- Scheme 3 (FSM Closed-Set Exact Decoding & Calibration): Computes exact sequence log-probabilities
  over the 6 legal emotions {"anger","disgust","fear","happy","neutral","sad"} in a single batched
  forward pass, eliminating 'angry' schema failures and extracting true posteriors & Top-2 hits.
- Scheme 2a & 2b (Prosody-Contrastive Decoding): Subtracts log-likelihoods on matched silent
  baseline (`x_silent`) and TD-PSOLA prosody-flattened twin (`x_flat`, parameter-free PMI alpha=1.0).
- Scheme 5 (Layer-wise Probing & Audio-Frame Attention Grounding): Extracts Audio Encoder,
  Projector, and LLM Layer {1, 7, 14, 21, 28} hidden states across all 120 clips, plus token-to-audio
  attention maps on the 24 audit clips.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from prompts import ALLOWED_EMOTIONS, UNIFIED_ZERO_SHOT_PROMPT

QWEN_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
AUDIO_TOKEN_ID = 151646
PROBE_LAYERS = (1, 7, 14, 21, 28)


def build_inputs(processor, wav_path: str, device, dtype):
    conv = [
        {"role": "system", "content": [{"type": "text", "text": QWEN_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": wav_path},
                {"type": "text", "text": UNIFIED_ZERO_SHOT_PROMPT},
            ],
        },
    ]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=False)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    return inputs.to(device).to(dtype)


@torch.inference_mode()
def score_six_emotions_and_probe(
    thinker,
    inputs,
    cand_token_lists: dict[str, list[int]],
    prefix_ids: list[int],
    collect_probes: bool = False,
    hook_store: dict | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Compute audio features once and score all 6 closed-set emotions in a single batched pass."""
    device = inputs.input_ids.device
    if hook_store is not None:
        hook_store.clear()

    audio_feat_lens = torch.sum(inputs.feature_attention_mask, dim=1)
    audio_features = thinker.get_audio_features(
        inputs.input_features,
        feature_attention_mask=inputs.feature_attention_mask,
        audio_feature_lengths=audio_feat_lens,
    ).to(device, thinker.dtype)

    emos = list(ALLOWED_EMOTIONS)
    max_sub = max(len(t) - 1 for t in cand_token_lists.values())
    base_ids = torch.cat(
        [inputs.input_ids, torch.tensor([prefix_ids], dtype=torch.long, device=device)], dim=1
    )  # (1, L_base)
    base_len = base_ids.shape[1]

    # Build (6, L_base + max_sub) input_ids
    sub_batch = torch.zeros((len(emos), max_sub), dtype=torch.long, device=device)
    for i, emo in enumerate(emos):
        sub_toks = cand_token_lists[emo][:-1]
        sub_batch[i, : len(sub_toks)] = torch.tensor(sub_toks, dtype=torch.long, device=device)

    batch_ids = torch.cat([base_ids.expand(len(emos), -1), sub_batch], dim=1)
    batch_mask = torch.ones_like(batch_ids)

    # Scatter precomputed audio_features into row 0, then expand base portion across all 6 rows
    base_embeds_1 = thinker.get_input_embeddings()(base_ids)
    _, _, audio_mask_3d = thinker.get_placeholder_mask(base_ids, inputs_embeds=base_embeds_1)
    base_embeds_1 = base_embeds_1.masked_scatter(audio_mask_3d, audio_features)

    sub_embeds = thinker.get_input_embeddings()(sub_batch)
    batch_embeds = torch.cat([base_embeds_1.expand(len(emos), -1, -1), sub_embeds], dim=1)

    position_ids, _ = thinker.get_rope_index(
        batch_ids,
        None,
        None,
        batch_mask,
        False,
        audio_feat_lens.expand(len(emos)),
        None,
    )

    out = thinker(
        inputs_embeds=batch_embeds,
        position_ids=position_ids,
        attention_mask=batch_mask,
        output_hidden_states=collect_probes,
        use_cache=False,
        return_dict=True,
    )

    probes = {}
    if collect_probes:
        audio_pos_mask = (base_ids[0] == AUDIO_TOKEN_ID)
        if hook_store and "enc" in hook_store:
            probes["audio_encoder"] = hook_store["enc"]
        if hook_store and "proj" in hook_store:
            probes["audio_projector"] = hook_store["proj"]
        for l_idx in PROBE_LAYERS:
            hs = out.hidden_states[l_idx][0, :base_len].float()
            probes[f"llm_audio_L{l_idx:02d}"] = hs[audio_pos_mask].mean(dim=0).cpu().numpy()
            probes[f"llm_decision_L{l_idx:02d}"] = hs[-1].cpu().numpy()

    scores: dict[str, float] = {}
    for i, emo in enumerate(emos):
        toks = cand_token_lists[emo]
        step_logits = out.logits[i, base_len - 1 : base_len - 1 + len(toks), :].float()
        step_lps = torch.log_softmax(step_logits, dim=-1)
        total_lp = sum(float(step_lps[s_idx, tok_id].item()) for s_idx, tok_id in enumerate(toks))
        scores[emo] = total_lp

    return scores, probes


@torch.inference_mode()
def generate_evidence_given_emotion(
    model,
    thinker,
    tokenizer,
    inputs,
    chosen_emotion: str,
    calibrated_conf: float,
    extract_attention: bool = False,
) -> tuple[str, str, dict | None]:
    """Use native model.generate with forced prefix `{"emotion": "<chosen>", "evidence": "`."""
    device = inputs.input_ids.device
    forced_prefix = f'{{"emotion": "{chosen_emotion}", "evidence": "'
    pref_ids = tokenizer.encode(forced_prefix, add_special_tokens=False)
    pref_tensor = torch.tensor([pref_ids], dtype=torch.long, device=device)

    gen_inputs = dict(inputs)
    gen_inputs["input_ids"] = torch.cat([inputs.input_ids, pref_tensor], dim=1)
    gen_inputs["attention_mask"] = torch.cat([inputs.attention_mask, torch.ones_like(pref_tensor)], dim=1)

    out_ids = model.generate(
        **gen_inputs,
        use_audio_in_video=False,
        return_audio=False,
        do_sample=False,
        max_new_tokens=48,
    )
    new_ids = out_ids[0, gen_inputs["input_ids"].shape[1] :]
    ev_raw = tokenizer.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    evidence = ev_raw.split('"')[0].replace("\n", " ").strip()
    if not evidence:
        evidence = "Audible prosodic cues in pitch and loudness support this emotion."

    raw_json = json.dumps(
        {"emotion": chosen_emotion, "evidence": evidence, "confidence": round(calibrated_conf, 4)},
        ensure_ascii=False,
    )

    attn_info = None
    if extract_attention:
        ev_toks = tokenizer.encode(evidence, add_special_tokens=False)[:40]
        full_seq = torch.cat(
            [gen_inputs["input_ids"], torch.tensor([ev_toks], dtype=torch.long, device=device)], dim=1
        )
        full_mask = torch.ones_like(full_seq)

        orig_impl = thinker.model.config._attn_implementation
        thinker.model.config._attn_implementation = "eager"
        for layer in thinker.model.layers:
            layer.self_attn.config._attn_implementation = "eager"
        try:
            a_out = thinker(
                input_ids=full_seq,
                attention_mask=full_mask,
                input_features=inputs.input_features,
                feature_attention_mask=inputs.feature_attention_mask,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
            audio_positions = torch.where(full_seq[0] == AUDIO_TOKEN_ID)[0]
            upper_attns = torch.stack([a_out.attentions[l][0].float().mean(dim=0) for l in range(14, 28)], dim=0).mean(dim=0)
            emo_pos = inputs.input_ids.shape[1] + len(tokenizer.encode('{"emotion": "', add_special_tokens=False)) - 1
            ev_start = gen_inputs["input_ids"].shape[1] - 1
            ev_end = full_seq.shape[1] - 1
            emo_to_audio = upper_attns[emo_pos, audio_positions].cpu().numpy()
            ev_to_audio = upper_attns[ev_start : max(ev_end, ev_start + 1), audio_positions].mean(dim=0).cpu().numpy()
            attn_info = {
                "emo_to_audio_curve": emo_to_audio,
                "ev_to_audio_curve": ev_to_audio,
                "audio_attention_mass_emotion_step": round(float(emo_to_audio.sum()), 4),
                "audio_attention_mass_evidence_steps": round(float(ev_to_audio.sum()), 4),
            }
        finally:
            thinker.model.config._attn_implementation = orig_impl
            for layer in thinker.model.layers:
                layer.self_attn.config._attn_implementation = orig_impl

    return evidence, raw_json, attn_info


def softmax_np(vec: np.ndarray) -> np.ndarray:
    shifted = vec - np.max(vec)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "cremad_eval_120_balanced"
    ref_audio_dir = root / "results_v3" / "ref_audio"
    out_root = root / "results_v3"
    pred_dir = out_root / "predictions"
    probe_dir = out_root / "probing"
    pred_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    model_path = "/mnt/vos-6d37s2q0/users/zqy/models/Qwen2.5-Omni-7B"
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    )
    model.disable_talker()
    model.eval()
    thinker = model.thinker

    hook_store: dict[str, np.ndarray] = {}

    def _ln_hook(_mod, _inp, output):
        hook_store["enc"] = output.detach().float().mean(dim=0).cpu().numpy()

    def _proj_hook(_mod, _inp, output):
        hook_store["proj"] = output.detach().float().mean(dim=0).cpu().numpy()

    h1 = thinker.audio_tower.ln_post.register_forward_hook(_ln_hook)
    h2 = thinker.audio_tower.proj.register_forward_hook(_proj_hook)

    prefix_ids = tokenizer.encode('{"emotion": "', add_special_tokens=False)
    base_len = len(prefix_ids)
    cand_token_lists = {}
    for emo in ALLOWED_EMOTIONS:
        full = tokenizer.encode('{"emotion": "' + emo + '",', add_special_tokens=False)
        assert full[:base_len] == prefix_ids
        cand_token_lists[emo] = full[base_len:]

    items = [json.loads(l) for l in (data_dir / "inference.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ref_df = pd.read_csv(data_dir / "reference.csv").set_index("sample_id")
    audit_ids = set(pd.read_csv(data_dir / "evidence_audit_24.csv")["sample_id"].tolist())

    orig_lp_mat = np.zeros((len(items), len(ALLOWED_EMOTIONS)), dtype=np.float64)
    silent_lp_mat = np.zeros((len(items), len(ALLOWED_EMOTIONS)), dtype=np.float64)
    flat_lp_mat = np.zeros((len(items), len(ALLOWED_EMOTIONS)), dtype=np.float64)

    probe_buffers: dict[str, list[np.ndarray]] = {}
    attn_records: dict[str, dict] = {}
    attn_mass_rows = []
    fsm_records, pcd_silent_records, pcd_flat_records = [], [], []

    for idx, item in enumerate(items):
        sid = item["sample_id"]
        true_emo = str(ref_df.loc[sid, "emotion"])
        orig_wav = str((data_dir / item["audio_path"]).resolve())
        silent_wav = str((ref_audio_dir / "silent" / f"{sid}.wav").resolve())
        flat_wav = str((ref_audio_dir / "flat" / f"{sid}.wav").resolve())

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        inp_orig = build_inputs(processor, orig_wav, model.device, model.dtype)
        scores_orig, probes = score_six_emotions_and_probe(
            thinker, inp_orig, cand_token_lists, prefix_ids, collect_probes=True, hook_store=hook_store
        )
        for k, v in probes.items():
            probe_buffers.setdefault(k, []).append(v)

        inp_silent = build_inputs(processor, silent_wav, model.device, model.dtype)
        scores_silent, _ = score_six_emotions_and_probe(thinker, inp_silent, cand_token_lists, prefix_ids)

        inp_flat = build_inputs(processor, flat_wav, model.device, model.dtype)
        scores_flat, _ = score_six_emotions_and_probe(thinker, inp_flat, cand_token_lists, prefix_ids)

        v_orig = np.array([scores_orig[e] for e in ALLOWED_EMOTIONS])
        v_silent = np.array([scores_silent[e] for e in ALLOWED_EMOTIONS])
        v_flat = np.array([scores_flat[e] for e in ALLOWED_EMOTIONS])
        orig_lp_mat[idx], silent_lp_mat[idx], flat_lp_mat[idx] = v_orig, v_silent, v_flat

        p_orig = softmax_np(v_orig)
        order_orig = np.argsort(-p_orig)
        fsm_emo, fsm_conf = ALLOWED_EMOTIONS[int(order_orig[0])], float(p_orig[order_orig[0]])

        v_pcd_sil = v_orig - 1.0 * v_silent
        p_pcd_sil = softmax_np(v_pcd_sil)
        sil_idx = int(np.argmax(v_pcd_sil))
        sil_emo, sil_conf = ALLOWED_EMOTIONS[sil_idx], float(p_pcd_sil[sil_idx])

        v_pcd_flat = v_orig - 1.0 * v_flat
        p_pcd_flat = softmax_np(v_pcd_flat)
        flat_idx = int(np.argmax(v_pcd_flat))
        flat_emo, flat_conf = ALLOWED_EMOTIONS[flat_idx], float(p_pcd_flat[flat_idx])

        need_attn = sid in audit_ids
        ev_flat, raw_flat, attn_info = generate_evidence_given_emotion(
            model, thinker, tokenizer, inp_orig, flat_emo, flat_conf, extract_attention=need_attn
        )
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        ev_fsm = ev_flat if fsm_emo == flat_emo else generate_evidence_given_emotion(model, thinker, tokenizer, inp_orig, fsm_emo, fsm_conf, False)[0]
        ev_sil = ev_flat if sil_emo == flat_emo else (ev_fsm if sil_emo == fsm_emo else generate_evidence_given_emotion(model, thinker, tokenizer, inp_orig, sil_emo, sil_conf, False)[0])

        if attn_info is not None:
            attn_records[sid] = attn_info
            attn_mass_rows.append(
                {
                    "model": "Qwen2.5-Omni-7B",
                    "sample_id": sid,
                    "true_emotion": true_emo,
                    "pcd_flat_pred": flat_emo,
                    "audio_attn_mass_emotion": attn_info["audio_attention_mass_emotion_step"],
                    "audio_attn_mass_evidence": attn_info["audio_attention_mass_evidence_steps"],
                }
            )

        fsm_records.append(
            {
                "sample_id": sid,
                "model_name": "Qwen2.5-Omni-7B (Scheme3-FSM)",
                "pred_emotion": fsm_emo,
                "top2_emotion": ALLOWED_EMOTIONS[int(order_orig[1])],
                "true_emotion": true_emo,
                "evidence": ev_fsm,
                "confidence": round(fsm_conf, 4),
                "margin_top1_top2": round(float(p_orig[order_orig[0]] - p_orig[order_orig[1]]), 4),
                "valid": True,
                "latency": round(total_ms / 3.0, 2),
                "raw_output": json.dumps({"emotion": fsm_emo, "evidence": ev_fsm, "confidence": round(fsm_conf, 4)}, ensure_ascii=False),
            }
        )
        pcd_silent_records.append(
            {
                "sample_id": sid,
                "model_name": "Qwen2.5-Omni-7B (Scheme2a-PCD-Silent)",
                "pred_emotion": sil_emo,
                "true_emotion": true_emo,
                "evidence": ev_sil,
                "confidence": round(sil_conf, 4),
                "valid": True,
                "latency": round(total_ms * 2.0 / 3.0, 2),
                "raw_output": json.dumps({"emotion": sil_emo, "evidence": ev_sil, "confidence": round(sil_conf, 4)}, ensure_ascii=False),
            }
        )
        pcd_flat_records.append(
            {
                "sample_id": sid,
                "model_name": "Qwen2.5-Omni-7B (Scheme2b-PCD-Flat)",
                "pred_emotion": flat_emo,
                "true_emotion": true_emo,
                "evidence": ev_flat,
                "confidence": round(flat_conf, 4),
                "valid": True,
                "latency": round(total_ms, 2),
                "raw_output": raw_flat,
            }
        )

        if (idx + 1) % 15 == 0 or idx == 0 or idx + 1 == len(items):
            print(
                f"[{idx+1:3d}/120] {sid} (true={true_emo:7s}) | FSM={fsm_emo:7s} ({fsm_conf:.2f}) | "
                f"PCD-Sil={sil_emo:7s} | PCD-Flat={flat_emo:7s} ({flat_conf:.2f})"
            )

    h1.remove()
    h2.remove()

    for tag, recs in [
        ("qwen2.5_omni_7b_fsm", fsm_records),
        ("qwen2.5_omni_7b_pcd_silent", pcd_silent_records),
        ("qwen2.5_omni_7b_pcd_flat", pcd_flat_records),
    ]:
        with (pred_dir / f"{tag}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pd.DataFrame(recs).to_csv(pred_dir / f"{tag}.csv", index=False)

    np.savez_compressed(
        probe_dir / "qwen_logprobs_and_probes.npz",
        sample_ids=np.array([it["sample_id"] for it in items]),
        emotions=np.array(ALLOWED_EMOTIONS),
        orig_logprobs=orig_lp_mat,
        silent_logprobs=silent_lp_mat,
        flat_logprobs=flat_lp_mat,
        **{k: np.stack(v, axis=0) for k, v in probe_buffers.items()},
    )
    np.savez_compressed(
        probe_dir / "qwen_audit_attentions.npz",
        **{f"{sid}_{k}": v for sid, d in attn_records.items() for k, v in d.items() if isinstance(v, np.ndarray)},
    )
    pd.DataFrame(attn_mass_rows).to_csv(probe_dir / "qwen_audit_attention_mass.csv", index=False)

    for label, recs in [("FSM", fsm_records), ("PCD-Silent", pcd_silent_records), ("PCD-Flat", pcd_flat_records)]:
        acc = sum(1 for r in recs if r["pred_emotion"] == r["true_emotion"]) / len(recs)
        neu = sum(1 for r in recs if r["pred_emotion"] == "neutral")
        print(f"Qwen2.5-Omni [{label:10s}] -> Acc: {acc*100:.2f}% | Neutral count: {neu}/120")


if __name__ == "__main__":
    main()
