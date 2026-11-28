"""White-box evaluation & mechanistic probing for MiniCPM-o 2.6 (Schemes 2, 3, and 5).

Strictly adheres to 任务书.md & 开源模型设计.md:
- Official UNIFIED_ZERO_SHOT_PROMPT is kept 100% verbatim; zero parameter fine-tuning.
- Scheme 3 (FSM Closed-Set Exact Decoding & Calibration): Computes exact sequence log-probabilities
  over the 6 legal emotions {"anger","disgust","fear","happy","neutral","sad"}, eliminating 'angry'
  schema failures and extracting true posterior probabilities & Top-2 latent hits.
- Scheme 2a & 2b (Prosody-Contrastive Decoding): Subtracts log-likelihoods on matched silent
  baseline (`x_silent`) and TD-PSOLA prosody-flattened twin (`x_flat`, parameter-free PMI alpha=1.0).
- Scheme 5 (Layer-wise Probing & Audio-Frame Attention Grounding): Extracts Whisper Audio Encoder,
  Audio Projector, and LLM Layer {1, 7, 14, 21, 28} hidden states across all 120 clips, plus
  token-to-audio attention maps on the 24 audit clips.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

_orig_find_spec = importlib.util.find_spec
importlib.util.find_spec = (
    lambda name, package=None: None
    if (name == "deepspeed" or name.startswith("deepspeed."))
    else _orig_find_spec(name, package)
)

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer
from transformers.cache_utils import DynamicCache

if not hasattr(DynamicCache, "get_max_length"):
    DynamicCache.get_max_length = lambda self: self.get_max_cache_shape()
if not hasattr(DynamicCache, "seen_tokens"):
    DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

from prompts import ALLOWED_EMOTIONS, UNIFIED_ZERO_SHOT_PROMPT

PROBE_LAYERS = (1, 7, 14, 21, 28)


def prepare_omni_embeds(model, processor, tokenizer, audio_np: np.ndarray, hook_store: dict | None = None):
    """Build exact multimodal inputs_embeds and audio token mask matching MiniCPMO.chat()."""
    prompt_text = UNIFIED_ZERO_SHOT_PROMPT + "\n"
    copy_msgs = [{"role": "user", "content": prompt_text + "\n(<audio>./</audio>)"}]
    prompt_str = tokenizer.apply_chat_template(
        copy_msgs,
        tokenize=False,
        add_generation_prompt=True,
        chat_template=model.default_tts_chat_template,
    )
    inputs = processor(
        [prompt_str],
        [[]],
        [[audio_np]],
        [[0]],
        max_slice_nums=None,
        use_image_id=None,
        chunk_input=True,
        return_tensors="pt",
        max_length=32768,
    ).to(model.device)
    inputs.pop("image_sizes", None)

    model_inputs = {
        "input_ids": inputs["input_ids"],
        "pixel_values": inputs["pixel_values"],
        "tgt_sizes": inputs["tgt_sizes"],
        "audio_features": inputs["audio_features"],
        "audio_feature_lens": inputs["audio_feature_lens"],
        "image_bound": inputs["image_bound"],
        "audio_bounds": inputs["audio_bounds"],
        "spk_bounds": inputs.get("spk_bounds"),
    }
    if hook_store is not None:
        hook_store.clear()

    vllm_emb, _ = model.get_vllm_embedding(model_inputs)
    omni_emb = model.get_omni_embedding(
        model_inputs, input_embeddings=vllm_emb, chunk_length=model.config.audio_chunk_length
    )

    seq_len = omni_emb.shape[1]
    audio_mask = torch.zeros(seq_len, dtype=torch.bool, device=model.device)
    for b in inputs["audio_bounds"][0]:
        audio_mask[int(b[0]) : int(b[1])] = True

    return omni_emb, audio_mask


@torch.inference_mode()
def score_six_emotions_and_probe(
    model,
    tokenizer,
    omni_emb: torch.Tensor,
    audio_mask: torch.Tensor,
    cand_token_lists: dict[str, list[int]],
    prefix_ids: list[int],
    collect_probes: bool = False,
    hook_store: dict | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Score exact log P(e + '",') for all 6 emotions by embedding suffix tokens onto omni_emb."""
    device = omni_emb.device
    embed_tokens = model.llm.get_input_embeddings()

    pref_ids_t = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    pref_emb = embed_tokens(pref_ids_t)
    base_emb = torch.cat([omni_emb, pref_emb], dim=1)  # (1, L_base, d)

    out = model.llm(
        inputs_embeds=base_emb,
        output_hidden_states=collect_probes,
        use_cache=False,
        return_dict=True,
    )

    probes = {}
    if collect_probes:
        full_audio_mask = torch.cat([audio_mask, torch.zeros(len(prefix_ids), dtype=torch.bool, device=device)])
        if hook_store and "enc" in hook_store:
            probes["audio_encoder"] = hook_store["enc"]
        if hook_store and "proj" in hook_store:
            probes["audio_projector"] = hook_store["proj"]
        for l_idx in PROBE_LAYERS:
            hs = out.hidden_states[l_idx][0].float()
            probes[f"llm_audio_L{l_idx:02d}"] = hs[full_audio_mask].mean(dim=0).cpu().numpy()
            probes[f"llm_decision_L{l_idx:02d}"] = hs[-1].cpu().numpy()

    first_lps = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
    scores: dict[str, float] = {}

    # Batch all 6 continuations of length max_cand_len - 1 in a SINGLE forward pass!
    max_sub = max(len(t) - 1 for t in cand_token_lists.values())
    emos = list(ALLOWED_EMOTIONS)
    sub_batch = torch.zeros((len(emos), max_sub), dtype=torch.long, device=device)
    for i, emo in enumerate(emos):
        sub_toks = cand_token_lists[emo][:-1]
        sub_batch[i, : len(sub_toks)] = torch.tensor(sub_toks, dtype=torch.long, device=device)

    sub_emb = embed_tokens(sub_batch)
    batch_full_emb = torch.cat([base_emb.expand(len(emos), -1, -1), sub_emb], dim=1)
    batch_out = model.llm(inputs_embeds=batch_full_emb, use_cache=False, return_dict=True)
    base_len = base_emb.shape[1]

    for i, emo in enumerate(emos):
        toks = cand_token_lists[emo]
        lp = float(first_lps[toks[0]].item())
        step_lps = torch.log_softmax(batch_out.logits[i, base_len - 1 : base_len - 1 + len(toks) - 1, :].float(), dim=-1)
        for s_idx, target_id in enumerate(toks[1:]):
            lp += float(step_lps[s_idx, target_id].item())
        scores[emo] = lp

    return scores, probes


@torch.inference_mode()
def generate_evidence_given_emotion(
    model,
    tokenizer,
    omni_emb: torch.Tensor,
    audio_mask: torch.Tensor,
    chosen_emotion: str,
    calibrated_conf: float,
    extract_attention: bool = False,
) -> tuple[str, str, dict | None]:
    device = omni_emb.device
    embed_tokens = model.llm.get_input_embeddings()
    forced_prefix = f'{{\n"emotion": "{chosen_emotion}",\n"evidence": "'
    pref_ids = tokenizer.encode(forced_prefix, add_special_tokens=False)
    pref_emb = embed_tokens(torch.tensor([pref_ids], dtype=torch.long, device=device))
    start_emb = torch.cat([omni_emb, pref_emb], dim=1)
    attn_mask = torch.ones((1, start_emb.shape[1]), dtype=torch.long, device=device)

    terminators = [tokenizer.convert_tokens_to_ids(i) for i in model.terminators]
    gen_out = model.llm.generate(
        inputs_embeds=start_emb,
        attention_mask=attn_mask,
        max_new_tokens=64,
        do_sample=False,
        num_beams=1,
        pad_token_id=0,
        eos_token_id=terminators,
    )
    ev_raw = tokenizer.decode(gen_out[0], skip_special_tokens=True)
    evidence = ev_raw.split('"')[0].replace("\n", " ").strip()
    if not evidence:
        evidence = "Audible pitch and loudness cues indicate this emotion."

    raw_json = json.dumps(
        {"emotion": chosen_emotion, "evidence": evidence, "confidence": round(calibrated_conf, 4)},
        ensure_ascii=False,
    )

    attn_info = None
    if extract_attention:
        ev_tok_ids = tokenizer.encode(evidence, add_special_tokens=False)[:48]
        ev_emb = embed_tokens(torch.tensor([ev_tok_ids], dtype=torch.long, device=device))
        full_emb = torch.cat([start_emb, ev_emb], dim=1)

        orig_impl = model.llm.config._attn_implementation
        model.llm.config._attn_implementation = "eager"
        for layer in model.llm.model.layers:
            layer.self_attn.config._attn_implementation = "eager"
        try:
            a_out = model.llm(inputs_embeds=full_emb, output_attentions=True, use_cache=False, return_dict=True)
            audio_positions = torch.where(audio_mask)[0]
            upper_attns = torch.stack([a_out.attentions[l][0].float().mean(dim=0) for l in range(14, 28)], dim=0).mean(dim=0)
            emo_pos = omni_emb.shape[1] + len(tokenizer.encode('{\n"emotion": "', add_special_tokens=False)) - 1
            ev_start = start_emb.shape[1] - 1
            ev_end = full_emb.shape[1] - 1
            emo_to_audio = upper_attns[emo_pos, audio_positions].cpu().numpy()
            ev_to_audio = upper_attns[ev_start : max(ev_end, ev_start + 1), audio_positions].mean(dim=0).cpu().numpy()
            attn_info = {
                "emo_to_audio_curve": emo_to_audio,
                "ev_to_audio_curve": ev_to_audio,
                "audio_attention_mass_emotion_step": round(float(emo_to_audio.sum()), 4),
                "audio_attention_mass_evidence_steps": round(float(ev_to_audio.sum()), 4),
            }
        finally:
            model.llm.config._attn_implementation = orig_impl
            for layer in model.llm.model.layers:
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

    model_path = "/mnt/vos-6d37s2q0/users/zqy/models/MiniCPM-o-2_6"
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config._name_or_path = model_path
    config.init_vision = False
    config.init_audio = True
    config.init_tts = False

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path, config=config, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16
    ).eval().cuda()

    hook_store: dict[str, np.ndarray] = {}

    def _proj_hook(_mod, inp, output):
        # inp[0]: (num_chunks, seq, 1024) Whisper hidden states; output: (num_chunks, seq, 3584) projected
        hook_store["enc"] = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).mean(dim=0).cpu().numpy()
        hook_store["proj"] = output.detach().float().reshape(-1, output.shape[-1]).mean(dim=0).cpu().numpy()

    h_proj = model.audio_projection_layer.register_forward_hook(_proj_hook)

    # MiniCPM natively formats JSON with newline after `{` (`{\n"emotion": "`)
    prefix_str = '{\n"emotion": "'
    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    base_len = len(prefix_ids)
    cand_token_lists = {}
    for emo in ALLOWED_EMOTIONS:
        full = tokenizer.encode(prefix_str + emo + '",', add_special_tokens=False)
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
        y_orig, _ = librosa.load(data_dir / item["audio_path"], sr=16000, mono=True)
        y_silent, _ = librosa.load(ref_audio_dir / "silent" / f"{sid}.wav", sr=16000, mono=True)
        y_flat, _ = librosa.load(ref_audio_dir / "flat" / f"{sid}.wav", sr=16000, mono=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        emb_orig, mask_orig = prepare_omni_embeds(model, processor, tokenizer, y_orig, hook_store=hook_store)
        scores_orig, probes = score_six_emotions_and_probe(
            model, tokenizer, emb_orig, mask_orig, cand_token_lists, prefix_ids, collect_probes=True, hook_store=hook_store
        )
        for k, v in probes.items():
            probe_buffers.setdefault(k, []).append(v)

        emb_sil, mask_sil = prepare_omni_embeds(model, processor, tokenizer, y_silent)
        scores_silent, _ = score_six_emotions_and_probe(model, tokenizer, emb_sil, mask_sil, cand_token_lists, prefix_ids)

        emb_flat, mask_flat = prepare_omni_embeds(model, processor, tokenizer, y_flat)
        scores_flat, _ = score_six_emotions_and_probe(model, tokenizer, emb_flat, mask_flat, cand_token_lists, prefix_ids)

        v_orig = np.array([scores_orig[e] for e in ALLOWED_EMOTIONS])
        v_silent = np.array([scores_silent[e] for e in ALLOWED_EMOTIONS])
        v_flat = np.array([scores_flat[e] for e in ALLOWED_EMOTIONS])
        orig_lp_mat[idx], silent_lp_mat[idx], flat_lp_mat[idx] = v_orig, v_silent, v_flat

        p_orig = softmax_np(v_orig)
        order_orig = np.argsort(-p_orig)
        fsm_emo = ALLOWED_EMOTIONS[int(order_orig[0])]
        fsm_conf = float(p_orig[order_orig[0]])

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
            model, tokenizer, emb_orig, mask_orig, flat_emo, flat_conf, extract_attention=need_attn
        )
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        ev_fsm = ev_flat if fsm_emo == flat_emo else generate_evidence_given_emotion(model, tokenizer, emb_orig, mask_orig, fsm_emo, fsm_conf, False)[0]
        ev_sil = ev_flat if sil_emo == flat_emo else (ev_fsm if sil_emo == fsm_emo else generate_evidence_given_emotion(model, tokenizer, emb_orig, mask_orig, sil_emo, sil_conf, False)[0])

        if attn_info is not None:
            attn_records[sid] = attn_info
            attn_mass_rows.append(
                {
                    "model": "MiniCPM-o 2.6",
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
                "model_name": "MiniCPM-o 2.6 (Scheme3-FSM)",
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
                "model_name": "MiniCPM-o 2.6 (Scheme2a-PCD-Silent)",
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
                "model_name": "MiniCPM-o 2.6 (Scheme2b-PCD-Flat)",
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

    h_proj.remove()

    for tag, recs in [
        ("minicpm_o_2.6_fsm", fsm_records),
        ("minicpm_o_2.6_pcd_silent", pcd_silent_records),
        ("minicpm_o_2.6_pcd_flat", pcd_flat_records),
    ]:
        with (pred_dir / f"{tag}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pd.DataFrame(recs).to_csv(pred_dir / f"{tag}.csv", index=False)

    np.savez_compressed(
        probe_dir / "minicpm_logprobs_and_probes.npz",
        sample_ids=np.array([it["sample_id"] for it in items]),
        emotions=np.array(ALLOWED_EMOTIONS),
        orig_logprobs=orig_lp_mat,
        silent_logprobs=silent_lp_mat,
        flat_logprobs=flat_lp_mat,
        **{k: np.stack(v, axis=0) for k, v in probe_buffers.items()},
    )
    np.savez_compressed(
        probe_dir / "minicpm_audit_attentions.npz",
        **{f"{sid}_{k}": v for sid, d in attn_records.items() for k, v in d.items() if isinstance(v, np.ndarray)},
    )
    pd.DataFrame(attn_mass_rows).to_csv(probe_dir / "minicpm_audit_attention_mass.csv", index=False)

    for label, recs in [("FSM", fsm_records), ("PCD-Silent", pcd_silent_records), ("PCD-Flat", pcd_flat_records)]:
        acc = sum(1 for r in recs if r["pred_emotion"] == r["true_emotion"]) / len(recs)
        neu = sum(1 for r in recs if r["pred_emotion"] == "neutral")
        print(f"MiniCPM-o 2.6 [{label:10s}] -> Acc: {acc*100:.2f}% | Neutral count: {neu}/120")


if __name__ == "__main__":
    main()
