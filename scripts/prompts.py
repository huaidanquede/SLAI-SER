"""Unified zero-shot prompts (baseline & v2 anti-neutral variant) and strict JSON parser."""

from __future__ import annotations

import json
import re
from typing import Any

ALLOWED_EMOTIONS = ("anger", "disgust", "fear", "happy", "neutral", "sad")

UNIFIED_ZERO_SHOT_PROMPT = """You are a speech audio analysis assistant. Listen to this speech audio and complete the task:
1. Select exactly one emotion from this closed list: anger, disgust, fear, happy, neutral, sad
2. Write one-sentence acoustic evidence: only describe audible acoustic cues such as pitch, loudness, speech rate, pauses, rhythm, voice quality.
YOU MUST NOT use the textual content of what the speaker says as reasoning basis.
3. Output a confidence value between 0.0 and 1.0 to represent your self-assessment certainty.

You must output ONLY valid JSON, no extra text, no markdown, no explanation.
JSON schema:
{
"emotion": "choose one from the list",
"evidence": "one sentence of acoustic evidence",
"confidence": 0.0~1.0
}"""

# Verbatim from 开源模型设计.md (方案1：prompt改进 - 反 neutral 默认)
ANTI_NEUTRAL_PROMPT = """You are a speech audio analysis assistant. Listen to this speech audio and complete the task:
Before listening, treat all six labels as equally likely. Do not fall back to neutral when the cues are subtle; choose the label best supported by the voice even if the evidence is weak, and reflect that weakness in confidence.
1. Select exactly one emotion from this closed list: anger, disgust, fear, happy, neutral, sad
2. Write one-sentence acoustic evidence: only describe audible acoustic cues such as pitch, loudness, speech rate, pauses, rhythm, voice quality.
YOU MUST NOT use the textual content of what the speaker says as reasoning basis.
3. Output a confidence value between 0.0 and 1.0 to represent your self-assessment certainty.
You must output ONLY valid JSON, no extra text, no markdown, no explanation.
JSON schema:
{
"emotion": "choose one from the list",
"evidence": "one sentence of acoustic evidence",
"confidence": 0.0~1.0
}"""

PROMPT_VARIANTS = {
    "baseline": UNIFIED_ZERO_SHOT_PROMPT,
    "anti_neutral": ANTI_NEUTRAL_PROMPT,
}

CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(\{.*?\})\s*```\s*$", re.DOTALL | re.IGNORECASE)


def parse_model_json(raw_output: str | None) -> dict[str, Any]:
    """Parse and validate model output according to 任务书.md Sections 4.3 & 输出要求.

    Invalid JSON, empty outputs, missing fields, or out-of-set emotion labels are
    flagged with valid=False and pred_emotion='INVALID' (counted as errors).
    """
    if raw_output is None or not str(raw_output).strip():
        return {
            "valid": False,
            "strict_no_fence_json": False,
            "error_type": "empty_output",
            "error_detail": "Empty or whitespace-only model output",
            "pred_emotion": "INVALID",
            "evidence": "",
            "confidence": None,
        }

    text = str(raw_output).strip()
    strict_no_fence = False

    obj = None
    try:
        obj = json.loads(text)
        strict_no_fence = True
    except json.JSONDecodeError:
        m = CODE_FENCE_RE.match(text)
        if m:
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError as exc:
                return {
                    "valid": False,
                    "strict_no_fence_json": False,
                    "error_type": "invalid_json_syntax",
                    "error_detail": f"JSONDecodeError inside code fence: {exc}",
                    "pred_emotion": "INVALID",
                    "evidence": "",
                    "confidence": None,
                }
        else:
            return {
                "valid": False,
                "strict_no_fence_json": False,
                "error_type": "invalid_json_syntax",
                "error_detail": "Output is not a valid JSON object",
                "pred_emotion": "INVALID",
                "evidence": "",
                "confidence": None,
            }

    if not isinstance(obj, dict):
        return {
            "valid": False,
            "strict_no_fence_json": False,
            "error_type": "non_dict_json",
            "error_detail": f"Parsed JSON is {type(obj).__name__}, expected dict",
            "pred_emotion": "INVALID",
            "evidence": "",
            "confidence": None,
        }

    raw_emotion = obj.get("emotion")
    evidence = obj.get("evidence")
    confidence = obj.get("confidence")

    if not isinstance(raw_emotion, str) or raw_emotion.strip().lower() not in ALLOWED_EMOTIONS:
        return {
            "valid": False,
            "strict_no_fence_json": strict_no_fence,
            "error_type": "invalid_emotion_label",
            "error_detail": f"Invalid emotion value: {raw_emotion!r}",
            "pred_emotion": "INVALID",
            "evidence": str(evidence).strip() if evidence is not None else "",
            "confidence": _parse_confidence(confidence),
        }

    if not isinstance(evidence, str) or not evidence.strip():
        return {
            "valid": False,
            "strict_no_fence_json": strict_no_fence,
            "error_type": "missing_evidence",
            "error_detail": "Missing or empty 'evidence' string",
            "pred_emotion": "INVALID",
            "evidence": "",
            "confidence": _parse_confidence(confidence),
        }

    conf_val = _parse_confidence(confidence)
    if conf_val is None or not (0.0 <= conf_val <= 1.0):
        return {
            "valid": False,
            "strict_no_fence_json": strict_no_fence,
            "error_type": "invalid_confidence",
            "error_detail": f"Invalid or out-of-range confidence: {confidence!r}",
            "pred_emotion": "INVALID",
            "evidence": evidence.strip(),
            "confidence": conf_val,
        }

    norm_emotion = raw_emotion.strip().lower()
    if raw_emotion != norm_emotion:
        return {
            "valid": False,
            "strict_no_fence_json": strict_no_fence,
            "error_type": "invalid_emotion_case_or_whitespace",
            "error_detail": f"Non-exact emotion format: {raw_emotion!r}",
            "pred_emotion": "INVALID",
            "evidence": evidence.strip(),
            "confidence": conf_val,
        }

    return {
        "valid": True,
        "strict_no_fence_json": strict_no_fence,
        "error_type": "",
        "error_detail": "",
        "pred_emotion": norm_emotion,
        "evidence": evidence.strip(),
        "confidence": conf_val,
    }


def _parse_confidence(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val), 4)
    if isinstance(val, str):
        s = val.strip()
        try:
            return round(float(s), 4)
        except ValueError:
            return None
    return None
