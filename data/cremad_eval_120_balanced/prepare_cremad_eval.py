"""Build a reproducible provisional 120-clip set from the local CREMA-D tar."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import tarfile
import tempfile
import wave
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent
SEED = 20261128
EMOTIONS = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
INTENSITIES = {
    "LO": "Low",
    "MD": "Medium",
    "HI": "High",
    "XX": "Unspecified",
    "X": "Unspecified",
}
WAV_MEMBER = re.compile(
    r"CREMA-D/AudioWAV/(?P<filename>(?P<actor>\d{4})_(?P<sentence>[A-Z]{3})_"
    r"(?P<emotion>ANG|DIS|FEA|HAP|NEU|SAD)_(?P<intensity>LO|MD|HI|XX?)\.wav)"
)


def index_audio(archive):
    clips = {}
    for member in archive:
        match = WAV_MEMBER.fullmatch(member.name.removeprefix("./"))
        if not match or not member.isfile():
            continue
        name, actor, sentence, emotion, intensity = match.groups()
        if name in clips:
            raise ValueError(f"Duplicate archive member: {name}")
        clips[name] = {
            "actor_id": actor,
            "sentence_id": sentence,
            "emotion": EMOTIONS[emotion],
            "intensity": INTENSITIES[intensity],
            "member": member,
        }
    if len(clips) != 7442:
        raise ValueError(f"Expected 7442 WAV members, found {len(clips)}")
    return clips


def select_samples(clips, rng):
    names = sorted(clips)
    rng.shuffle(names)
    by_stratum = defaultdict(list)
    by_actor_sentence = defaultdict(dict)
    for name in names:
        clip = clips[name]
        emotion, intensity = clip["emotion"], clip["intensity"]
        by_stratum[emotion, intensity].append(name)
        if intensity == "Unspecified":
            by_actor_sentence[clip["actor_id"], clip["sentence_id"]][emotion] = name

    selected = {}
    used_actors, used_sentences, used_strata = Counter(), Counter(), Counter()
    group_actors, group_sentences = set(), set()

    def add(name, group_id=""):
        clip = clips[name]
        selected[name] = group_id
        used_actors[clip["actor_id"]] += 1
        used_sentences[clip["sentence_id"]] += 1
        used_strata[clip["emotion"], clip["intensity"]] += 1

    for (actor, sentence), variants in by_actor_sentence.items():
        if len(variants) != len(EMOTIONS) or actor in group_actors or sentence in group_sentences:
            continue
        group_actors.add(actor)
        group_sentences.add(sentence)
        for name in variants.values():
            add(name, f"group_{len(group_actors):02}")
        if len(group_actors) == 3:
            break
    if len(group_actors) != 3:
        raise ValueError("Could not find three same-speaker, same-sentence groups")

    for emotion in EMOTIONS.values():
        quotas = dict.fromkeys(INTENSITIES.values(), 5)
        if emotion == "neutral":
            quotas = {"Unspecified": 20}
        for intensity, quota in quotas.items():
            stratum = (emotion, intensity)
            while used_strata[stratum] < quota:
                name = min(
                    (name for name in by_stratum[stratum] if name not in selected),
                    key=lambda name: (
                        used_actors[clips[name]["actor_id"]],
                        used_sentences[clips[name]["sentence_id"]],
                    ),
                )
                add(name)
    return selected


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def select_audit_rows(rows):
    audit = []
    actors, sentences = Counter(), Counter()
    for emotion in EMOTIONS.values():
        intensities = ["Unspecified"] * 4 if emotion == "neutral" else list(
            dict.fromkeys(INTENSITIES.values())
        )
        for intensity in intensities:
            row = min(
                (
                    row for row in rows
                    if row["emotion"] == emotion and row["intensity"] == intensity
                    and row not in audit
                ),
                key=lambda row: (
                    bool(row["group_id"]),
                    actors[row["actor_id"]],
                    sentences[row["sentence_id"]],
                ),
            )
            audit.append(row)
            actors[row["actor_id"]] += 1
            sentences[row["sentence_id"]] += 1
    return audit


def export_dataset(archive, clips, selected, rng, target, audit_selector=select_audit_rows):
    audio = target / "audio"
    audio.mkdir()
    names = list(selected)
    rng.shuffle(names)
    rows = []
    with (target / "inference.jsonl").open("w", encoding="utf-8", newline="\n") as inputs:
        for index, name in enumerate(names, 1):
            sample_id = f"s{index:03}"
            relative_path = f"audio/{sample_id}.wav"
            clip = clips[name]
            with archive.extractfile(clip["member"]) as source:
                data = source.read()
            with wave.open(io.BytesIO(data), "rb") as wav:
                frames = wav.getnframes()
                frame_width = wav.getnchannels() * wav.getsampwidth()
                if not frames or len(wav.readframes(frames)) != frames * frame_width:
                    raise ValueError(f"Incomplete audio: {name}")
                duration = frames / wav.getframerate()
            (target / relative_path).write_bytes(data)
            input_row = {"sample_id": sample_id, "audio_path": relative_path}
            inputs.write(json.dumps(input_row) + "\n")
            rows.append({
                **input_row,
                "original_filename": name,
                "emotion": clip["emotion"],
                "intensity": clip["intensity"],
                "actor_id": clip["actor_id"],
                "sentence_id": clip["sentence_id"],
                "duration_seconds": f"{duration:.6f}",
                "sha256": hashlib.sha256(data).hexdigest(),
                "group_id": selected[name],
            })
            if "sex" in clip:
                rows[-1]["sex"] = clip["sex"]

    columns = tuple(rows[0])
    demographics = ("sex",) if "sex" in columns else ()
    write_csv(target / "reference.csv", columns, rows)
    groups = sorted((row for row in rows if row["group_id"]), key=lambda row: row["group_id"])
    write_csv(
        target / "same_sentence_groups.csv",
        ("group_id", "sample_id", "actor_id", "sentence_id", "emotion", "intensity", "audio_path") + demographics,
        groups,
    )
    write_csv(
        target / "evidence_audit_24.csv",
        ("sample_id", "emotion", "intensity", "actor_id", "sentence_id", "audio_path") + demographics,
        audit_selector(rows),
    )
    print(
        f"{len(rows)} WAVs, {len({row['actor_id'] for row in rows})} actors, "
        f"{len({row['sentence_id'] for row in rows})} sentences, "
        f"{sum(float(row['duration_seconds']) for row in rows):.2f} seconds"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA / "CREMA-D_20261128.tar")
    parser.add_argument("--output", type=Path, default=DATA / "cremad_eval_120_provisional")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    rng = random.Random(SEED)
    with tarfile.open(args.archive, "r:") as archive:
        clips = index_audio(archive)
        selected = select_samples(clips, rng)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / output.name
            staging.mkdir()
            export_dataset(archive, clips, selected, rng, staging)
            staging.rename(output)


if __name__ == "__main__":
    main()
