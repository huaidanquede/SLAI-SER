"""Select 120 gender- and intensity-balanced CREMA-D evaluation clips."""

import argparse
import csv
import io
import random
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from prepare_cremad_eval import DATA, EMOTIONS, export_dataset, index_audio

LEVELS = ("Low", "Medium", "High", "Unspecified")
SEXES = ("Male", "Female")


def select_balanced(clips, rng):
    options = defaultdict(list)
    variants = defaultdict(dict)
    names = sorted(clips)
    rng.shuffle(names)
    for name in names:
        clip = clips[name]
        options[clip["emotion"], clip["intensity"], clip["sex"]].append(name)
        variants[clip["actor_id"], clip["sentence_id"], clip["intensity"]][clip["emotion"]] = name

    selected = {}
    actors, sentences, strata = Counter(), Counter(), Counter()
    actor_emotions = set()

    def add(name, group=""):
        clip = clips[name]
        selected[name] = group
        actors[clip["actor_id"]] += 1
        sentences[clip["sentence_id"]] += 1
        strata[clip["emotion"], clip["intensity"], clip["sex"]] += 1
        actor_emotions.add((clip["actor_id"], clip["emotion"]))

    # Keep the single-character X example under Unspecified.
    add("1040_ITH_SAD_X.wav")

    emotions = set(EMOTIONS.values())
    reserved_sentences = {"ITH"}
    for index, sex in enumerate(("Male", "Female", "Female"), 1):
        for (actor, sentence, level), by_emotion in variants.items():
            if actors[actor] or level != "Unspecified" or not emotions.issubset(by_emotion):
                continue
            if sentence in reserved_sentences or sentence == "IEO":
                continue
            if clips[next(iter(by_emotion.values()))]["sex"] != sex:
                continue
            reserved_sentences.add(sentence)
            for emotion in sorted(emotions):
                add(by_emotion[emotion], f"group_{index:02}")
            break
        else:
            raise ValueError(f"No matched group found: {index}")

    expressives = [emotion for emotion in EMOTIONS.values() if emotion != "neutral"]
    for emotion_index, emotion in enumerate([*expressives, "neutral"]):
        levels = ("Unspecified",) if emotion == "neutral" else LEVELS
        for level_index, level in enumerate(levels):
            for sex_index, sex in enumerate(SEXES):
                key = emotion, level, sex
                quota = 10 if emotion == "neutral" else 2 + int(
                    sex_index == (emotion_index + level_index) % 2
                )
                while strata[key] < quota:
                    name = min(
                        (
                            name for name in options[key]
                            if (clips[name]["actor_id"], emotion) not in actor_emotions
                        ),
                        key=lambda name: (
                            actors[clips[name]["actor_id"]],
                            sentences[clips[name]["sentence_id"]],
                        ),
                    )
                    add(name)

    if len(selected) != 120 or len(sentences) != 12:
        raise ValueError("Expected 120 selected clips covering all 12 sentences")
    if len(actor_emotions) != len(selected):
        raise ValueError("An actor has more than one clip in a single emotion")
    return selected


def select_audit(rows):
    audit = []
    actors = Counter()
    expressives = [emotion for emotion in EMOTIONS.values() if emotion != "neutral"]
    for index, emotion in enumerate(expressives):
        female_levels = {LEVELS[index % 4], LEVELS[(index + 1) % 4]}
        for level in LEVELS:
            sex = "Female" if level in female_levels else "Male"
            row = min(
                (
                    row for row in rows
                    if (row["emotion"], row["intensity"], row["sex"]) == (emotion, level, sex)
                ),
                key=lambda row: (actors[row["actor_id"]], bool(row["group_id"])),
            )
            audit.append(row)
            actors[row["actor_id"]] += 1
    for sex in SEXES:
        neutral = [row for row in rows if row["emotion"] == "neutral" and row["sex"] == sex]
        audit.extend(sorted(neutral, key=lambda row: (actors[row["actor_id"]], bool(row["group_id"])))[:2])
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA / "CREMA-D_20261128.tar")
    parser.add_argument("--output", type=Path, default=DATA / "cremad_eval_120_balanced")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    rng = random.Random(20261128)
    with tarfile.open(args.archive, "r:") as archive:
        clips = index_audio(archive)
        with archive.extractfile("CREMA-D/VideoDemographics.csv") as source:
            sexes = {row["ActorID"]: row["Sex"] for row in csv.DictReader(io.TextIOWrapper(source))}
        for clip in clips.values():
            clip["sex"] = sexes[clip["actor_id"]]
        selected = select_balanced(clips, rng)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / output.name
            staging.mkdir()
            export_dataset(archive, clips, selected, rng, staging, audit_selector=select_audit)
            staging.rename(output)


if __name__ == "__main__":
    main()
