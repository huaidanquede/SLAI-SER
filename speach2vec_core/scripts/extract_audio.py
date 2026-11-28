"""Extract 16 kHz mono PCM WAV files from a directory of videos."""
from __future__ import annotations

import argparse
import csv
import subprocess
from collections import Counter
from pathlib import Path


def extract_one(video: Path, output: Path, ffmpeg_bin: str = "ffmpeg") -> tuple[bool, str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 44:
        return True, "exists"
    command = [
        ffmpeg_bin, "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
        "-ar", "16000", "-sample_fmt", "s16", str(output),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        return False, str(exc)
    if completed.returncode != 0 or not output.exists() or output.stat().st_size <= 44:
        if output.exists():
            output.unlink()
        return False, completed.stderr.strip() or f"ffmpeg exit code {completed.returncode}"
    return True, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    args = parser.parse_args()

    if not args.video_dir.is_dir():
        raise SystemExit(f"Video directory does not exist: {args.video_dir.resolve()}")
    videos = sorted(p for p in args.video_dir.rglob("*") if p.suffix.lower() in {".mp4", ".avi"})
    if not videos:
        files = [path for path in args.video_dir.rglob("*") if path.is_file()]
        extensions = Counter(path.suffix.lower() or "[no extension]" for path in files)
        summary = ", ".join(f"{extension}: {count}" for extension, count in sorted(extensions.items())) or "no files found"
        raise SystemExit(
            f"No .mp4 or .avi files found under {args.video_dir.resolve()}. "
            f"Files discovered: {summary}. Check the dataset directory or video extensions."
        )
    damaged: list[dict[str, str]] = []
    converted = 0
    skipped = 0
    for video in videos:
        output = args.audio_dir / f"{video.stem}.wav"
        ok, status = extract_one(video, output, args.ffmpeg_bin)
        if status == "exists":
            skipped += 1
        elif ok:
            converted += 1
        else:
            damaged.append({"video_path": str(video), "reason": status})
            print(f"[bad] {video}: {status}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["video_path", "reason"])
            writer.writeheader()
            writer.writerows(damaged)
    print(f"videos={len(videos)} converted={converted} skipped={skipped} damaged={len(damaged)}")


if __name__ == "__main__":
    main()
