"""
transcribe_file.py
-------------------
Transcribe audio or video files to text or subtitles using a free,
local Whisper model (via faster-whisper). The model downloads once
and is cached locally - no subscription, no per-minute fees, and
your files never leave your computer.

Examples:
    python transcribe_file.py myaudio.mp3
    python transcribe_file.py interview.mp4 --model small --format srt
    python transcribe_file.py podcast.wav --model medium --language en
    python transcribe_file.py ./recordings --batch --format txt

    # SPEED MODES (pick one):
    python transcribe_file.py video.mp4 --mode fast     # ~2-3x faster, very minor quality drop
    python transcribe_file.py video.mp4 --mode turbo    # ~4-5x faster, small quality drop
    python transcribe_file.py video.mp4 --mode quality  # best accuracy, slower (default)

Run `python transcribe_file.py --help` for all options.
"""

import argparse
import sys
import time
from pathlib import Path

from faster_whisper import WhisperModel


SUPPORTED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".wma",
    ".mp4", ".mkv", ".mov", ".avi", ".webm",
}

# Speed presets — tweak beam_size to balance speed vs accuracy.
# beam_size=5 → best accuracy, slowest (your current default)
# beam_size=2 → very close accuracy, noticeably faster
# beam_size=1 → greedy decoding, fastest, still good for clear audio
SPEED_PRESETS = {
    "quality": dict(beam_size=5, best_of=5,  temperature=0.0),
    "fast":    dict(beam_size=2, best_of=1,  temperature=0.0),
    "turbo":   dict(beam_size=1, best_of=1,  temperature=0.0),
}

def format_timestamp(seconds: float) -> str:
    """Convert seconds -> SRT/VTT style timestamp HH:MM:SS,mmm"""
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def transcribe_one(model: WhisperModel, input_path: Path, args) -> str:
    """Run transcription on a single file, return formatted text ready to save."""
    preset = SPEED_PRESETS[args.mode]
    print(f"\n-> Transcribing: {input_path.name}  [mode={args.mode}, beam={preset['beam_size']}]")
    start = time.time()

    segments, info = model.transcribe(
        str(input_path),
        language=args.language,
        beam_size=preset["beam_size"],
        best_of=preset["best_of"],
        temperature=preset["temperature"],
        vad_filter=True,                 # skips silence — already saves a lot of time
        vad_parameters=dict(
            min_silence_duration_ms=300, # shorter gaps still get skipped
            speech_pad_ms=200,
        ),
        word_timestamps=False,           # disable word-level timing unless you need it
        condition_on_previous_text=args.mode == "quality",  # helps accuracy but adds latency
    )

    detected_lang = info.language
    print(f"   Detected language: {detected_lang} (confidence {info.language_probability:.0%})")

    lines = []

    for i, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if not text:
            continue

        if args.format == "srt":
            lines.append(str(i))
            lines.append(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}")
            lines.append(text)
            lines.append("")
        elif args.format == "vtt":
            if i == 1:
                lines.append("WEBVTT\n")
            lines.append(f"{format_timestamp(seg.start).replace(',', '.')} --> "
                          f"{format_timestamp(seg.end).replace(',', '.')}")
            lines.append(text)
            lines.append("")
        else:
            prefix = f"[{seg.start:7.2f}s -> {seg.end:7.2f}s] " if args.timestamps else ""
            lines.append(f"{prefix}{text}")

    elapsed = time.time() - start
    audio_duration = info.duration
    ratio = audio_duration / elapsed if elapsed > 0 else 0
    print(f"   Done in {elapsed:.1f}s  (audio={audio_duration/60:.1f}min, "
          f"speed={ratio:.1f}x real-time)")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Free local transcription using Whisper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
SPEED MODES:
  quality  beam=5, slowest, best accuracy (your previous default)
  fast     beam=2, ~2x faster, barely noticeable accuracy drop
  turbo    beam=1, ~4x faster, good for clear audio

EXPECTED TIMES on CPU (small model, quality mode):
  1h audio  → ~40 min   fast mode → ~20 min   turbo → ~10 min
  2h video  → ~90 min   fast mode → ~45 min   turbo → ~22 min
  3h video  → ~90 min   fast mode → ~45 min   turbo → ~22 min
        """
    )
    parser.add_argument("input", help="Audio/video file, or a folder if --batch is used")
    parser.add_argument("--batch", action="store_true",
                         help="Treat 'input' as a folder and transcribe every supported file inside it")
    parser.add_argument("--model", default="small",
                         choices=["tiny", "base", "small", "medium", "large-v3"],
                         help="Model size: bigger = more accurate but slower (default: small)")
    parser.add_argument("--mode", default="quality",
                         choices=["quality", "fast", "turbo"],
                         help="Speed/accuracy trade-off (default: quality)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                         help="Use 'cuda' only if you have an NVIDIA GPU set up with CUDA")
    parser.add_argument("--compute-type", default="int8",
                         help="int8 (fastest on CPU), float16 (GPU), float32 (most precise)")
    parser.add_argument("--language", default=None,
                         help="Force a language code (e.g. 'en'); default auto-detects")
    parser.add_argument("--format", default="txt", choices=["txt", "srt", "vtt"],
                         help="Output format (default: txt)")
    parser.add_argument("--timestamps", action="store_true",
                         help="Include per-segment timestamps in txt output")
    parser.add_argument("--outdir", default=None,
                         help="Where to save transcripts (default: next to the source file)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Error: '{input_path}' does not exist.")

    if args.batch:
        if not input_path.is_dir():
            sys.exit(f"Error: '{input_path}' is not a folder, but --batch was given.")
        files = sorted(p for p in input_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        if not files:
            sys.exit(f"No supported audio/video files found in '{input_path}'.")
    else:
        files = [input_path]

    print(f"Loading '{args.model}' model on {args.device} ({args.compute_type})...")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    for f in files:
        text = transcribe_one(model, f, args)
        outdir = Path(args.outdir) if args.outdir else f.parent
        outdir.mkdir(parents=True, exist_ok=True)
        out_file = outdir / f"{f.stem}.{args.format}"
        out_file.write_text(text, encoding="utf-8")
        print(f"   Saved -> {out_file}")

    print("\nAll done.")


if __name__ == "__main__":
    main()