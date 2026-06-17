"""
transcribe_live.py
-------------------
Real-time microphone transcription using a free, local Whisper model
(via faster-whisper). Speak into your mic and see text appear as you
pause between sentences. No subscription, no per-minute fees, and your
audio never leaves your computer.

Examples:
    python transcribe_live.py
    python transcribe_live.py --model small --language en
    python transcribe_live.py --list-devices
    python transcribe_live.py --mic 1

Press Ctrl+C to stop. A full transcript is saved to a .txt file on exit.
"""

import argparse
import datetime
import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


SAMPLE_RATE = 16000
BLOCK_DURATION = 0.25          # seconds of audio captured per block
SILENCE_HANG_TIME = 0.7        # seconds of silence before an utterance is considered finished
MIN_UTTERANCE_DURATION = 0.4   # ignore blips shorter than this (coughs, clicks, etc.)
CALIBRATION_SECONDS = 1.0      # listen to ambient room noise briefly at startup


def calibrate_noise_floor(duration: float = CALIBRATION_SECONDS) -> float:
    print(f"Calibrating microphone for {duration:.0f}s - please stay quiet...")
    frames = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    rms = float(np.sqrt(np.mean(frames ** 2)))
    threshold = max(rms * 4, 0.01)   # speech should be noticeably louder than ambient noise
    print(f"   Noise floor RMS={rms:.4f} -> speech threshold set to {threshold:.4f}")
    return threshold


def main():
    parser = argparse.ArgumentParser(description="Free real-time microphone transcription.")
    parser.add_argument("--model", default="small",
                         choices=["tiny", "base", "small", "medium", "large-v3"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--language", default=None, help="Force a language code, e.g. 'en'")
    parser.add_argument("--threshold", type=float, default=None,
                         help="Manually set speech volume threshold (skips auto-calibration)")
    parser.add_argument("--mic", type=int, default=None,
                         help="Input device index (run with --list-devices to see options)")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    print(f"Loading '{args.model}' Whisper model on {args.device} ({args.compute_type})...")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    threshold = args.threshold if args.threshold is not None else calibrate_noise_floor()

    audio_q = queue.Queue()
    transcript_lines = []
    stop_event = threading.Event()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        audio_q.put(indata.copy().reshape(-1))

    def transcribe_segment(audio: np.ndarray):
        segments, _ = model.transcribe(audio, language=args.language, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text:
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            line = f"[{timestamp}] {text}"
            print(line)
            transcript_lines.append(line)

    def worker():
        """Consumes audio blocks, segments speech by silence, transcribes each utterance."""
        buffer = []
        silence_run = 0.0
        speaking = False

        while not stop_event.is_set():
            try:
                block = audio_q.get(timeout=0.5)
            except queue.Empty:
                continue

            block_rms = float(np.sqrt(np.mean(block ** 2)))
            is_loud = block_rms > threshold

            if is_loud:
                speaking = True
                silence_run = 0.0
                buffer.append(block)
            elif speaking:
                buffer.append(block)  # keep a little trailing audio for a natural cutoff
                silence_run += BLOCK_DURATION
                if silence_run >= SILENCE_HANG_TIME:
                    audio = np.concatenate(buffer)
                    duration = len(audio) / SAMPLE_RATE
                    buffer = []
                    speaking = False
                    silence_run = 0.0
                    if duration >= MIN_UTTERANCE_DURATION:
                        transcribe_segment(audio)

        # flush whatever's left when stopping
        if buffer:
            audio = np.concatenate(buffer)
            if len(audio) / SAMPLE_RATE >= MIN_UTTERANCE_DURATION:
                transcribe_segment(audio)

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    block_frames = int(BLOCK_DURATION * SAMPLE_RATE)
    print("\nListening... speak naturally, pause briefly between sentences. Press Ctrl+C to stop.\n")

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                             blocksize=block_frames, device=args.mic,
                             callback=audio_callback):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stop_event.set()
        worker_thread.join(timeout=5)

        if transcript_lines:
            out_name = f"live_transcript_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
            with open(out_name, "w", encoding="utf-8") as f:
                f.write("\n".join(transcript_lines))
            print(f"Full transcript saved -> {out_name}")
        else:
            print("No speech was transcribed.")


if __name__ == "__main__":
    main()
