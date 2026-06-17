# Your Own Free Transcriber (Windows)

No subscriptions, no per-minute fees, no uploading your audio anywhere. This
uses OpenAI's Whisper speech-recognition model, running locally on your PC
through a fast library called `faster-whisper`. You download the model
once, then it works forever, offline, for free.

There are two tools:
- `transcribe_file.py` — turn an audio/video file into text, SRT, or VTT subtitles
- `transcribe_live.py` — transcribe your microphone in real time as you speak

---

## 1. One-time setup

### Install Python
If you don't already have it: get Python 3.10+ from python.org. During
install, **tick "Add Python to PATH"**.

### Install ffmpeg
Needed so the file transcriber can read mp3/mp4/etc. Easiest way, open
PowerShell and run:
```
winget install ffmpeg
```
Close and reopen your terminal afterward so it picks up the new PATH entry.
(If `winget` isn't available, download a build from gyan.dev/ffmpeg/builds
and add the `bin` folder to your PATH manually.)

### Set up the project
In PowerShell, inside the folder where you saved these files:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
You'll need to run `venv\Scripts\activate` again each time you open a new
terminal to work on this.

---

## 2. Transcribing a file

```
python transcribe_file.py "C:\path\to\recording.mp3"
```

Useful options:
```
python transcribe_file.py meeting.mp4 --model medium --format srt
python transcribe_file.py interview.wav --language en --timestamps
python transcribe_file.py .\recordings --batch --format txt
```

- `--model` — `tiny` / `base` / `small` / `medium` / `large-v3`. Bigger =
  more accurate but slower. `small` is a good default on a normal laptop;
  `medium` if you want noticeably better accuracy and don't mind it being
  a few times slower.
- `--format` — `txt` (plain transcript), `srt` or `vtt` (subtitles with
  timestamps, droppable straight into a video editor).
- `--batch` — point it at a folder instead of one file to transcribe
  everything inside.
- The very first time you use a given model size, it downloads from
  Hugging Face (a few hundred MB to ~3GB depending on size) and caches it
  in `C:\Users\<you>\.cache\huggingface`. Every run after that is fully
  offline.

## 3. Live microphone transcription

```
python transcribe_live.py
```

It listens for a second to learn your room's background noise, then
prints text each time you finish a sentence and pause briefly. Press
`Ctrl+C` to stop — it saves everything to a timestamped `.txt` file.

If it's not picking up your mic, or you have more than one microphone:
```
python transcribe_live.py --list-devices
python transcribe_live.py --mic 1
```

If it's too sensitive to background noise (or not sensitive enough),
skip auto-calibration and set the threshold yourself:
```
python transcribe_live.py --threshold 0.02
```

## 4. If you have an NVIDIA GPU

CPU works fine for `tiny`/`base`/`small`. For real speed with `medium` or
`large-v3`, a GPU helps a lot. You'll need the CUDA Toolkit and cuDNN
installed, then run with:
```
python transcribe_file.py video.mp4 --model large-v3 --device cuda --compute-type float16
```
This part of the setup is the fiddliest piece on Windows — if you don't
need top-tier accuracy, CPU with `small` or `medium` is much simpler and
still quite good.

## Model size cheat sheet

| Model     | Relative speed | Accuracy           | Good for                          |
|-----------|-----------------|--------------------|------------------------------------|
| tiny      | fastest         | rough              | quick drafts, live captions        |
| base      | very fast       | decent             | casual notes                       |
| small     | fast            | good               | most everyday use (default)        |
| medium    | slower          | very good          | interviews, important transcripts  |
| large-v3  | slowest         | best               | publication-quality, tricky audio  |
