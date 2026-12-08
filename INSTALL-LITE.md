# clipsai-lite — install on the Hetzner server

Speaker diarization (pyannote 4) + speaker-tracked 9:16 resizing from Clips AI.
Clip finding and transcription are removed. Everything installs from pinned,
hash-checked files with `--no-deps`, so pip never resolves anything on its own.

## What changed vs upstream ClipsAI (last upstream commit 2024-01-17)

- Removed `clip/`, `transcribe/` → no WhisperX (was installed from git HEAD), no
  sentence-transformers, no NLTK (downloaded data on every import).
- `mediapipe.solutions.face_mesh` (removed by MediaPipe after 0.10.21, and not
  installable next to pyannote 4 because of protobuf) replaced by
  `resize/face_landmarks.py`: the same 468-point `face_landmark.tflite`, run on
  LiteRT, SHA256-checked on load. Provenance: `clipsai/resize/models/README.md`.
- pyannote telemetry (`otel.pyannote.ai`, on by default in pyannote 4) is off unless
  `PYANNOTE_METRICS_ENABLED=true` is set. Hugging Face Hub telemetry off too.
- Diarizer accepts pyannote 4 `token=` and 3.x `use_auth_token=`, defaults to
  `pyannote/speaker-diarization-community-1`, and handles 4.x `DiarizeOutput` as
  well as 3.x `Annotation` results.

## Files

| File | Installed how |
|---|---|
| PyTorch CPU wheels (torch, torchvision, torchaudio, torchcodec) | from download.pytorch.org/whl/cpu, `--no-deps`, hashes recorded on first download |
| `requirements.lock` | `--no-deps --require-hashes` (every other dependency, incl. torch's own deps) |
| `requirements-nodeps.txt` | facenet-pytorch 2.6.0, `--no-deps --require-hashes` (its torch<2.3 pin is stale) |
| this repo | `--no-deps --no-build-isolation` |

Expected `pip check` output (intentional):
- `scenedetect requires opencv-python` → headless OpenCV is installed instead (both
  provide `cv2` and overwrite each other).
- `facenet-pytorch has requirement numpy<2 / Pillow<10.3 / torch<2.3 / torchvision<0.18`.

## System requirements

- Python 3.12, ffmpeg with shared libs (Ubuntu 24.04 `ffmpeg` package), `libmagic1`.
- Disk: about 2 GB for the venv, about 100 MB for models.
- Don't run diarization at the same time as renders or Whisper `medium.en`.

## Hugging Face

1. Create a fine-grained token with read access to public gated repos only.
2. Accept the terms on `pyannote/speaker-diarization-community-1` (the default
   pipeline; segmentation, embedding and PLDA models are all inside that repo).
   `pyannote/speaker-diarization-3.1` is listed as legacy (pyannote.audio 3.4.x);
   it can still be passed as `pipeline_id`, but needs its own terms accepted plus
   `pyannote/segmentation-3.0`.
3. Store it in `~/.config/clipping/hf.token` (mode 600). Never echo it.
4. After the first successful run, set `HF_HUB_OFFLINE=1` so models are only read
   from the local cache and can't change upstream.
