"""
clipsai-lite smoke test: diarize + resize one video, print timings, render 9:16.

Usage:
    python tools/smoke_test.py VIDEO.mp4 TOKEN_FILE [OUT.mp4]

TOKEN_FILE holds a Hugging Face read token (one line). The token is read from the
file and never printed. If VIDEO.diar.json (from tools/dump_diarization.py)
exists, its speaker segments are reused and diarization is skipped.
"""
import json
import os
import sys
import time

from clipsai.diarize.pyannote import PyannoteDiarizer
from clipsai.media.audiovideo_file import AudioVideoFile
from clipsai.media.editor import MediaEditor
from clipsai.resize.resizer import Resizer
from clipsai.resize.vid_proc import detect_scenes
from pyannote.audio.telemetry.metrics import is_metrics_enabled


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    video_path, token_file = sys.argv[1], sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else video_path.rsplit(".", 1)[0] + "_9x16.mp4"
    with open(token_file) as f:
        token = f.read().strip()

    print("pyannote telemetry enabled:", is_metrics_enabled())
    media = AudioVideoFile(video_path)
    media.assert_has_audio_stream()
    media.assert_has_video_stream()
    duration = media.get_duration()
    print("video duration: %.1fs" % duration)

    cached = video_path.rsplit(".", 1)[0] + ".diar.json"
    if os.path.exists(cached):
        with open(cached) as f:
            segments = json.load(f)["speaker_segments"]
        print("diarize: reused", cached)
    else:
        t = time.time()
        segments = PyannoteDiarizer(auth_token=token, device="cpu").diarize(media, 1.5, 6)
        t_diar = time.time() - t
        print("diarize: %.1fs (%.2fx realtime)" % (t_diar, t_diar / duration))
    speakers = sorted({s for seg in segments for s in seg["speakers"]})
    print("speaker segments: %d, speakers %s" % (len(segments), speakers))

    t = time.time()
    scenes = detect_scenes(media, 0.25)
    print("scenes: %.1fs, %d changes" % (time.time() - t, len(scenes)))

    t = time.time()
    resizer = Resizer(device="cpu")
    crops = resizer.resize(media, segments, scenes, aspect_ratio=(9, 16))
    resizer.cleanup()
    print("resize: %.1fs, crop %dx%d, %d crop segments"
          % (time.time() - t, crops.crop_width, crops.crop_height, len(crops.segments)))

    with open(out_path.rsplit(".", 1)[0] + ".crops.json", "w") as f:
        json.dump(crops.to_dict(), f, indent=2)

    t = time.time()
    MediaEditor().resize_video(
        original_video_file=media,
        resized_video_file_path=out_path,
        width=crops.crop_width,
        height=crops.crop_height,
        segments=crops.to_dict()["segments"],
        overwrite=True,
    )
    print("render: %.1fs -> %s" % (time.time() - t, out_path))


if __name__ == "__main__":
    main()
