"""
Save diarization + scene changes for a video so the resizer can be re-run and
debugged elsewhere without Hugging Face access.

Usage:
    python tools/dump_diarization.py VIDEO.mp4 TOKEN_FILE

Writes VIDEO.diar.json next to the video. The token is never printed.
"""
import json
import sys
import time

import clipsai.diarize.pyannote as cdp
from clipsai.media.audiovideo_file import AudioVideoFile
from clipsai.resize.vid_proc import detect_scenes


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    video_path, token_file = sys.argv[1], sys.argv[2]
    with open(token_file) as f:
        token = f.read().strip()

    raw = {}
    to_annotation = cdp._to_annotation

    def capture(output):
        annotation = to_annotation(output)
        raw["turns"] = [
            {"start": round(seg.start, 3), "end": round(seg.end, 3), "speaker": label}
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]
        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        if exclusive is not None:
            raw["exclusive_turns"] = [
                {"start": round(seg.start, 3), "end": round(seg.end, 3), "speaker": label}
                for seg, _, label in exclusive.itertracks(yield_label=True)
            ]
        return annotation

    cdp._to_annotation = capture

    media = AudioVideoFile(video_path)
    t = time.time()
    diarizer = cdp.PyannoteDiarizer(auth_token=token, device="cpu")
    segments = diarizer.diarize(media, 1.5, 6)
    t_diar = time.time() - t
    t = time.time()
    scenes = detect_scenes(media, 0.25)
    t_scenes = time.time() - t

    out = {
        "video": video_path,
        "duration": media.get_duration(),
        "fps": media.get_frame_rate(),
        "width": media.get_width_pixels(),
        "height": media.get_height_pixels(),
        "pipeline": cdp.DEFAULT_PIPELINE,
        "diarize_seconds": round(t_diar, 1),
        "scenes_seconds": round(t_scenes, 1),
        "raw_turns": raw.get("turns"),
        "raw_exclusive_turns": raw.get("exclusive_turns"),
        "speaker_segments": segments,
        "scene_changes": scenes,
    }
    out_path = video_path.rsplit(".", 1)[0] + ".diar.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("diarize %.1fs, scenes %.1fs, %d segments, %d scene changes -> %s"
          % (t_diar, t_scenes, len(segments), len(scenes), out_path))


if __name__ == "__main__":
    main()
