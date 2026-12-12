import subprocess

from clipsai.media.video_file import VideoFile
from clipsai.resize.vid_proc import detect_scenes


def test_detect_scenes_finds_cuts_closer_than_frames_times_seconds(tmp_path):
    # three 1 s solid-colour shots at 25 fps -> cuts at 1.0 and 2.0.
    # Upstream passed 0.25 * 25 = 6.25 (float) to scenedetect, which >= 0.7 reads
    # as 6.25 SECONDS and returns no cuts at all.
    path = str(tmp_path / "cuts.mp4")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=red:s=320x240:r=25:d=1",
         "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=25:d=1",
         "-f", "lavfi", "-i", "color=c=green:s=320x240:r=25:d=1",
         "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0,format=yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", path],
        check=True,
    )
    cuts = detect_scenes(VideoFile(path), 0.25)
    assert [round(c, 1) for c in cuts] == [1.0, 2.0]
