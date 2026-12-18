import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from video_studio import probe, render, run


class VideoStudioTests(unittest.TestCase):
    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "existing.mp4"
            output.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                render([{}], output, self.fail)
            self.assertEqual(output.read_bytes(), b"keep")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_export_trimmed_video_and_audio_only_clip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "исходный клип.mp4"
            audio = root / "tone.wav"
            run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=128x96:r=25",
                "-t", "1", "-threads", "1", str(video))
            run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440",
                "-t", "1", str(audio))
            clips = [dict(file=str(p), start=0.2, end=0.8) for p in (video, audio)]
            clips[0]["effect"] = "mono"
            clips[1]["effect"] = "fade"
            destination = root / "Проект #1"
            destination.mkdir()
            output = destination / "edit.mp4"
            render(clips, output, lambda _: None)
            duration, streams = probe(output)
            self.assertEqual(streams, {"audio", "video"})
            self.assertAlmostEqual(duration, 1.2, delta=0.2)
