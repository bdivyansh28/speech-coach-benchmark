"""Generate a 5-second synthetic MP4 clip for pipeline testing.

Creates a 640×480, 25 FPS clip with:
  • A moving coloured rectangle (simulates a "face" region)
  • A sine-wave audio track (440 Hz tone) embedded via moviepy

Usage:
    python sample_videos/generate_test_clip.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUT_DIR = Path(__file__).parent
OUT_PATH = OUT_DIR / "test_sample.mp4"

WIDTH, HEIGHT = 640, 480
FPS = 25
DURATION_SEC = 5
TOTAL_FRAMES = FPS * DURATION_SEC

# ---------------------------------------------------------------------------
# Generate frames with OpenCV then encode with moviepy
# ---------------------------------------------------------------------------


def _make_frames():
    """Yield numpy RGB frames simulating a talking-head video."""
    import numpy as np

    for i in range(TOTAL_FRAMES):
        # Background gradient
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype="uint8")
        frame[:, :, 0] = 30   # dark-blue tint
        frame[:, :, 1] = 30
        frame[:, :, 2] = 60

        # Oscillating "face" rectangle (tracks a sinus motion for posture variation)
        t = i / FPS
        cx = int(WIDTH // 2 + 60 * (0.5 - 0.5 * __import__("math").cos(t)))
        cy = HEIGHT // 2
        x1, y1 = cx - 90, cy - 110
        x2, y2 = cx + 90, cy + 110

        # Skin-tone fill
        frame[max(0, y1) : y2, max(0, x1) : x2] = (200, 160, 120)

        # Eyes (approximate landmark positions)
        for ex, ey in [(cx - 30, cy - 20), (cx + 30, cy - 20)]:
            frame[ey - 8 : ey + 8, ex - 8 : ex + 8] = (40, 40, 180)

        # Mouth (open/close at ~2 Hz)
        mouth_open = int(12 * abs(__import__("math").sin(2 * t * 3.14159)))
        mx, my = cx, cy + 50
        frame[my : my + mouth_open + 2, mx - 25 : mx + 25] = (100, 60, 60)

        yield frame


def generate(output_path: Path = OUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Build silent video clip from frames ──────────────────────────────
    try:
        from moviepy import ImageSequenceClip, AudioClip  # moviepy ≥ 2
    except ImportError:
        from moviepy.editor import ImageSequenceClip, AudioClip  # moviepy 1.x

    import numpy as np

    frames = list(_make_frames())
    video_clip = ImageSequenceClip(frames, fps=FPS)

    # ── Build a 440 Hz sine-wave audio clip ──────────────────────────────
    sample_rate = 22050
    freq = 440.0

    def make_audio_frame(t):
        return np.sin(2 * np.pi * freq * t) * 0.5

    audio_clip = AudioClip(make_audio_frame, duration=DURATION_SEC, fps=sample_rate)
    video_clip = video_clip.with_audio(audio_clip)

    video_clip.write_videofile(
        str(output_path),
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        logger=None,
    )
    print(f"✅  Synthetic clip written → {output_path}")


if __name__ == "__main__":
    generate()
