"""Audio feature extraction: ASR transcription (English/Hindi/Hinglish), WPM, filler words, pitch variance.

Dependencies: moviepy, faster-whisper, librosa, numpy, soundfile
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import librosa
import numpy as np

from pipeline.schema import AudioMetrics

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ENGLISH_FILLERS: set[str] = {
    "um", "uh", "ah", "er", "like", "you know", "so", "basically",
    "literally", "right", "okay", "well", "actually", "i mean",
}

# Common Devanagari & Romanized Hinglish discourse fillers
HINDI_FILLERS: set[str] = {
    "मतलब", "तो", "वो", "अच्छा", "यानी", "जैसे", "हम्म", "अरे", "देखिए",
    "एक तरह से", "कहीं न कहीं",
    "matlab", "toh", "woh", "achha", "accha", "yani", "jaise", "hmm",
}

FILLER_WORDS: set[str] = ENGLISH_FILLERS | HINDI_FILLERS

# Default to "base" (or "small") because "tiny" has high WER on Devanagari Hindi
_WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")


# ---------------------------------------------------------------------------
# Audio extraction helpers
# ---------------------------------------------------------------------------

def _extract_audio_track(video_path: str) -> str:
    """Extract the audio track from *video_path* to a temporary WAV file.

    Returns the path to the WAV file; caller is responsible for deleting it.
    """
    try:
        from moviepy import VideoFileClip  # type: ignore
    except ImportError:
        from moviepy.editor import VideoFileClip  # type: ignore

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()

    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        raise ValueError(f"No audio track found in video: {video_path}")
    clip.audio.write_audiofile(tmp.name, logger=None)
    clip.close()
    return tmp.name


def _transcribe(audio_path: str, language: str | None = None) -> tuple[str, float, str]:
    """Return (transcript, duration_seconds, detected_language) using faster-whisper.

    Pass ``language=None`` for automatic English/Hindi detection, or ``"hi"`` / ``"en"``.
    """
    import soundfile as sf
    from faster_whisper import WhisperModel  # type: ignore

    data, sr = sf.read(audio_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)

    # Use device='cpu' to prevent missing cublas64_12.dll crashes when CUDA is not present
    model = WhisperModel(_WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    # Gentle multilingual initial prompt improves Devanagari & Hinglish punctuation/accuracy
    prompt_hint = (
        "This is a speech presentation in English or Hindi. "
        "यह एक हिंदी और अंग्रेजी प्रस्तुति है।"
    )
    segments, info = model.transcribe(
        data,
        language=language,
        beam_size=2,
        initial_prompt=prompt_hint,
        vad_filter=True,
    )
    text = " ".join(seg.text.strip() for seg in segments)
    detected_lang = getattr(info, "language", language or "unknown")
    return text.strip(), info.duration, detected_lang


def _compute_wpm(transcript: str, duration_seconds: float) -> float:
    """Words per minute from raw transcript and duration (works for both Latin & Devanagari)."""
    if duration_seconds <= 0:
        return 0.0
    # Strip Hindi danda (।) and standard punctuation before splitting
    cleaned = re.sub(r"[।,.!?;:\"'()\-]+", " ", transcript)
    words = [w for w in cleaned.split() if w.strip()]
    return len(words) / (duration_seconds / 60.0)


def _count_fillers(transcript: str) -> tuple[int, float]:
    """Return (filler_count, filler_density_per_100_words) across English & Hindi fillers."""
    lowered = transcript.lower()
    count = 0
    for filler in FILLER_WORDS:
        # Unicode-safe word boundary check (handles both ASCII and Devanagari scripts)
        pattern = r"(?<!\w)" + re.escape(filler.lower()) + r"(?!\w)"
        count += len(re.findall(pattern, lowered, flags=re.UNICODE))

    cleaned = re.sub(r"[।,.!?;:\"'()\-]+", " ", transcript)
    total_words = len([w for w in cleaned.split() if w.strip()])
    density = (count / total_words * 100) if total_words > 0 else 0.0
    return count, round(density, 2)


def _pitch_variance(audio_path: str) -> float:
    """Standard deviation of the fundamental frequency (F0) in Hz."""
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    f0, _voiced_flag, _voiced_probs = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
    )
    voiced = f0[~np.isnan(f0)]
    return float(np.std(voiced)) if voiced.size > 0 else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_audio_metrics(video_path: str, language: str | None = None) -> AudioMetrics:
    """Extract all audio-based soft-skill metrics from *video_path*.

    Parameters
    ----------
    video_path:
        Path to the input video file.
    language:
        Optional ISO language code (``"en"``, ``"hi"``). Defaults to ``None`` (auto-detect).
    """
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    wav_path = _extract_audio_track(video_path)
    try:
        transcript, duration, _detected_lang = _transcribe(wav_path, language=language)
        wpm = _compute_wpm(transcript, duration)
        filler_count, filler_density = _count_fillers(transcript)
        pvar = _pitch_variance(wav_path)
    finally:
        Path(wav_path).unlink(missing_ok=True)

    return AudioMetrics(
        transcript=transcript,
        wpm=round(wpm, 2),
        filler_count=filler_count,
        filler_density=filler_density,
        pitch_variance=round(pvar, 4),
        duration_seconds=round(duration, 2),
    )