"""Pydantic v2 schemas shared across the entire benchmark pipeline."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


# ── Low-level feature models ──────────────────────────────────────────────────

class AudioMetrics(BaseModel):
    """Acoustic and linguistic features extracted from the speech track."""

    transcript: str = Field(..., description="Raw ASR transcript of the audio.")
    wpm: float = Field(..., ge=0, description="Words per minute (speaking rate).")
    filler_count: int = Field(..., ge=0, description="Total filler word occurrences.")
    filler_density: float = Field(
        ..., ge=0, description="Filler words per 100 words spoken."
    )
    pitch_variance: float = Field(
        ..., ge=0, description="Standard deviation of fundamental frequency (Hz)."
    )
    duration_seconds: float = Field(
        ..., ge=0, description="Audio clip duration in seconds."
    )


class VisualMetrics(BaseModel):
    """Body-language and gaze features extracted from the video track."""

    eye_contact_ratio: float = Field(
        ..., ge=0.0, le=1.0, description="Fraction of frames with estimated eye contact."
    )
    posture_stability_score: float = Field(
        ..., ge=0.0, le=1.0, description="1 − normalised shoulder sway; higher is more stable."
    )
    frames_processed: int = Field(
        ..., ge=0, description="Number of video frames that were analysed."
    )


# ── Composite payload passed to agent runners ─────────────────────────────────

class MultimodalPayload(BaseModel):
    """Combined audio and visual metrics for a single presentation clip."""

    audio: AudioMetrics
    visual: VisualMetrics
    source_path: str = Field("", description="Originating video file path (optional).")


# ── Agent output model ────────────────────────────────────────────────────────

class AgentEvaluationOutput(BaseModel):
    """Structured coaching feedback produced by an agent framework run."""

    framework: str = Field(..., description="Name of the agent framework used.")
    speech_content_feedback: str = Field(
        ..., description="Feedback on vocabulary, structure, and clarity."
    )
    prosody_feedback: str = Field(
        ..., description="Feedback on speaking rate, filler words, and pitch variation."
    )
    visual_cues_feedback: str = Field(
        ..., description="Feedback on gaze, posture, and body language."
    )
    overall_summary: str = Field(
        ..., description="Synthesised coaching summary from the master agent."
    )
    raw_tokens: int = Field(0, ge=0, description="Total LLM tokens consumed (if tracked).")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Framework-specific extra information."
    )


# ── Benchmark record written to CSV ──────────────────────────────────────────

class BenchmarkRecord(BaseModel):
    """One row of benchmark results for a single framework run."""

    framework: str
    latency_seconds: float = Field(..., ge=0)
    peak_memory_mb: float = Field(..., ge=0)
    token_count: int = Field(..., ge=0)
    hallucination_rate: float = Field(..., ge=0.0, le=1.0)
    run_timestamp: str = Field(..., description="ISO-8601 timestamp of the run.")
    mock_mode: bool = Field(False, description="True when no live API key was used.")
