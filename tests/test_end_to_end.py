"""End-to-end pytest suite.

Tests cover:
  • Schema validation (Pydantic v2 models)
  • Filler-word extraction logic (no heavy deps needed)
  • Mock-mode runs for all three agent runners
  • BenchmarkRecord construction and CSV field alignment
  • Hallucination-rate heuristic

Run with:
    pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path regardless of how pytest is invoked
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from pipeline.schema import (
    AudioMetrics,
    BenchmarkRecord,
    MultimodalPayload,
    VisualMetrics,
    AgentEvaluationOutput,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_audio() -> AudioMetrics:
    return AudioMetrics(
        transcript=(
            "Good morning. Um, today I want to talk about machine learning. "
            "You know, like, it's really changing everything."
        ),
        wpm=135.0,
        filler_count=4,
        filler_density=5.5,
        pitch_variance=20.3,
        duration_seconds=22.0,
    )


@pytest.fixture()
def sample_visual() -> VisualMetrics:
    return VisualMetrics(
        eye_contact_ratio=0.68,
        posture_stability_score=0.85,
        frames_processed=132,
    )


@pytest.fixture()
def sample_payload(sample_audio, sample_visual) -> MultimodalPayload:
    return MultimodalPayload(audio=sample_audio, visual=sample_visual, source_path="test")


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

class TestSchemas:
    def test_audio_metrics_valid(self, sample_audio):
        assert sample_audio.wpm == 135.0
        assert sample_audio.filler_count == 4
        assert 0 <= sample_audio.filler_density

    def test_audio_metrics_wpm_non_negative(self):
        with pytest.raises(Exception):
            AudioMetrics(
                transcript="test",
                wpm=-10.0,
                filler_count=0,
                filler_density=0.0,
                pitch_variance=0.0,
                duration_seconds=10.0,
            )

    def test_visual_metrics_valid(self, sample_visual):
        assert 0.0 <= sample_visual.eye_contact_ratio <= 1.0
        assert 0.0 <= sample_visual.posture_stability_score <= 1.0

    def test_visual_metrics_eye_contact_bounds(self):
        with pytest.raises(Exception):
            VisualMetrics(
                eye_contact_ratio=1.5,  # out of bounds
                posture_stability_score=0.8,
                frames_processed=100,
            )

    def test_multimodal_payload(self, sample_payload):
        assert sample_payload.audio is not None
        assert sample_payload.visual is not None
        assert sample_payload.source_path == "test"

    def test_agent_evaluation_output_defaults(self):
        out = AgentEvaluationOutput(
            framework="test",
            speech_content_feedback="good",
            prosody_feedback="ok",
            visual_cues_feedback="fine",
            overall_summary="summary",
        )
        assert out.raw_tokens == 0
        assert out.metadata == {}

    def test_benchmark_record_fields(self):
        import csv
        from benchmark.run_benchmarks import _CSV_FIELDNAMES

        rec = BenchmarkRecord(
            framework="agno",
            latency_seconds=1.23,
            peak_memory_mb=4.56,
            token_count=100,
            hallucination_rate=0.05,
            run_timestamp="2026-01-01T00:00:00+00:00",
            mock_mode=True,
        )
        dumped = rec.model_dump()
        for field in _CSV_FIELDNAMES:
            assert field in dumped, f"Missing CSV field: {field}"


# ---------------------------------------------------------------------------
# Filler word extraction (pure Python, no heavy deps)
# ---------------------------------------------------------------------------

class TestFillerExtraction:
    def test_filler_count_basic(self):
        from pipeline.audio_extractor import _count_fillers

        transcript = "Um, I like, you know, want to, uh, say something."
        count, density = _count_fillers(transcript)
        assert count >= 4

    def test_filler_density_zero_words(self):
        from pipeline.audio_extractor import _count_fillers

        count, density = _count_fillers("")
        assert count == 0
        assert density == 0.0

    def test_wpm_zero_duration(self):
        from pipeline.audio_extractor import _compute_wpm

        assert _compute_wpm("hello world", 0) == 0.0

    def test_wpm_calculation(self):
        from pipeline.audio_extractor import _compute_wpm

        # 60 words in 60 seconds = 60 WPM
        transcript = " ".join(["word"] * 60)
        wpm = _compute_wpm(transcript, 60.0)
        assert abs(wpm - 60.0) < 0.01


# ---------------------------------------------------------------------------
# Agent runner mock-mode tests
# ---------------------------------------------------------------------------

class TestAgnoRunnerMock:
    def test_mock_returns_output(self, sample_payload):
        import agents.agno_runner as runner

        out, timing = runner.run(sample_payload, force_mock=True)
        assert out.framework == "agno"
        assert len(out.speech_content_feedback) > 10
        assert len(out.prosody_feedback) > 10
        assert len(out.visual_cues_feedback) > 10
        assert len(out.overall_summary) > 10
        assert out.raw_tokens == 0
        assert timing["mock"] is True

    def test_mock_timing_non_negative(self, sample_payload):
        import agents.agno_runner as runner

        _, timing = runner.run(sample_payload, force_mock=True)
        assert timing["elapsed_seconds"] >= 0.0


class TestCrewAIRunnerMock:
    def test_mock_returns_output(self, sample_payload):
        import agents.crewai_runner as runner

        out, timing = runner.run(sample_payload, force_mock=True)
        assert out.framework == "crewai"
        assert len(out.overall_summary) > 10
        assert timing["mock"] is True

    def test_mock_metadata(self, sample_payload):
        import agents.crewai_runner as runner

        out, _ = runner.run(sample_payload, force_mock=True)
        assert out.metadata.get("mode") == "mock"


class TestLangGraphRunnerMock:
    def test_mock_returns_output(self, sample_payload):
        import agents.langgraph_runner as runner

        out, timing = runner.run(sample_payload, force_mock=True)
        assert out.framework == "langgraph"
        assert len(out.visual_cues_feedback) > 10
        assert timing["mock"] is True

    def test_mock_no_tokens(self, sample_payload):
        import agents.langgraph_runner as runner

        out, _ = runner.run(sample_payload, force_mock=True)
        assert out.raw_tokens == 0


# ---------------------------------------------------------------------------
# Benchmark hallucination heuristic
# ---------------------------------------------------------------------------

class TestHallucinationRate:
    def test_no_hedges(self):
        from benchmark.run_benchmarks import _hallucination_rate

        out = AgentEvaluationOutput(
            framework="test",
            speech_content_feedback="Vocabulary is clear and structured.",
            prosody_feedback="Speaking rate is within ideal range.",
            visual_cues_feedback="Eye contact is good.",
            overall_summary="Strong overall performance. Score: 8/10.",
        )
        assert _hallucination_rate(out) == 0.0

    def test_with_hedges(self):
        from benchmark.run_benchmarks import _hallucination_rate

        out = AgentEvaluationOutput(
            framework="test",
            speech_content_feedback="As an AI I cannot determine the quality.",
            prosody_feedback="I don't have access to audio.",
            visual_cues_feedback="I cannot determine eye contact.",
            overall_summary="Unfortunately I cannot provide a score.",
        )
        rate = _hallucination_rate(out)
        assert rate > 0.0

    def test_rate_bounded(self, sample_payload):
        from benchmark.run_benchmarks import _hallucination_rate
        import agents.agno_runner as runner

        out, _ = runner.run(sample_payload, force_mock=True)
        rate = _hallucination_rate(out)
        assert 0.0 <= rate <= 1.0


# ---------------------------------------------------------------------------
# Integration: all three runners on synthetic payload
# ---------------------------------------------------------------------------

class TestEndToEndMock:
    @pytest.mark.parametrize("runner_name,module_path", [
        ("agno", "agents.agno_runner"),
        ("crewai", "agents.crewai_runner"),
        ("langgraph", "agents.langgraph_runner"),
    ])
    def test_runner_completes(self, sample_payload, runner_name, module_path):
        import importlib

        module = importlib.import_module(module_path)
        out, timing = module.run(sample_payload, force_mock=True)

        assert out.framework == runner_name
        assert isinstance(out.speech_content_feedback, str)
        assert isinstance(out.prosody_feedback, str)
        assert isinstance(out.visual_cues_feedback, str)
        assert isinstance(out.overall_summary, str)
        assert isinstance(timing["elapsed_seconds"], float)
        assert timing["mock"] is True
