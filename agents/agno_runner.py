"""Agno-based multi-agent runner for speech coaching.

Supports:
  • Live mode  – uses a Groq or OpenAI LLM via the Agno Agent API.
  • Mock mode  – returns deterministic stub responses when no API key is set,
                 allowing the full pipeline to run without credentials.
"""

from __future__ import annotations

import inspect
import os
import time
from typing import Any

from pipeline.schema import AgentEvaluationOutput, MultimodalPayload
from agents.prompts import (
    SPEECH_CONTENT_SYSTEM,
    PROSODY_SYSTEM,
    VISUAL_CUES_SYSTEM,
    MASTER_SYSTEM,
    build_speech_content_prompt,
    build_prosody_prompt,
    build_visual_cues_prompt,
    build_master_prompt,
)

FRAMEWORK_NAME = "agno"

# ---------------------------------------------------------------------------
# Mock stubs
# ---------------------------------------------------------------------------

_MOCK_SPEECH = (
    "• Vocabulary is clear and accessible to a general audience.\n"
    "• The argument follows a logical three-part structure.\n"
    "• Some sentences are overly long; aim for ≤ 20 words per sentence.\n"
    "• [MOCK] Add a concrete call-to-action at the end."
)

_MOCK_PROSODY = (
    "• Speaking rate is within the ideal 120-160 WPM range.\n"
    "• Filler words detected; practise pausing instead of filling silence.\n"
    "• Pitch variance is moderate; vary tone more for emotional emphasis.\n"
    "• [MOCK] Record yourself and listen back to identify filler patterns."
)

_MOCK_VISUAL = (
    "• Eye-contact ratio is below target; look directly at the lens.\n"
    "• Posture is relatively stable; minor shoulder sway detected.\n"
    "• [MOCK] Use the 'triangle technique': alternate between three gaze points.\n"
    "• Keep shoulders back and feet shoulder-width apart for grounded stance."
)

_MOCK_SUMMARY = (
    "Strengths: clear vocabulary, logical structure, stable posture.\n"
    "Improvements: reduce filler words, increase eye contact, vary pitch.\n"
    "[MOCK] Overall score: 6.5/10 — solid foundation with focused areas to refine."
)


def _mock_run(payload: MultimodalPayload) -> AgentEvaluationOutput:
    """Return deterministic mock coaching output without hitting any LLM."""
    return AgentEvaluationOutput(
        framework=FRAMEWORK_NAME,
        speech_content_feedback=_MOCK_SPEECH,
        prosody_feedback=_MOCK_PROSODY,
        visual_cues_feedback=_MOCK_VISUAL,
        overall_summary=_MOCK_SUMMARY,
        raw_tokens=0,
        metadata={"mode": "mock"},
    )


# ---------------------------------------------------------------------------
# Live Agno run
# ---------------------------------------------------------------------------

def _get_api_keys() -> tuple[str, str]:
    groq = os.getenv("GROQ_API_KEY", "").strip()
    openai = os.getenv("OPENAI_API_KEY", "").strip()
    if groq.startswith("gsk_REPLACE") or "REPLACE_ME" in groq:
        groq = ""
    if openai.startswith("sk-REPLACE") or "REPLACE_ME" in openai:
        openai = ""
    return groq, openai


def _extract_agno_tokens(response: Any) -> int:
    """Extract total tokens across Agno v1 (usage) and Agno v2 (metrics) responses."""
    metrics = getattr(response, "metrics", None)
    if metrics is not None:
        if isinstance(metrics, dict):
            total = metrics.get("total_tokens", 0) or (
                (metrics.get("input_tokens", 0) or 0) + (metrics.get("output_tokens", 0) or 0)
            )
            if total:
                return int(total)
        else:
            total = getattr(metrics, "total_tokens", 0) or (
                (getattr(metrics, "input_tokens", 0) or 0) + (getattr(metrics, "output_tokens", 0) or 0)
            )
            if total:
                return int(total)

    usage = getattr(response, "usage", None)
    if usage is not None:
        if isinstance(usage, dict):
            return int(usage.get("total_tokens", 0) or 0)
        return int(getattr(usage, "total_tokens", 0) or 0)

    return 0


def _live_run(payload: MultimodalPayload) -> AgentEvaluationOutput:
    """Run the four-agent pipeline using Agno with a live LLM backend."""
    from agno.agent import Agent  # type: ignore
    from agno.models.groq import Groq  # type: ignore
    from agno.models.openai import OpenAIChat  # type: ignore

    groq_key, openai_key = _get_api_keys()

    if groq_key:
        model = Groq(id="openai/gpt-oss-20b", api_key=groq_key)
    elif openai_key:
        model = OpenAIChat(id="gpt-4o-mini", api_key=openai_key)
    else:
        raise EnvironmentError("No valid LLM API key found; set GROQ_API_KEY or OPENAI_API_KEY.")

    total_tokens = 0
    agent_params = inspect.signature(Agent.__init__).parameters

    def _call(system: str, user: str) -> tuple[str, int]:
        nonlocal total_tokens
        kwargs: dict[str, Any] = {"model": model, "markdown": False}
        if "instructions" in agent_params:
            kwargs["instructions"] = system
        elif "system_message" in agent_params:
            kwargs["system_message"] = system

        agent = Agent(**kwargs)
        response = agent.run(user)
        content = response.content if hasattr(response, "content") else str(response)
        tokens = _extract_agno_tokens(response)
        total_tokens += tokens
        return content, tokens

    a = payload.audio
    v = payload.visual

    sc_fb, _ = _call(SPEECH_CONTENT_SYSTEM, build_speech_content_prompt(a.transcript, a.duration_seconds))
    pr_fb, _ = _call(PROSODY_SYSTEM, build_prosody_prompt(a.wpm, a.filler_count, a.filler_density, a.pitch_variance, a.duration_seconds))
    vi_fb, _ = _call(VISUAL_CUES_SYSTEM, build_visual_cues_prompt(v.eye_contact_ratio, v.posture_stability_score, v.frames_processed))
    summary, _ = _call(MASTER_SYSTEM, build_master_prompt(sc_fb, pr_fb, vi_fb))

    return AgentEvaluationOutput(
        framework=FRAMEWORK_NAME,
        speech_content_feedback=sc_fb,
        prosody_feedback=pr_fb,
        visual_cues_feedback=vi_fb,
        overall_summary=summary,
        raw_tokens=total_tokens,
        metadata={"mode": "live", "backend": "agno"},
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    payload: MultimodalPayload,
    *,
    force_mock: bool = False,
) -> tuple[AgentEvaluationOutput, dict[str, Any]]:
    """Run the Agno coaching pipeline.

    Parameters
    ----------
    payload:
        Combined audio/visual feature payload.
    force_mock:
        If *True*, skip API key detection and return mock output.

    Returns
    -------
    (AgentEvaluationOutput, timing_dict)
        timing_dict contains ``elapsed_seconds`` for benchmarking.
    """
    groq_key, openai_key = _get_api_keys()
    has_key = bool(groq_key or openai_key)
    use_mock = force_mock or not has_key

    t0 = time.perf_counter()
    if use_mock:
        result = _mock_run(payload)
    else:
        try:
            result = _live_run(payload)
        except Exception as exc:
            print(f"[Agno live_run error]: {exc}")
            result = _mock_run(payload)
            result.metadata["live_error"] = str(exc)
            use_mock = True
    elapsed = time.perf_counter() - t0

    return result, {"elapsed_seconds": elapsed, "mock": use_mock}