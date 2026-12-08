"""CrewAI-based multi-agent runner for speech coaching.

Supports:
  • Live mode  – uses a Groq or OpenAI LLM through CrewAI's LLM wrapper.
  • Mock mode  – returns deterministic stub responses when no API key is set.
"""

from __future__ import annotations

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
)

FRAMEWORK_NAME = "crewai"

# ---------------------------------------------------------------------------
# Mock stubs (identical wording as agno_runner with [CrewAI] tag)
# ---------------------------------------------------------------------------

_MOCK_SPEECH = (
    "• [CrewAI] Vocabulary is clear and appropriate for a broad audience.\n"
    "• Structure follows introduction → body → conclusion effectively.\n"
    "• Several sentences exceed 25 words; consider splitting for clarity.\n"
    "• Add signposting phrases ('First...', 'In summary...') between sections."
)

_MOCK_PROSODY = (
    "• [CrewAI] Speaking rate is acceptable; aim to slow down during key points.\n"
    "• Filler word frequency is above the recommended threshold of 2 per 100 words.\n"
    "• Pitch variation is limited; use deliberate pauses for dramatic effect.\n"
    "• Practice shadow-reading TED talks to internalise dynamic intonation."
)

_MOCK_VISUAL = (
    "• [CrewAI] Eye contact falls below 70%; set a visual anchor at lens level.\n"
    "• Shoulder sway detected; plant feet firmly and minimise lateral movement.\n"
    "• Gesture with purpose: open palms reinforce honesty and openness.\n"
    "• Record practice sessions to self-review body language patterns."
)

_MOCK_SUMMARY = (
    "[CrewAI] Strengths: coherent structure, controlled breathing, steady hands.\n"
    "Improvements: filler reduction, sustained eye contact, greater pitch range.\n"
    "Overall score: 6.8/10 — with targeted practice you can reach 8+ quickly."
)


def _mock_run(payload: MultimodalPayload) -> AgentEvaluationOutput:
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
# API key & LLM builders
# ---------------------------------------------------------------------------

def _get_api_keys() -> tuple[str, str]:
    groq = os.getenv("GROQ_API_KEY", "").strip()
    openai = os.getenv("OPENAI_API_KEY", "").strip()
    if groq.startswith("gsk_REPLACE") or "REPLACE_ME" in groq:
        groq = ""
    if openai.startswith("sk-REPLACE") or "REPLACE_ME" in openai:
        openai = ""
    return groq, openai


def _build_llm():
    """Return a CrewAI-compatible LLM object from available env keys."""
    groq_key, openai_key = _get_api_keys()

    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        try:
            from crewai import LLM  # type: ignore
            return LLM(model="groq/openai/gpt-oss-20b", api_key=groq_key, temperature=0.3)
        except ImportError:
            from langchain_groq import ChatGroq  # type: ignore
            return ChatGroq(model="openai/gpt-oss-20b", api_key=groq_key, temperature=0.3)

    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
        try:
            from crewai import LLM  # type: ignore
            return LLM(model="gpt-4o-mini", api_key=openai_key, temperature=0.3)
        except ImportError:
            from langchain_openai import ChatOpenAI  # type: ignore
            return ChatOpenAI(model="gpt-4o-mini", api_key=openai_key, temperature=0.3)

    raise EnvironmentError("No LLM API key found; set GROQ_API_KEY or OPENAI_API_KEY.")


def _extract_crew_tokens(crew_output: Any) -> int:
    """Extract total tokens across CrewAI UsageMetrics objects or dicts."""
    usage = getattr(crew_output, "token_usage", None)
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(
            usage.get("total_tokens", 0)
            or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0))
        )
    return int(
        getattr(usage, "total_tokens", 0)
        or (
            (getattr(usage, "prompt_tokens", 0) or 0)
            + (getattr(usage, "completion_tokens", 0) or 0)
        )
    )


# ---------------------------------------------------------------------------
# Live CrewAI run
# ---------------------------------------------------------------------------

def _live_run(payload: MultimodalPayload) -> AgentEvaluationOutput:
    from crewai import Agent, Task, Crew, Process  # type: ignore

    llm = _build_llm()
    a = payload.audio
    v = payload.visual

    # ── Agents ──────────────────────────────────────────────────────────────
    speech_agent = Agent(
        role="Speech Content Coach",
        goal="Evaluate vocabulary, structure, and clarity of spoken content.",
        backstory=SPEECH_CONTENT_SYSTEM,
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    prosody_agent = Agent(
        role="Prosody & Pitch Coach",
        goal="Evaluate speaking rate, filler words, and pitch variation.",
        backstory=PROSODY_SYSTEM,
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    visual_agent = Agent(
        role="Visual Cues Coach",
        goal="Evaluate eye contact and posture stability.",
        backstory=VISUAL_CUES_SYSTEM,
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    master_agent = Agent(
        role="Master Synthesizer Coach",
        goal="Synthesise specialist feedback into a holistic coaching report.",
        backstory=MASTER_SYSTEM,
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    # ── Tasks ────────────────────────────────────────────────────────────────
    t_speech = Task(
        description=build_speech_content_prompt(a.transcript, a.duration_seconds),
        agent=speech_agent,
        expected_output="3-4 bullet points of speech content feedback.",
    )
    t_prosody = Task(
        description=build_prosody_prompt(
            a.wpm, a.filler_count, a.filler_density, a.pitch_variance, a.duration_seconds
        ),
        agent=prosody_agent,
        expected_output="3-4 bullet points of prosody coaching feedback.",
    )
    t_visual = Task(
        description=build_visual_cues_prompt(
            v.eye_contact_ratio, v.posture_stability_score, v.frames_processed
        ),
        agent=visual_agent,
        expected_output="3-4 bullet points of visual cues coaching feedback.",
    )
    t_master = Task(
        description=(
            "Synthesise the specialist feedback from the three domain coaches "
            "(speech content, prosody, and visual cues) into a holistic coaching plan. "
            "List top-3 strengths, top-3 improvement areas, and give an overall score out of 10."
        ),
        agent=master_agent,
        context=[t_speech, t_prosody, t_visual],
        expected_output="Synthesised coaching report with strengths, improvements, and score.",
    )

    crew = Crew(
        agents=[speech_agent, prosody_agent, visual_agent, master_agent],
        tasks=[t_speech, t_prosody, t_visual, t_master],
        process=Process.sequential,
        verbose=False,
    )

    crew_output = crew.kickoff()

    # Extract individual task outputs
    task_outputs = getattr(crew_output, "tasks_output", [])

    def _safe_get(idx: int) -> str:
        try:
            return str(task_outputs[idx].raw)
        except (IndexError, AttributeError):
            return str(crew_output)

    total_tokens = _extract_crew_tokens(crew_output)

    return AgentEvaluationOutput(
        framework=FRAMEWORK_NAME,
        speech_content_feedback=_safe_get(0),
        prosody_feedback=_safe_get(1),
        visual_cues_feedback=_safe_get(2),
        overall_summary=_safe_get(3),
        raw_tokens=total_tokens,
        metadata={"mode": "live", "backend": "crewai"},
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    payload: MultimodalPayload,
    *,
    force_mock: bool = False,
) -> tuple[AgentEvaluationOutput, dict[str, Any]]:
    """Run the CrewAI coaching pipeline."""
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
            print(f"[CrewAI live_run error]: {exc}")
            result = _mock_run(payload)
            result.metadata["live_error"] = str(exc)
            use_mock = True
    elapsed = time.perf_counter() - t0

    return result, {"elapsed_seconds": elapsed, "mock": use_mock}