"""LangGraph-based multi-agent runner for speech coaching.

Graph topology:
  START → speech_node → prosody_node → visual_node → master_node → END

Supports:
  • Live mode  – uses ChatGroq or ChatOpenAI via langchain-groq / langchain-openai.
  • Mock mode  – returns deterministic stub responses when no API key is set.
"""

from __future__ import annotations

import os
import time
from typing import Any, TypedDict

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

FRAMEWORK_NAME = "langgraph"

# ---------------------------------------------------------------------------
# Shared graph state schema
# ---------------------------------------------------------------------------

class CoachingState(TypedDict, total=False):
    payload: MultimodalPayload
    speech_feedback: str
    prosody_feedback: str
    visual_feedback: str
    master_summary: str
    total_tokens: int


# ---------------------------------------------------------------------------
# Mock stubs
# ---------------------------------------------------------------------------

_MOCK_SPEECH = (
    "• [LangGraph] Vocabulary is well-matched to a professional audience.\n"
    "• Three-part narrative structure detected: strong opening, solid body.\n"
    "• Conclusion lacks a clear call-to-action; add one final takeaway.\n"
    "• Use active voice more consistently to increase directness."
)

_MOCK_PROSODY = (
    "• [LangGraph] Rate is slightly fast; consider 10 WPM reduction at complex points.\n"
    "• Filler density is elevated; substitute fillers with intentional pauses.\n"
    "• Pitch variance is low; rise at question marks and fall at statements.\n"
    "• Use a metronome app during practice to build rate awareness."
)

_MOCK_VISUAL = (
    "• [LangGraph] Eye-contact ratio needs improvement; aim for 70%+ on camera.\n"
    "• Posture is stable — minimal shoulder sway is a strong foundation.\n"
    "• Nod gently when transitioning topics to signal comprehension.\n"
    "• Avoid looking down at notes; memorise key phrases for fluency."
)

_MOCK_SUMMARY = (
    "[LangGraph] Strengths: clear structure, stable posture, appropriate vocabulary.\n"
    "Improvements: reduce filler words, increase eye contact, expand pitch range.\n"
    "Overall score: 7.0/10 — you demonstrate competence; refine delivery details."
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
# Live LangGraph run
# ---------------------------------------------------------------------------

def _get_api_keys() -> tuple[str, str]:
    groq = os.getenv("GROQ_API_KEY", "").strip()
    openai = os.getenv("OPENAI_API_KEY", "").strip()
    if groq.startswith("gsk_REPLACE") or "REPLACE_ME" in groq:
        groq = ""
    if openai.startswith("sk-REPLACE") or "REPLACE_ME" in openai:
        openai = ""
    return groq, openai


def _get_llm():
    """Return a ChatGroq or ChatOpenAI instance from available env keys."""
    groq_key, openai_key = _get_api_keys()
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        from langchain_groq import ChatGroq  # type: ignore
        return ChatGroq(model="openai/gpt-oss-20b", api_key=groq_key, temperature=0.3)
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
        from langchain_openai import ChatOpenAI  # type: ignore
        return ChatOpenAI(model="gpt-4o-mini", api_key=openai_key, temperature=0.3)
    raise EnvironmentError("No LLM API key found; set GROQ_API_KEY or OPENAI_API_KEY.")


def _llm_call(llm, system: str, user: str) -> tuple[str, int]:
    from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    response = llm.invoke(messages)

    tokens = 0
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        tokens = usage_meta.get("total_tokens", 0) or (
            (usage_meta.get("input_tokens", 0) or 0)
            + (usage_meta.get("output_tokens", 0) or 0)
        )
    if not tokens:
        resp_meta = getattr(response, "response_metadata", {}) or {}
        token_usage = resp_meta.get("token_usage", {}) or {}
        tokens = token_usage.get("total_tokens", 0) or 0

    content = response.content if isinstance(response.content, str) else str(response.content)
    return content, int(tokens)


def _build_graph(payload: MultimodalPayload):
    """Build and compile the LangGraph coaching graph."""
    from langgraph.graph import StateGraph, START, END  # type: ignore

    llm = _get_llm()
    a = payload.audio
    v = payload.visual

    def speech_node(state: CoachingState) -> CoachingState:
        fb, tok = _llm_call(
            llm,
            SPEECH_CONTENT_SYSTEM,
            build_speech_content_prompt(a.transcript, a.duration_seconds),
        )
        return {"speech_feedback": fb, "total_tokens": state.get("total_tokens", 0) + tok}

    def prosody_node(state: CoachingState) -> CoachingState:
        fb, tok = _llm_call(
            llm,
            PROSODY_SYSTEM,
            build_prosody_prompt(a.wpm, a.filler_count, a.filler_density, a.pitch_variance, a.duration_seconds),
        )
        return {"prosody_feedback": fb, "total_tokens": state.get("total_tokens", 0) + tok}

    def visual_node(state: CoachingState) -> CoachingState:
        fb, tok = _llm_call(
            llm,
            VISUAL_CUES_SYSTEM,
            build_visual_cues_prompt(v.eye_contact_ratio, v.posture_stability_score, v.frames_processed),
        )
        return {"visual_feedback": fb, "total_tokens": state.get("total_tokens", 0) + tok}

    def master_node(state: CoachingState) -> CoachingState:
        fb, tok = _llm_call(
            llm,
            MASTER_SYSTEM,
            build_master_prompt(
                state.get("speech_feedback", ""),
                state.get("prosody_feedback", ""),
                state.get("visual_feedback", ""),
            ),
        )
        return {"master_summary": fb, "total_tokens": state.get("total_tokens", 0) + tok}

    builder: StateGraph = StateGraph(CoachingState)
    builder.add_node("speech", speech_node)
    builder.add_node("prosody", prosody_node)
    builder.add_node("visual", visual_node)
    builder.add_node("master", master_node)

    builder.add_edge(START, "speech")
    builder.add_edge("speech", "prosody")
    builder.add_edge("prosody", "visual")
    builder.add_edge("visual", "master")
    builder.add_edge("master", END)

    return builder.compile()


def _live_run(payload: MultimodalPayload) -> AgentEvaluationOutput:
    graph = _build_graph(payload)
    initial_state: CoachingState = {"payload": payload, "total_tokens": 0}
    final_state: CoachingState = graph.invoke(initial_state)

    return AgentEvaluationOutput(
        framework=FRAMEWORK_NAME,
        speech_content_feedback=final_state.get("speech_feedback", ""),
        prosody_feedback=final_state.get("prosody_feedback", ""),
        visual_cues_feedback=final_state.get("visual_feedback", ""),
        overall_summary=final_state.get("master_summary", ""),
        raw_tokens=final_state.get("total_tokens", 0),
        metadata={"mode": "live", "backend": "langgraph"},
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    payload: MultimodalPayload,
    *,
    force_mock: bool = False,
) -> tuple[AgentEvaluationOutput, dict[str, Any]]:
    """Run the LangGraph coaching pipeline."""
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
            print(f"[LangGraph live_run error]: {exc}")
            result = _mock_run(payload)
            result.metadata["live_error"] = str(exc)
            use_mock = True
    elapsed = time.perf_counter() - t0

    return result, {"elapsed_seconds": elapsed, "mock": use_mock}