"""FastAPI application exposing two endpoints:

  POST /analyze     – accepts a video file upload, runs the full pipeline in
                      mock mode (or live if keys are present), and returns
                      agent coaching feedback from all three frameworks.

  GET  /benchmarks  – returns the latest benchmark CSV data as JSON.
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

# Ensure project root is importable when running with uvicorn from any cwd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from pipeline.schema import AgentEvaluationOutput, AudioMetrics, MultimodalPayload, VisualMetrics
import agents.agno_runner as agno_runner
import agents.crewai_runner as crewai_runner
import agents.langgraph_runner as langgraph_runner

BENCHMARK_CSV = Path(__file__).resolve().parents[1] / "benchmark" / "results.csv"

app = FastAPI(
    title="Speech Coach Benchmark API",
    description=(
        "Comparative Evaluation of Multi-Agent Frameworks for Automated "
        "Multimodal Soft-Skills and Speech Coaching"
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_live_key() -> bool:
    groq = os.getenv("GROQ_API_KEY", "").strip()
    openai = os.getenv("OPENAI_API_KEY", "").strip()
    has_groq = bool(groq and not groq.startswith("gsk_REPLACE") and "REPLACE_ME" not in groq)
    has_openai = bool(openai and not openai.startswith("sk-REPLACE") and "REPLACE_ME" not in openai)
    return has_groq or has_openai


def _extract_metrics(video_path: str) -> MultimodalPayload:
    """Try real extraction; fall back to stubs on import error."""
    try:
        from pipeline.audio_extractor import extract_audio_metrics
        from pipeline.visual_extractor import extract_visual_metrics

        audio = extract_audio_metrics(video_path)
        visual = extract_visual_metrics(video_path)
        return MultimodalPayload(audio=audio, visual=visual, source_path=video_path)
    except Exception as exc:
        # Return synthetic stub so the API remains functional without heavy deps
        stub_audio = AudioMetrics(
            transcript="[Extraction failed – stub data]",
            wpm=140.0,
            filler_count=5,
            filler_density=5.0,
            pitch_variance=25.0,
            duration_seconds=30.0,
        )
        stub_visual = VisualMetrics(
            eye_contact_ratio=0.65,
            posture_stability_score=0.80,
            frames_processed=150,
        )
        return MultimodalPayload(
            audio=stub_audio,
            visual=stub_visual,
            source_path=f"stub ({exc})",
        )


def _run_all_frameworks(
    payload: MultimodalPayload,
) -> dict[str, AgentEvaluationOutput]:
    force_mock = not _has_live_key()
    results: dict[str, AgentEvaluationOutput] = {}
    for name, module in [
        ("agno", agno_runner),
        ("crewai", crewai_runner),
        ("langgraph", langgraph_runner),
    ]:
        output, _ = module.run(payload, force_mock=force_mock)
        results[name] = output
    return results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post(
    "/analyze",
    summary="Upload a video and receive multi-framework coaching feedback.",
    response_class=JSONResponse,
)
async def analyze(video: UploadFile = File(...)) -> Any:
    """Accept a video file, extract audio/visual metrics, and run all three
    agent frameworks.  Returns structured coaching feedback per framework."""
    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await video.read())
        tmp_path = tmp.name

    try:
        payload = _extract_metrics(tmp_path)
        framework_outputs = _run_all_frameworks(payload)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return {
        "audio_metrics": payload.audio.model_dump(),
        "visual_metrics": payload.visual.model_dump(),
        "frameworks": {
            name: out.model_dump() for name, out in framework_outputs.items()
        },
        "mock_mode": not _has_live_key(),
    }


@app.get(
    "/benchmarks",
    summary="Return benchmark results from the most recent CSV run.",
    response_class=JSONResponse,
)
async def benchmarks() -> Any:
    """Read ``benchmark/results.csv`` and return its rows as a JSON list."""
    if not BENCHMARK_CSV.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "No benchmark results found. "
                "Run 'python -m benchmark.run_benchmarks' first."
            ),
        )

    with BENCHMARK_CSV.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    return {"count": len(rows), "records": rows}


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
