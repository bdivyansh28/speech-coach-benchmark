"""Benchmark harness for all three agent frameworks.

Measures, for each framework:
  • Latency          – wall-clock seconds for one full pipeline run
  • Peak memory (MB) – tracemalloc peak allocated memory
  • Token count      – raw LLM tokens (0 in mock mode)
  • Hallucination rate – heuristic: fraction of feedback lines that contain
                         hedging phrases not grounded in the input metrics

Results are appended to ``benchmark/results.csv``.

Usage
-----
    python -m benchmark.run_benchmarks                   # mock mode (no keys)
    python -m benchmark.run_benchmarks --live            # live LLM (needs keys)
    python -m benchmark.run_benchmarks --runs 5          # repeat N times
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root on path when run as __main__
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from pipeline.schema import (
    AudioMetrics,
    BenchmarkRecord,
    MultimodalPayload,
    VisualMetrics,
)
import agents.agno_runner as agno_runner
import agents.crewai_runner as crewai_runner
import agents.langgraph_runner as langgraph_runner

RESULTS_CSV = Path(__file__).parent / "results.csv"

# ---------------------------------------------------------------------------
# Synthetic test payload (used when no real video is provided)
# ---------------------------------------------------------------------------

SYNTHETIC_PAYLOAD = MultimodalPayload(
    audio=AudioMetrics(
        transcript=(
            "Good morning everyone. Um, today I want to talk about, uh, the future "
            "of artificial intelligence and, like, how it impacts our daily lives. "
            "So basically, machine learning models are becoming more capable every year. "
            "You know, the key challenge is making sure these systems remain aligned "
            "with human values. I mean, this is really important for society."
        ),
        wpm=142.5,
        filler_count=7,
        filler_density=6.8,
        pitch_variance=28.4,
        duration_seconds=38.2,
    ),
    visual=VisualMetrics(
        eye_contact_ratio=0.61,
        posture_stability_score=0.84,
        frames_processed=230,
    ),
    source_path="synthetic_test_clip",
)

# ---------------------------------------------------------------------------
# Hallucination heuristic
# ---------------------------------------------------------------------------

_HEDGE_PHRASES = [
    "i cannot",
    "i don't have access",
    "as an ai",
    "i'm not able to",
    "i apologize",
    "unfortunately i",
    "i cannot determine",
    "no information provided",
]


def _hallucination_rate(output) -> float:
    """Return fraction of feedback lines that contain ungrounded hedge phrases."""
    all_text = "\n".join([
        output.speech_content_feedback,
        output.prosody_feedback,
        output.visual_cues_feedback,
        output.overall_summary,
    ]).lower()

    lines = [ln.strip() for ln in all_text.splitlines() if ln.strip()]
    if not lines:
        return 0.0

    hedged = sum(
        1 for line in lines
        if any(phrase in line for phrase in _HEDGE_PHRASES)
    )
    return round(hedged / len(lines), 4)


# ---------------------------------------------------------------------------
# Single benchmark run
# ---------------------------------------------------------------------------

def _benchmark_one(
    name: str,
    runner_module,
    payload: MultimodalPayload,
    *,
    force_mock: bool,
) -> BenchmarkRecord:
    tracemalloc.start()
    output, timing = runner_module.run(payload, force_mock=force_mock)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return BenchmarkRecord(
        framework=name,
        latency_seconds=round(timing["elapsed_seconds"], 4),
        peak_memory_mb=round(peak / 1_048_576, 4),
        token_count=output.raw_tokens,
        hallucination_rate=_hallucination_rate(output),
        run_timestamp=datetime.now(timezone.utc).isoformat(),
        mock_mode=timing["mock"],
    )


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

_CSV_FIELDNAMES = list(BenchmarkRecord.model_fields.keys())


def _write_csv(records: list[BenchmarkRecord]) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not RESULTS_CSV.exists()

    with RESULTS_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        for rec in records:
            writer.writerow(rec.model_dump())

    print(f"Results written → {RESULTS_CSV}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

RUNNERS = [
    ("agno", agno_runner),
    ("crewai", crewai_runner),
    ("langgraph", langgraph_runner),
]


def run_all(
    payload: MultimodalPayload = SYNTHETIC_PAYLOAD,
    *,
    force_mock: bool = True,
    n_runs: int = 1,
) -> list[BenchmarkRecord]:
    """Run all three frameworks *n_runs* times and return benchmark records."""
    all_records: list[BenchmarkRecord] = []

    for run_i in range(1, n_runs + 1):
        print(f"\n── Run {run_i}/{n_runs} {'(mock)' if force_mock else '(live)'} ──")
        for name, module in RUNNERS:
            print(f"  Benchmarking {name}...", end=" ", flush=True)
            rec = _benchmark_one(name, module, payload, force_mock=force_mock)
            all_records.append(rec)
            print(
                f"done  latency={rec.latency_seconds:.3f}s  "
                f"mem={rec.peak_memory_mb:.2f}MB  "
                f"tokens={rec.token_count}  "
                f"halluc={rec.hallucination_rate:.2%}"
            )

    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark agent frameworks.")
    parser.add_argument("--live", action="store_true", help="Use live LLM (requires API keys).")
    parser.add_argument("--mock", action="store_true", help="Force mock mode (no API calls).")
    parser.add_argument("--runs", type=int, default=1, help="Number of repetitions.")
    args = parser.parse_args()

    has_key = bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))

    if args.mock:
        force_mock = True
    elif args.live:
        force_mock = not has_key
        if not has_key:
            print("WARNING: --live requested but no API key found; falling back to mock mode.")
    else:
        # Default: mock when no keys present, live otherwise
        force_mock = not has_key

    records = run_all(force_mock=force_mock, n_runs=args.runs)
    _write_csv(records)


if __name__ == "__main__":
    main()
