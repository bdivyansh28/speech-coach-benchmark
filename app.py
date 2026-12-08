"""Streamlit dashboard – 3 tabs:

  Tab 1 – Live Speech Analyser     : upload a video → real-time metrics + coaching
  Tab 2 – Side-by-Side Comparison  : view all three frameworks' feedback together
  Tab 3 – Benchmark Charts         : Plotly bar/radar charts from results.csv

Run:
    streamlit run app.py
"""

from __future__ import annotations

from dotenv import load_dotenv
load_dotenv(override=True)

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.schema import AudioMetrics, MultimodalPayload, VisualMetrics

BENCHMARK_CSV = Path(__file__).parent / "benchmark" / "results.csv"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Speech Coach Benchmark",
    page_icon="🎤",
    layout="wide",
)

st.title("🎤 Comparative Multi-Agent Speech Coaching Dashboard")
st.caption(
    "Automated Multimodal Soft-Skills coaching using Agno · CrewAI · LangGraph"
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _has_live_key() -> bool:
    groq = os.getenv("GROQ_API_KEY", "").strip()
    openai = os.getenv("OPENAI_API_KEY", "").strip()
    has_groq = bool(groq and not groq.startswith("gsk_REPLACE") and "REPLACE_ME" not in groq)
    has_openai = bool(openai and not openai.startswith("sk-REPLACE") and "REPLACE_ME" not in openai)
    return has_groq or has_openai


def _extract_metrics(video_path: str) -> MultimodalPayload:
    try:
        from pipeline.audio_extractor import extract_audio_metrics
        from pipeline.visual_extractor import extract_visual_metrics

        audio = extract_audio_metrics(video_path)
        visual = extract_visual_metrics(video_path)
        return MultimodalPayload(audio=audio, visual=visual, source_path=video_path)
    except Exception as exc:
        st.warning(f"Extraction unavailable ({exc}). Using synthetic stub data.")
        audio = AudioMetrics(
            transcript="[Stub] Good morning. I want to discuss AI and its impact.",
            wpm=140.0,
            filler_count=4,
            filler_density=4.5,
            pitch_variance=22.0,
            duration_seconds=28.0,
        )
        visual = VisualMetrics(
            eye_contact_ratio=0.63,
            posture_stability_score=0.82,
            frames_processed=168,
        )
        return MultimodalPayload(audio=audio, visual=visual, source_path="stub")


def _run_all(payload: MultimodalPayload):
    import agents.agno_runner as agno
    import agents.crewai_runner as crewai
    import agents.langgraph_runner as lg

    force_mock = not _has_live_key()
    results = {}
    timings = {}
    for name, module in [("Agno", agno), ("CrewAI", crewai), ("LangGraph", lg)]:
        out, timing = module.run(payload, force_mock=force_mock)
        results[name] = out
        timings[name] = timing
    return results, timings


def _load_benchmark_df() -> pd.DataFrame | None:
    if not BENCHMARK_CSV.exists():
        return None
    return pd.read_csv(BENCHMARK_CSV)


def _render_side_by_side(results: dict, timings: dict, source_label: str) -> None:
    dimensions = [
        ("Speech Content", "speech_content_feedback"),
        ("Prosody & Pitch", "prosody_feedback"),
        ("Visual Cues", "visual_cues_feedback"),
        ("Overall Summary", "overall_summary"),
    ]

    for dim_label, field in dimensions:
        st.subheader(f"📌 {dim_label}")
        cols = st.columns(3)
        for col, (name, out) in zip(cols, results.items()):
            with col:
                st.markdown(f"**{name}**")
                st.write(getattr(out, field))

    # Latency comparison mini-chart
    st.subheader("⏱️ Latency Comparison")
    lat_df = pd.DataFrame(
        {
            "Framework": list(timings.keys()),
            "Latency (s)": [t["elapsed_seconds"] for t in timings.values()],
        }
    )
    fig = px.bar(
        lat_df,
        x="Framework",
        y="Latency (s)",
        color="Framework",
        title=f"Latency per Framework ({source_label})",
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tabs
# ════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3 = st.tabs(
    ["🎙️ Live Speech Analyser", "⚖️ Side-by-Side Comparison", "📊 Benchmark Charts"]
)

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 – Live Speech Analyser
# ════════════════════════════════════════════════════════════════════════════

with tab1:
    st.header("Live Speech Analyser")
    st.markdown(
        "Upload a presentation video. The pipeline extracts audio/visual metrics "
        "and runs all three agent frameworks to generate coaching feedback."
    )

    if not _has_live_key():
        st.info(
            "ℹ️  No API key detected – running in **mock mode**. "
            "Set `GROQ_API_KEY` or `OPENAI_API_KEY` in `.env` for live LLM feedback."
        )

    uploaded = st.file_uploader(
        "Upload video file", type=["mp4", "mov", "avi", "mkv", "webm"]
    )

    if uploaded and st.button("▶  Analyse", type="primary"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        try:
            with st.spinner("Extracting audio & visual metrics…"):
                payload = _extract_metrics(tmp_path)

            with st.spinner("Running agent frameworks…"):
                results, timings = _run_all(payload)

            # Persist uploaded video analysis for Tab 2 Side-by-Side Comparison
            st.session_state["uploaded_video_name"] = uploaded.name
            st.session_state["uploaded_payload"] = payload
            st.session_state["uploaded_results"] = results
            st.session_state["uploaded_timings"] = timings

        finally:
            Path(tmp_path).unlink(missing_ok=True)

    # Render latest uploaded analysis (persists across tab switches)
    if "uploaded_payload" in st.session_state:
        payload = st.session_state["uploaded_payload"]
        results = st.session_state["uploaded_results"]
        timings = st.session_state["uploaded_timings"]

        st.subheader("📐 Extracted Metrics")
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("**Audio Metrics**")
            st.metric("WPM", f"{payload.audio.wpm:.1f}")
            st.metric("Filler Words", payload.audio.filler_count)
            st.metric("Filler Density", f"{payload.audio.filler_density:.1f} / 100 words")
            st.metric("Pitch Variance (Hz)", f"{payload.audio.pitch_variance:.2f}")
            st.metric("Duration (s)", f"{payload.audio.duration_seconds:.1f}")

        with col_b:
            st.markdown("**Visual Metrics**")
            st.metric(
                "Eye Contact",
                f"{payload.visual.eye_contact_ratio:.1%}",
                delta=f"{payload.visual.eye_contact_ratio - 0.70:.1%} vs target",
            )
            st.metric(
                "Posture Stability",
                f"{payload.visual.posture_stability_score:.1%}",
                delta=f"{payload.visual.posture_stability_score - 0.80:.1%} vs target",
            )
            st.metric("Frames Analysed", payload.visual.frames_processed)

        with st.expander("📝 Transcript"):
            st.write(payload.audio.transcript)

        st.subheader("🤖 Agent Coaching Feedback")
        for name, out in results.items():
            with st.expander(f"**{name}** (latency: {timings[name]['elapsed_seconds']:.2f}s)"):
                st.markdown("**Speech Content**")
                st.write(out.speech_content_feedback)
                st.markdown("**Prosody & Pitch**")
                st.write(out.prosody_feedback)
                st.markdown("**Visual Cues**")
                st.write(out.visual_cues_feedback)
                st.markdown("**Overall Summary**")
                st.info(out.overall_summary)

    elif not uploaded:
        st.markdown("👆 Upload a video above to get started.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 – Side-by-Side Comparison
# ════════════════════════════════════════════════════════════════════════════

with tab2:
    st.header("Side-by-Side Framework Comparison")

    if "uploaded_results" in st.session_state and "uploaded_payload" in st.session_state:
        video_name = st.session_state.get("uploaded_video_name", "Uploaded Video")
        st.success(f"Comparing all three frameworks on your uploaded video: **{video_name}**")

        if st.button("🔄  Re-run Comparison on Uploaded Video", type="primary"):
            with st.spinner("Re-running all frameworks on uploaded video…"):
                new_results, new_timings = _run_all(st.session_state["uploaded_payload"])
            st.session_state["uploaded_results"] = new_results
            st.session_state["uploaded_timings"] = new_timings

        _render_side_by_side(
            st.session_state["uploaded_results"],
            st.session_state["uploaded_timings"],
            video_name,
        )
    else:
        st.info(
            "No video analysed in Tab 1 yet. Upload and analyse a video in **Live Speech Analyser** "
            "to compare it here, or run the synthetic test payload below."
        )
        if st.button("🔄  Run Comparison (synthetic payload)", type="primary"):
            from benchmark.run_benchmarks import SYNTHETIC_PAYLOAD

            with st.spinner("Running all frameworks…"):
                syn_results, syn_timings = _run_all(SYNTHETIC_PAYLOAD)

            _render_side_by_side(syn_results, syn_timings, "synthetic payload")

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 – Benchmark Charts
# ════════════════════════════════════════════════════════════════════════════

with tab3:
    st.header("📊 Benchmark Results")

    df = _load_benchmark_df()

    if df is None:
        st.warning(
            "No benchmark data found. "
            "Run `python -m benchmark.run_benchmarks` to generate `benchmark/results.csv`."
        )
    else:
        st.markdown(f"**{len(df)} benchmark records loaded** from `benchmark/results.csv`.")

        # Latest run per framework
        latest = df.sort_values("run_timestamp").groupby("framework").last().reset_index()

        # ── Latency bar chart ────────────────────────────────────────────
        fig_lat = px.bar(
            latest,
            x="framework",
            y="latency_seconds",
            color="framework",
            title="Latency (seconds) – Latest Run per Framework",
            labels={"latency_seconds": "Latency (s)", "framework": "Framework"},
        )
        st.plotly_chart(fig_lat, use_container_width=True)

        # ── Peak memory bar chart ────────────────────────────────────────
        fig_mem = px.bar(
            latest,
            x="framework",
            y="peak_memory_mb",
            color="framework",
            title="Peak Memory (MB) – Latest Run per Framework",
            labels={"peak_memory_mb": "Peak Memory (MB)", "framework": "Framework"},
        )
        st.plotly_chart(fig_mem, use_container_width=True)

        # ── Token count bar chart ────────────────────────────────────────
        fig_tok = px.bar(
            latest,
            x="framework",
            y="token_count",
            color="framework",
            title="Token Count – Latest Run per Framework",
        )
        st.plotly_chart(fig_tok, use_container_width=True)

        # ── Radar chart – multi-metric comparison ────────────────────────
        st.subheader("Radar Chart – Multi-Metric Comparison (Latest Run)")

        # Normalise metrics to [0,1] for radar
        metrics = ["latency_seconds", "peak_memory_mb", "token_count", "hallucination_rate"]
        radar_df = latest[["framework"] + metrics].copy()

        for col in metrics:
            col_max = radar_df[col].max()
            radar_df[col] = radar_df[col] / col_max if col_max > 0 else 0.0

        fig_radar = go.Figure()
        for _, row in radar_df.iterrows():
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=[row[m] for m in metrics] + [row[metrics[0]]],
                    theta=[m.replace("_", " ").title() for m in metrics] + [metrics[0].replace("_", " ").title()],
                    fill="toself",
                    name=row["framework"],
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Normalised Performance Radar (lower = better for all metrics)",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # ── Over-time latency line chart ─────────────────────────────────
        if df["run_timestamp"].nunique() > 1:
            st.subheader("Latency over Time")
            fig_line = px.line(
                df.sort_values("run_timestamp"),
                x="run_timestamp",
                y="latency_seconds",
                color="framework",
                markers=True,
                title="Latency over Benchmark Runs",
            )
            st.plotly_chart(fig_line, use_container_width=True)

        # ── Raw data table ───────────────────────────────────────────────
        with st.expander("📋 Raw benchmark data"):
            st.dataframe(df, use_container_width=True)