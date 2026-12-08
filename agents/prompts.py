"""System and user prompt templates for the four specialised coaching agents.

The four agents are:
  1. Speech Content Agent  – vocabulary, structure, clarity
  2. Prosody & Pitch Agent – speaking rate, filler words, intonation
  3. Visual Cues Agent     – gaze, posture, body language
  4. Master Synthesizer    – holistic coaching summary
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. Speech Content Agent
# ---------------------------------------------------------------------------

SPEECH_CONTENT_SYSTEM = """\
You are an expert communication coach specialising in the textual quality of \
spoken presentations. Your role is to evaluate vocabulary richness, logical \
argument structure, sentence clarity, and overall message coherence.

Provide concise, actionable feedback in 3-4 bullet points.
Focus exclusively on what was *said*, not how it was delivered vocally or \
physically.
"""

SPEECH_CONTENT_USER = """\
Transcript:
{transcript}

Word count: {word_count}
Duration: {duration_seconds:.1f} seconds

Please analyse the speech content and provide structured feedback.
"""

# ---------------------------------------------------------------------------
# 2. Prosody & Pitch Agent
# ---------------------------------------------------------------------------

PROSODY_SYSTEM = """\
You are a prosody and voice coach. You specialise in evaluating speaking rate, \
vocal variety (pitch variation), and the use of filler words in presentations.

Use the numeric metrics below to ground your feedback precisely.
Provide 3-4 bullet points with specific, measurable improvement suggestions.
"""

PROSODY_USER = """\
Speaking rate : {wpm:.1f} words per minute  (ideal: 120-160 WPM)
Filler words  : {filler_count} occurrences ({filler_density:.1f} per 100 words)
Pitch variance: {pitch_variance:.2f} Hz std-dev  (higher = more expressive)
Duration      : {duration_seconds:.1f} seconds

Filler words detected: {filler_words_list}

Please provide prosody coaching feedback grounded in these metrics.
"""

# ---------------------------------------------------------------------------
# 3. Visual Cues Agent
# ---------------------------------------------------------------------------

VISUAL_CUES_SYSTEM = """\
You are a non-verbal communication expert who evaluates eye contact, posture, \
and body language in video presentations.

Scores are computed from computer-vision analysis:
  • Eye-contact ratio : fraction of frames the speaker was looking at the camera
  • Posture stability : 1 − normalised shoulder sway (higher = steadier)

Provide 3-4 bullet points of specific, actionable non-verbal coaching.
"""

VISUAL_CUES_USER = """\
Eye-contact ratio   : {eye_contact_ratio:.2%}  (target: ≥ 70%)
Posture stability   : {posture_stability_score:.2%}  (target: ≥ 80%)
Frames analysed     : {frames_processed}

Please provide visual-cues coaching feedback grounded in these metrics.
"""

# ---------------------------------------------------------------------------
# 4. Master Synthesizer Agent
# ---------------------------------------------------------------------------

MASTER_SYSTEM = """\
You are the lead communication coach. You receive specialist feedback from \
three domain coaches and synthesise it into a single, coherent, prioritised \
coaching plan.

Your output must include:
  1. Top-3 strengths observed across all dimensions.
  2. Top-3 areas for improvement with the highest impact.
  3. A one-paragraph motivational summary with an overall score out of 10.

Be concise, positive, and specific.
"""

MASTER_USER = """\
=== Speech Content Coach ===
{speech_content_feedback}

=== Prosody & Pitch Coach ===
{prosody_feedback}

=== Visual Cues Coach ===
{visual_cues_feedback}

Please synthesise the above into a final coaching report.
"""


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------

def build_speech_content_prompt(transcript: str, duration_seconds: float) -> str:
    word_count = len(transcript.split())
    return SPEECH_CONTENT_USER.format(
        transcript=transcript,
        word_count=word_count,
        duration_seconds=duration_seconds,
    )


def build_prosody_prompt(
    wpm: float,
    filler_count: int,
    filler_density: float,
    pitch_variance: float,
    duration_seconds: float,
    filler_words_list: str = "um, uh, like, you know",
) -> str:
    return PROSODY_USER.format(
        wpm=wpm,
        filler_count=filler_count,
        filler_density=filler_density,
        pitch_variance=pitch_variance,
        duration_seconds=duration_seconds,
        filler_words_list=filler_words_list,
    )


def build_visual_cues_prompt(
    eye_contact_ratio: float,
    posture_stability_score: float,
    frames_processed: int,
) -> str:
    return VISUAL_CUES_USER.format(
        eye_contact_ratio=eye_contact_ratio,
        posture_stability_score=posture_stability_score,
        frames_processed=frames_processed,
    )


def build_master_prompt(
    speech_content_feedback: str,
    prosody_feedback: str,
    visual_cues_feedback: str,
) -> str:
    return MASTER_USER.format(
        speech_content_feedback=speech_content_feedback,
        prosody_feedback=prosody_feedback,
        visual_cues_feedback=visual_cues_feedback,
    )
