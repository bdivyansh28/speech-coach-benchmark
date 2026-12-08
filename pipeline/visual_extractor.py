"""Visual feature extraction: eye-contact ratio and posture stability score.

Dependencies: opencv-python, mediapipe, numpy
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from pipeline.schema import VisualMetrics

# ---------------------------------------------------------------------------
# MediaPipe initialisation (supports mp.solutions when present)
# ---------------------------------------------------------------------------

_has_mp_solutions = hasattr(mp, "solutions")
_mp_face_mesh = getattr(mp.solutions, "face_mesh", None) if _has_mp_solutions else None
_mp_pose = getattr(mp.solutions, "pose", None) if _has_mp_solutions else None

# 3D model points for solvePnP (generic face model, metres scale irrelevant)
_FACE_3D = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip         – landmark 1
        [0.0, -330.0, -65.0],     # Chin             – landmark 152
        [-225.0, 170.0, -135.0],  # Left eye corner  – landmark 263
        [225.0, 170.0, -135.0],   # Right eye corner – landmark 33
        [-150.0, -150.0, -125.0], # Left mouth corner– landmark 287
        [150.0, -150.0, -125.0],  # Right mouth corner– landmark 57
    ],
    dtype=np.float64,
)

_LANDMARK_IDS = [1, 152, 263, 33, 287, 57]

# Eye-contact is considered "on" when |yaw| < threshold degrees
_YAW_THRESHOLD_DEG = 15.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_looking_at_camera(
    landmarks, image_w: int, image_h: int, dist_coeffs: np.ndarray
) -> bool:
    """Return True if the face yaw angle is within the threshold."""
    face_2d = np.array(
        [
            [landmarks[i].x * image_w, landmarks[i].y * image_h]
            for i in _LANDMARK_IDS
        ],
        dtype=np.float64,
    )
    focal_length = image_w  # rough approximation
    cam_matrix = np.array(
        [
            [focal_length, 0, image_w / 2],
            [0, focal_length, image_h / 2],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    success, rot_vec, _ = cv2.solvePnP(
        _FACE_3D, face_2d, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return False
    rot_mat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)
    yaw = angles[1]
    return abs(yaw) < _YAW_THRESHOLD_DEG


def _shoulder_sway(pose_landmarks_history: list) -> float:
    """Return normalised shoulder sway (0 = perfectly still, 1 = max sway)."""
    if len(pose_landmarks_history) < 2:
        return 0.0

    # LEFT_SHOULDER=11, RIGHT_SHOULDER=12 in BlazePose
    mid_x_values = []
    for lm in pose_landmarks_history:
        try:
            left_x = lm.landmark[11].x
            right_x = lm.landmark[12].x
            mid_x_values.append((left_x + right_x) / 2.0)
        except (IndexError, AttributeError):
            continue

    if not mid_x_values:
        return 0.0

    sway = float(np.std(mid_x_values))
    # Normalise: std > 0.15 is extreme sway
    return min(sway / 0.15, 1.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _extract_with_opencv_fallback(
    cap: cv2.VideoCapture, sample_every_n_frames: int
) -> VisualMetrics:
    """Fallback when mediapipe.solutions is not available in the environment."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    eye_contact_frames = 0
    frames_processed = 0
    frame_idx = 0
    face_centers_x: list[float] = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % sample_every_n_frames != 0:
            continue

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) > 0:
            # Pick largest face
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            center_x = (fx + fw / 2.0) / w
            center_y = (fy + fh / 2.0) / h
            face_centers_x.append(center_x)

            # Looking near camera if face is centered horizontally (|center_x - 0.5| < 0.18)
            if abs(center_x - 0.5) < 0.18 and abs(center_y - 0.5) < 0.25:
                eye_contact_frames += 1

        frames_processed += 1

    eye_contact_ratio = (
        eye_contact_frames / frames_processed if frames_processed > 0 else 0.70
    )
    sway = float(np.std(face_centers_x)) if len(face_centers_x) > 1 else 0.03
    posture_stability = round(max(0.0, 1.0 - min(sway / 0.15, 1.0)), 4)

    return VisualMetrics(
        eye_contact_ratio=round(min(1.0, max(0.0, eye_contact_ratio)), 4),
        posture_stability_score=round(min(1.0, max(0.0, posture_stability)), 4),
        frames_processed=frames_processed,
    )


def extract_visual_metrics(
    video_path: str,
    sample_every_n_frames: int = 5,
) -> VisualMetrics:
    """Extract eye-contact ratio and posture stability from *video_path*.

    Parameters
    ----------
    video_path:
        Path to the input video file.
    sample_every_n_frames:
        Process one frame in every *n* to balance accuracy vs. speed.
        Default is 5 (i.e. every 5th frame).

    Returns
    -------
    VisualMetrics
    """
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)

    # Use pure OpenCV fallback if mediapipe solutions is absent
    if not _has_mp_solutions or _mp_face_mesh is None or _mp_pose is None:
        try:
            return _extract_with_opencv_fallback(cap, sample_every_n_frames)
        finally:
            cap.release()

    dist_coeffs = np.zeros((4, 1))

    eye_contact_frames = 0
    pose_history: list = []
    frames_processed = 0
    frame_idx = 0

    face_mesh = _mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose = _mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % sample_every_n_frames != 0:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]

            # ── Eye contact ──────────────────────────────────────────────
            face_result = face_mesh.process(rgb)
            if face_result.multi_face_landmarks:
                lm = face_result.multi_face_landmarks[0].landmark
                if _is_looking_at_camera(lm, w, h, dist_coeffs):
                    eye_contact_frames += 1

            # ── Posture ──────────────────────────────────────────────────
            pose_result = pose.process(rgb)
            if pose_result.pose_landmarks:
                pose_history.append(pose_result.pose_landmarks)

            frames_processed += 1
    finally:
        cap.release()
        face_mesh.close()
        pose.close()

    eye_contact_ratio = (
        eye_contact_frames / frames_processed if frames_processed > 0 else 0.0
    )
    sway = _shoulder_sway(pose_history)
    posture_stability = round(1.0 - sway, 4)

    return VisualMetrics(
        eye_contact_ratio=round(eye_contact_ratio, 4),
        posture_stability_score=max(0.0, posture_stability),
        frames_processed=frames_processed,
    )
