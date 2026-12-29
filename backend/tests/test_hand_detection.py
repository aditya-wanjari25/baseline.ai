"""Working out the racket hand from the video, and what the pipeline does with it."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import main
from app.analysis.hand_detection import HandVerdict, _frames_at, _widest_apart, decide, detect_hand, vote
from app.analysis.landmarks import LANDMARK_NAMES, PoseSequence
from app.analysis.pose_extraction import DEFAULT_MODEL_PATH, extract_pose_sequence
from app.guardrails.content import DETECTOR_MODEL_PATH
from app.models import JobModel

LEFT, RIGHT = np.array([100.0, 100.0]), np.array([300.0, 100.0])


# --- the rule ------------------------------------------------------------------

def test_the_wrist_nearest_the_racket_wins():
    assert vote(LEFT, RIGHT, (310, 80, 60, 40), shoulder_px=100) == "right"
    assert vote(LEFT, RIGHT, (30, 80, 60, 40), shoulder_px=100) == "left"


def test_a_racket_between_the_hands_does_not_vote():
    assert vote(LEFT, RIGHT, (180, 80, 40, 40), shoulder_px=200) is None


def test_a_racket_out_of_reach_does_not_vote():
    assert vote(LEFT, RIGHT, (600, 80, 60, 40), shoulder_px=100) is None


@pytest.mark.parametrize("right,left,hand", [
    (8, 0, "right"), (1, 7, "left"), (3, 1, "right"),
    (3, 0, None),  # too few votes, however one-sided
    (5, 4, None),  # plenty of votes, no agreement
    (0, 0, None),
])
def test_it_only_decides_on_enough_agreement(right, left, hand):
    assert decide([("right", 2.0)] * right + [("left", 2.0)] * left).hand == hand


def test_wide_apart_frames_outweigh_ones_where_the_hands_just_separated():
    """Same count each way, but the left votes are the unreliable kind."""
    assert decide([("right", 3.5)] * 5 + [("left", 1.6)] * 5).hand == "right"


def test_it_looks_where_the_hands_are_furthest_apart():
    gap = np.array([0.5, 1.6, 3.0, 2.0, 1.0])
    assert _widest_apart(gap, np.arange(5) / 30) == [2, 3, 1]


def test_it_skips_near_duplicate_frames():
    assert _widest_apart(np.array([3.0, 2.9, 2.8]), np.arange(3) / 60) == [0, 2]


# --- the video path --------------------------------------------------------------

def _still_pose(wrist_gap: float) -> PoseSequence:
    n = 10
    xy = {name: np.tile([0.5, 0.5], (n, 1)) for name in LANDMARK_NAMES}
    xy["left_shoulder"], xy["right_shoulder"] = np.tile([0.45, 0.4], (n, 1)), np.tile([0.55, 0.4], (n, 1))
    xy["left_wrist"] = np.tile([0.5 - wrist_gap / 2, 0.5], (n, 1))
    xy["right_wrist"] = np.tile([0.5 + wrist_gap / 2, 0.5], (n, 1))
    return PoseSequence(xy=xy, visibility={k: np.ones(n) for k in LANDMARK_NAMES},
                        timestamps_s=np.arange(n) / 30, fps=30.0)


def test_hands_together_throughout_is_unclear_without_running_the_detector(clip: Path, monkeypatch):
    monkeypatch.setattr("app.analysis.hand_detection.open_detector",
                        lambda *_: pytest.fail("detector should not run"))
    assert detect_hand(clip, _still_pose(wrist_gap=0.05)).hand is None


def test_a_broken_detector_is_unclear_not_a_crash(clip: Path, tmp_path: Path):
    assert detect_hand(clip, _still_pose(wrist_gap=0.4), model_path=tmp_path / "missing.tflite").hand is None


def test_frames_are_the_ones_asked_for(clip: Path):
    """Matched by timestamp: the third and eleventh frames of the clip."""
    cap = cv2.VideoCapture(str(clip))
    expected = [cap.read()[1] for _ in range(11)]
    cap.release()
    got = list(_frames_at(clip, {67, 333}))
    assert [ms for ms, _ in got] == [67, 333]
    np.testing.assert_array_equal(got[0][1], expected[2])
    np.testing.assert_array_equal(got[1][1], expected[10])


# Real clips, when present (see test_content_guardrail.py). All right-handers;
# flipping the pixels makes a left-hander, with pose tracking run afresh on it.
SAMPLES = Path(__file__).parents[1] / "cv_spike" / "sample_videos"


@pytest.mark.skipif(not (DETECTOR_MODEL_PATH.exists() and DEFAULT_MODEL_PATH.exists()), reason="models not present")
@pytest.mark.parametrize("flip", [False, True], ids=["right", "left"])
@pytest.mark.parametrize("name", ["forehand.MOV", "rijuls-2.mp4", "rijuls-forehand.mp4", "Roger.mp4", "Novak.mp4"])
def test_sample_clips(name: str, flip: bool, tmp_path: Path):
    path = SAMPLES / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    if flip:
        # High quality on purpose: blurring the racket further in the re-encode
        # would test the encoder, not the detection.
        flipped = tmp_path / "flipped.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf", "hflip", "-an",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
                        str(flipped)], check=True)
        path = flipped
    verdict = detect_hand(path, extract_pose_sequence(path))
    assert verdict.hand == ("left" if flip else "right"), verdict


# --- the pipeline ----------------------------------------------------------------

@dataclass
class _Metrics:
    contact_time_s: float = 1.0


@pytest.fixture
def run(db, monkeypatch):
    """Run a job with every slow or paid stage faked; returns (job, calls)."""

    def _run(hand: str, verdict: HandVerdict):
        session = db()
        session.add(JobModel(id="job", status="pending", video_key="job.mp4", hand=hand,
                             created_at=datetime.now(timezone.utc)))
        session.commit()
        session.close()
        calls: dict = {}
        monkeypatch.setattr(main, "extract_pose_sequence", lambda path: "pose")
        monkeypatch.setattr(main, "detect_hand", lambda path, pose: calls.setdefault("detect", verdict))
        monkeypatch.setattr(main, "as_right_handed", lambda pose, hand: calls.setdefault("mirror", hand))
        monkeypatch.setattr(main, "segment_swings", lambda pose, hand: ["swing"])
        monkeypatch.setattr(main, "compute_swing_metrics", lambda pose, swing, hand: _Metrics())
        monkeypatch.setattr(main, "analyze_video", lambda path, pose, swings, hand: calls.update(gemini=hand))
        monkeypatch.setattr(main, "analyze_swings", lambda metrics, obs, hand: calls.setdefault("claude", hand))
        main._process_video("job", main.STORAGE_DIR / "job.mp4")
        session = db()
        job = session.get(JobModel, "job")
        session.close()
        return job, calls

    return _run


def test_the_detected_hand_is_stored_and_used_everywhere(run):
    job, calls = run("auto", HandVerdict("left", 8, 0.0))
    assert job.status == "done" and job.hand == "left"
    assert calls["mirror"] == calls["gemini"] == calls["claude"] == "left"


def test_an_unclear_hand_asks_the_player_before_any_paid_call(run):
    job, calls = run("auto", HandVerdict(None, 4, 0.5))
    assert job.status == "needs_hand" and job.error is None
    assert "gemini" not in calls and "claude" not in calls


def test_the_players_own_choice_is_not_second_guessed(run):
    job, calls = run("right", HandVerdict("left", 8, 0.0))
    assert job.hand == "right" and "detect" not in calls


def test_an_undetected_job_can_still_be_polled(db):
    from fastapi.testclient import TestClient

    session = db()
    session.add(JobModel(id="job", status="pending", hand="auto", created_at=datetime.now(timezone.utc)))
    session.commit()
    session.close()
    assert TestClient(main.app).get("/videos/job").json()["hand"] == "auto"


def _paused_job(db, status: str = "needs_hand", video: bool = True) -> None:
    if video:
        (main.STORAGE_DIR / "job.mp4").write_bytes(b"video")
    session = db()
    session.add(JobModel(id="job", status=status, video_key="job.mp4", hand="auto", attempts=2,
                         created_at=datetime.now(timezone.utc)))
    session.commit()
    session.close()


def _answer(hand: str):
    from fastapi.testclient import TestClient

    return TestClient(main.app).post("/videos/job/hand", json={"hand": hand})


def test_answering_resumes_the_analysis_once(db, monkeypatch):
    _paused_job(db)
    runs = []
    monkeypatch.setattr(main, "_process_video", lambda job_id, path: runs.append((job_id, path.name)))
    res = _answer("left")
    assert res.status_code == 200
    assert (res.json()["hand"], res.json()["status"]) == ("left", "pending")
    # A double click must not pay for a second analysis.
    assert _answer("right").status_code == 409
    assert runs == [("job", "job.mp4")]
    session = db()
    job = session.get(JobModel, "job")
    assert job.hand == "left" and job.attempts == 0
    session.close()


@pytest.mark.parametrize("status", ["processing", "done", "error"])
def test_only_a_paused_job_takes_an_answer(db, monkeypatch, status):
    _paused_job(db, status=status)
    monkeypatch.setattr(main, "_process_video", lambda *a: pytest.fail("should not run"))
    assert _answer("left").status_code == 409


def test_an_answer_must_be_a_real_hand(db):
    _paused_job(db)
    assert _answer("auto").status_code == 422


def test_answering_after_the_video_was_purged(db):
    _paused_job(db, video=False)
    assert _answer("left").status_code == 410


def test_a_paused_job_is_left_alone_at_startup(db):
    """It's waiting on the player, not orphaned."""
    _paused_job(db)
    assert main._recover_interrupted_jobs() == []
    session = db()
    assert session.get(JobModel, "job").status == "needs_hand"
    session.close()
