"""Which hand holds the racket, worked out from the video.

Pose tracking gives both wrists; the racket detector the tennis check already
uses (guardrails/content.py) gives the racket. The racket hand is the wrist
nearest the racket -- but only in frames where the hands are well apart.
Between shots players cradle the racket's throat in the OTHER hand, which puts
that wrist nearer the box: voting over every frame called Federer and Djokovic
left-handed. The same goes for a two-handed backhand, where both hands are on
the grip.

Checked over 14 segments of 10 tennis clips, each also flipped left-to-right to
make a left-hander (tests/test_hand_detection.py runs some of them).
Comparing wrist speeds alone was tried too and isn't reliable.

There is no default when the evidence is thin. Guessing wrong mirrors the pose
the wrong way and produces confident, wrong coaching, so the caller asks the
player instead.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.analysis.handedness import Hand
from app.analysis.landmarks import PoseSequence
from app.analysis.pose_extraction import _frame_timestamp_ms
from app.guardrails.content import DETECTOR_MODEL_PATH, RACKET_MIN_SCORE, detect, open_detector

logger = logging.getLogger(__name__)

# Distances are in shoulder widths (the clip's median), so they hold at any
# resolution or distance from the camera.
MIN_WRIST_GAP = 1.5     # hands closer than this may both be on the racket
MAX_RACKET_REACH = 0.75  # a racket further than this from both wrists isn't theirs
MIN_MARGIN = 0.25       # how much nearer one wrist must be for the frame to vote

MAX_FRAMES = 40         # detector runs per clip, at most
MIN_SPACING_S = 0.03    # so a 60fps clip doesn't spend them on near-duplicates
MIN_VOTES = 4
MIN_SHARE = 0.75        # of the weighted vote

HAND_UNCLEAR = (
    "We couldn't tell which hand you play with from this video. Choose "
    "Right or Left on the upload card and upload it again."
)


@dataclass(frozen=True)
class HandVerdict:
    hand: Hand | None  # None: not enough evidence to say
    votes: int = 0
    right_share: float | None = None  # weighted; near 1 is right, near 0 is left

    def summary(self) -> dict:
        return {"hand": self.hand, "votes": self.votes, "right_share": self.right_share}


def decide(votes: list[tuple[Hand, float]]) -> HandVerdict:
    """Votes are (hand, wrist gap). A frame counts for more the further apart
    the hands are, since that's when the off hand is least likely to be near
    the racket."""
    if not votes:
        return HandVerdict(None)
    right = sum(gap - 1 for hand, gap in votes if hand == "right")
    share = right / sum(gap - 1 for _, gap in votes)
    hand: Hand | None = None
    if len(votes) >= MIN_VOTES:
        if share >= MIN_SHARE:
            hand = "right"
        elif share <= 1 - MIN_SHARE:
            hand = "left"
    return HandVerdict(hand, len(votes), round(share, 2))


def vote(
    left_wrist: np.ndarray, right_wrist: np.ndarray, box: tuple[float, float, float, float], shoulder_px: float
) -> Hand | None:
    """One frame's vote. Everything in pixels; box is (x, y, width, height)."""
    x, y, w, h = box

    def reach(p: np.ndarray) -> float:
        """Distance from a wrist to the nearest edge of the box; 0 inside it."""
        return float(np.hypot(max(x - p[0], 0, p[0] - x - w), max(y - p[1], 0, p[1] - y - h))) / shoulder_px

    left, right = reach(left_wrist), reach(right_wrist)
    if min(left, right) > MAX_RACKET_REACH or abs(left - right) < MIN_MARGIN:
        return None
    return "left" if left < right else "right"


def _widest_apart(gap: np.ndarray, times_s: np.ndarray) -> list[int]:
    """The frames to look at: those with the hands furthest apart.

    Widest first rather than spread evenly, because the wrong votes come in
    bursts just as the hands separate, while the racket is still by the off
    hand. For the same reason every frame is counted, with no stopping early
    on a run of agreement: the run may be one of those bursts.
    """
    chosen: list[int] = []
    for i in np.argsort(-gap):
        if gap[i] < MIN_WRIST_GAP or len(chosen) == MAX_FRAMES:
            break
        if all(abs(times_s[i] - times_s[j]) >= MIN_SPACING_S for j in chosen):
            chosen.append(int(i))
    return chosen


def _frames_at(video_path: Path, wanted_ms: set[int]) -> Iterator[tuple[int, np.ndarray]]:
    """The frames shown at these timestamps, in order.

    Reads through rather than seeking: phone footage has uneven frame times, so
    a seek can land on a neighbour of the frame the pose came from. grab()
    skips converting the frames we don't want.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        remaining, idx, last_ms = set(wanted_ms), 0, -1
        while remaining and cap.grab():
            last_ms = _frame_timestamp_ms(cap, idx, fps, last_ms)
            idx += 1
            if last_ms in remaining:
                remaining.discard(last_ms)
                ok, frame = cap.retrieve()
                if ok:
                    yield last_ms, frame
    finally:
        cap.release()


def _racket_box(detector, frame: np.ndarray, joints: np.ndarray) -> tuple[float, float, float, float] | None:
    """The best racket near the tracked player, in full-frame pixels. Cropping
    to the pose, not to any detected person, keeps an opponent's racket out."""
    h, w = frame.shape[:2]
    lo, hi = joints.min(axis=0), joints.max(axis=0)
    cx, cy = (lo + hi) / 2
    # Same proportions as the tennis check's crop: room for arm plus racket.
    side = max((hi[0] - lo[0]) * 2.2, (hi[1] - lo[1]) * 1.4)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    crop = frame[y0:int(min(h, cy + side / 2)), x0:int(min(w, cx + side / 2))]
    if not crop.size:
        return None
    rackets = [
        d for d in detect(detector, crop)
        if d.categories[0].category_name == "tennis racket" and d.categories[0].score >= RACKET_MIN_SCORE
    ]
    if not rackets:
        return None
    b = max(rackets, key=lambda d: d.categories[0].score).bounding_box
    return x0 + b.origin_x, y0 + b.origin_y, b.width, b.height


def detect_hand(video_path: str | Path, pose: PoseSequence, model_path: Path = DETECTOR_MODEL_PATH) -> HandVerdict:
    """Find the racket hand. Never raises: a failure is reported as unclear."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        size = np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)])
        cap.release()

        # Normalized coordinates are squashed by the aspect ratio; distances
        # need pixels.
        px = {name: xy * size for name, xy in pose.xy.items()}
        shoulder_px = float(np.median(np.linalg.norm(px["left_shoulder"] - px["right_shoulder"], axis=1)))
        if shoulder_px <= 0:
            return HandVerdict(None)

        # The pose is already paid for, so use it to pick the frames worth
        # running the detector on.
        gap = np.linalg.norm(px["left_wrist"] - px["right_wrist"], axis=1) / shoulder_px
        apart = _widest_apart(gap, pose.timestamps_s)
        if not apart:
            return HandVerdict(None)
        index_at = {int(round(pose.timestamps_s[i] * 1000)): i for i in apart}

        votes: list[tuple[Hand, float]] = []
        with open_detector(model_path) as detector:
            for ms, frame in _frames_at(Path(video_path), set(index_at)):
                i = index_at[ms]
                box = _racket_box(detector, frame, np.array([xy[i] for xy in px.values()]))
                if box is None:
                    continue
                side = vote(px["left_wrist"][i], px["right_wrist"][i], box, shoulder_px)
                if side is not None:
                    votes.append((side, float(gap[i])))
        return decide(votes)
    except Exception:
        logger.exception("Hand detection failed for %s", Path(video_path).name)
        return HandVerdict(None)
