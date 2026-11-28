"""Pick the coach among detected people and follow them. Pure functions, no MediaPipe.

Coordinates are normalized image coordinates (0..1) of the frame given to the pose model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import TrackConfig
from .landmarks import LEFT_HIP, RIGHT_HIP


@dataclass(frozen=True)
class Person:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    hip: tuple[float, float]  # hip centre


def person_from_landmarks(xy: np.ndarray) -> Person:
    """xy: (33, 2) normalized image landmarks."""
    xy = np.asarray(xy, dtype=float)
    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    hip = (xy[LEFT_HIP] + xy[RIGHT_HIP]) / 2
    return Person((float(x0), float(y0), float(x1), float(y1)), (float(hip[0]), float(hip[1])))


def coach_score(p: Person, cfg: TrackConfig = TrackConfig()) -> float:
    """Larger and more central is better."""
    x0, y0, x1, y1 = p.box
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dist = min(1.0, float(np.hypot(cx - 0.5, cy - 0.5)) / np.hypot(0.5, 0.5))
    return area * (1.0 - cfg.center_weight * dist)


def rank_people(people: list[Person], cfg: TrackConfig = TrackConfig()) -> list[int]:
    """Indices of people, best coach candidate first."""
    return sorted(range(len(people)), key=lambda i: -coach_score(people[i], cfg))


def select_coach(people: list[Person], cfg: TrackConfig = TrackConfig()) -> int | None:
    return rank_people(people, cfg)[0] if people else None


@dataclass
class CoachTracker:
    """Follow the same person by nearest hip centre; re-acquire after a long loss.

    The hip-jump limits exist to choose between several people. They are relaxed when:
      - exactly one detected person has a plausible coach size and the scene has been solo
        (no second plausible person for cfg.single_solo_s; cfg.single_person_any_jump): that
        person is the coach wherever they moved (camera cuts and zooms move the coach);
      - scene_cut() was called (cfg.repick_on_cut) and nobody is within the limits: re-pick
        by size + centre instead of reporting the coach lost for reacquire_after_s.
    A false cut is harmless: when someone is still within the limits they are matched as usual.
    """

    cfg: TrackConfig = field(default_factory=TrackConfig)
    initial_rank: int = 0  # 0 = auto (best score); N = the N-th ranked person (as numbered by --pick)
    last_hip: tuple[float, float] | None = None
    last_height: float | None = None  # coach box height (frame heights) at the last match
    last_t: float | None = None
    lost_since: float | None = None
    gaps: list[tuple[float, float]] = field(default_factory=list)  # (start_s, end_s) of long losses
    reacquisitions: int = 0
    cut_repicks: int = 0
    single_jumps: int = 0
    cut_pending: bool = False  # set by scene_cut(), cleared by the next match
    crowd_t: float | None = None  # last time two or more plausible-size people were detected

    def scene_cut(self) -> None:
        """The camera cut (or might have: the detector also fires on flashes and effects)."""
        if self.cfg.repick_on_cut:
            self.cut_pending = True

    def plausible(self, p: Person) -> bool:
        """Box height is plausible for the coach: not tiny, and within a factor of the last match."""
        h = p.box[3] - p.box[1]
        if h < self.cfg.single_min_height:
            return False
        if self.last_height is None or self.last_height <= 0:
            return True
        r = self.cfg.single_size_ratio
        return self.last_height / r <= h <= self.last_height * r

    def update(self, t: float, people: list[Person]) -> int | None:
        """Return the index of the coach in `people`, or None if not found this sample."""
        if self.last_hip is None:
            if sum(self.plausible(p) for p in people) >= 2:
                self.crowd_t = t
            if not people:
                return None
            ranked = rank_people(people, self.cfg)
            return self._take(t, people, ranked[min(self.initial_rank, len(ranked) - 1)])

        lost_for = t - self.last_t
        cands = [k for k, p in enumerate(people) if self.plausible(p)]
        if len(cands) >= 2:
            self.crowd_t = t
        if people:
            if lost_for > self.cfg.reacquire_after_s:
                # Lost too long: the last hip position means little now. Largest + most central.
                self.reacquisitions += 1
                return self._take(t, people, select_coach(people, self.cfg))
            hips = np.array([p.hip for p in people])
            d = np.hypot(*(hips - np.array(self.last_hip)).T)
            i = int(np.argmin(d))
            if d[i] <= min(self.cfg.max_hip_jump, self.cfg.max_hip_speed * lost_for):
                return self._take(t, people, i)
            solo = self.crowd_t is None or t - self.crowd_t > self.cfg.single_solo_s
            if self.cfg.single_person_any_jump and solo:
                if len(cands) == 1:
                    self.single_jumps += 1
                    return self._take(t, people, cands[0])
            if self.cut_pending:
                self.cut_repicks += 1
                return self._take(t, people, select_coach(people, self.cfg))
        if self.lost_since is None:
            self.lost_since = self.last_t
        return None

    def finish(self, t_end: float) -> None:
        """Close a long loss that lasts until the end of the video."""
        if self.lost_since is not None and t_end - self.lost_since > self.cfg.reacquire_after_s:
            self.gaps.append((self.lost_since, t_end))
        self.lost_since = None

    def _take(self, t: float, people: list[Person], i: int) -> int:
        if self.lost_since is not None and t - self.lost_since > self.cfg.reacquire_after_s:
            self.gaps.append((self.lost_since, t))
        self.lost_since = None
        self.cut_pending = False
        self.last_hip = people[i].hip
        self.last_height = people[i].box[3] - people[i].box[1]
        self.last_t = t
        return i
