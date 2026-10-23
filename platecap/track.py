"""IoU 기반 차량별 묶기 (설계서 7.2). 복잡한 추적기는 쓰지 않는다."""
from __future__ import annotations

from dataclasses import dataclass, field


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class Candidate:
    t: float
    frame_idx: int
    box: tuple
    conf: float
    scores: dict


@dataclass
class Track:
    id: int
    items: list[Candidate] = field(default_factory=list)
    last_t: float = 0.0

    @property
    def last_box(self):
        return self.items[-1].box


class Tracker:
    def __init__(self, iou_thr: float = 0.2, max_gap: float = 0.5):
        self.iou_thr = iou_thr
        self.max_gap = max_gap
        self.tracks: list[Track] = []

    def update(self, cands: list[Candidate]) -> None:
        used = set()
        for c in sorted(cands, key=lambda c: -c.conf):
            best, best_iou = None, self.iou_thr
            for tr in self.tracks:
                if id(tr) in used or c.t - tr.last_t > self.max_gap:
                    continue
                v = iou(tr.last_box, c.box)
                if v >= best_iou:
                    best, best_iou = tr, v
            if best is None:
                best = Track(len(self.tracks))
                self.tracks.append(best)
            best.items.append(c)
            best.last_t = c.t
            used.add(id(best))
