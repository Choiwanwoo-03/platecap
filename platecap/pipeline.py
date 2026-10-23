"""이벤트 1건 처리: 충격 시점 → 탐색 구간 → 탐지·점수 → 선택 → 융합 → 저장."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import __version__
from .detect import Detector, plausible
from .fuse import fuse
from .impact import estimate
from .score import crop, legibility
from .track import Candidate, Tracker
from .video import iter_frames, probe, write_json, write_png

PRE_S, POST_S = 15.0, 5.0   # 설계서 6.3
SAMPLE_FPS = 10.0           # 설계서 6.4
KEEP_PER_TRACK = 5          # 융합용으로 트랙별 상위 프레임만 메모리에 유지
MIN_TRACK_LEN = 2
SECOND_GAP_S = 1.0          # 설계서 7.4
FUSE_SPAN_S = 1.0           # 융합은 최고 프레임 전후 1초 안의 프레임만 사용


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class EventResult:
    event_id: str
    source: str
    impact: dict
    window: tuple[float, float]
    outputs: list[dict] = field(default_factory=list)
    note: str = ""
    shake: list[float] = field(default_factory=list)
    shake_t: list[float] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)


def iter_window(segments, win, fps):
    """여러 파일에 걸친 탐색 구간을 이벤트 클립 기준 시각으로 이어서 낸다.

    segments: [(파일, 이벤트 클립 시작 대비 파일 시작 시각(초), 길이(초)), ...] 시간순.
    """
    for path, offset, dur in segments:
        a, b = max(win[0] - offset, 0.0), min(win[1] - offset, dur)
        if b - a <= 0.05:
            continue
        for t, frame in iter_frames(path, SAMPLE_FPS if fps is None else fps, a, b):
            yield path, t, offset + t, frame


def process_event(
    path: Path, out_dir: Path, detector: Detector, prior: float | None,
    ref_px: int = 130, do_fuse: bool = True,
    neighbors: list[tuple[Path, float]] | None = None,
    progress: Callable[[float], None] | None = None,
) -> EventResult:
    """neighbors: 이어붙일 후보 일반 주행 파일 [(파일, 이벤트 클립 시작 대비 시작 시각(초))].
    progress: 0~1 진행률 콜백. 예외를 던지면 처리가 중단된다.
    """
    report = progress or (lambda f: None)
    info = probe(path)
    event_id = path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # 진행률 배분: 충격 시점 추정 35%, 탐지·점수 65% (탐지 쪽이 프레임당 더 무겁다)
    imp = estimate(path, prior, fps=SAMPLE_FPS, progress=lambda f: report(0.35 * f))
    if imp.time is None:
        win = (0.0, info.duration)
    else:
        win = (imp.time - PRE_S, min(imp.time + POST_S, info.duration))

    segments = [(path, 0.0, info.duration)]
    for npath, off in neighbors or []:
        if off < 0 and win[0] < 0 and off + probe(npath).duration > win[0]:
            segments.append((npath, off, min(probe(npath).duration, -off)))
    segments.sort(key=lambda s: s[1])
    got_start = max(win[0], segments[0][1])
    win = (got_start, win[1])

    res = EventResult(
        event_id, path.name,
        {"time": imp.time, "method": imp.method, "prior": imp.prior, "video_peak": imp.video_peak},
        win, shake=imp.shake, shake_t=imp.times,
    )
    res.segments = [{"file": p.name, "offset": round(o, 2)} for p, o, _ in segments]
    notes = []
    if imp.time is None:
        notes.append("충격 시점 미추정: 클립 전체를 탐색")
    elif imp.time - got_start < PRE_S - 0.05:
        notes.append(f"충격 전 구간 {imp.time - got_start:.1f}초만 확보 (직전 주행 파일 없음)")
    if len(segments) > 1:
        notes.append("직전 주행 파일 이어붙임: " + ", ".join(p.name for p, o, _ in segments if p != path))

    tracker = Tracker()
    frames: dict[int, np.ndarray] = {}
    origin: dict[int, tuple[str, float]] = {}
    total = max((win[1] - win[0]) * SAMPLE_FPS, 1)
    for idx, (src, local_t, t, frame) in enumerate(iter_window(segments, win, SAMPLE_FPS)):
        if idx % 5 == 0:
            report(0.35 + 0.65 * min(idx / total, 1.0))
        origin[idx] = (src.name, round(local_t, 2))
        cands = []
        for d in detector.detect(frame, local_t):
            if not plausible(d, frame.shape):
                continue
            s = legibility(frame, d.box, d.conf, ref_px)
            cands.append(Candidate(t, idx, d.box, d.conf, s))
        if not cands:
            continue
        tracker.update(cands)
        frames[idx] = frame.copy()
        # 어떤 트랙의 상위 K에도 들지 않는 프레임은 버린다.
        keep = set()
        for tr in tracker.tracks:
            top = sorted(tr.items, key=lambda c: -c.scores["total"])[:KEEP_PER_TRACK]
            keep.update(c.frame_idx for c in top)
            keep.add(tr.items[-1].frame_idx)
        for k in list(frames):
            if k not in keep:
                del frames[k]

    tracks = [tr for tr in tracker.tracks if len(tr.items) >= MIN_TRACK_LEN]
    if not tracks:
        notes.append("번호판을 찾지 못했습니다")
        res.note = " / ".join(notes)
        report(1.0)
        return res

    for tr in tracks:
        ranked = sorted(tr.items, key=lambda c: -c.scores["total"])
        picks = [ranked[0]]
        for c in ranked[1:]:
            if abs(c.t - ranked[0].t) >= SECOND_GAP_S and c.frame_idx in frames:
                picks.append(c)
                break
        for rank, c in enumerate(picks, 1):
            stem = f"{event_id}_car{tr.id:02d}_{rank}"
            frame = frames[c.frame_idx]
            write_png(out_dir / f"{stem}_best.png", frame)
            plate = crop(frame, c.box, pad=0.1)
            plate = cv2.resize(plate, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            write_png(out_dir / f"{stem}_plate.png", plate)
            entry = {
                "file": f"{stem}_best.png", "plate": f"{stem}_plate.png",
                "track": tr.id, "rank": rank, "t": round(c.t, 2),
                "frame_idx_in_window": c.frame_idx,
                "source_file": origin[c.frame_idx][0], "source_t": origin[c.frame_idx][1],
                "box": [round(v, 1) for v in c.box],
                "scores": {k: round(v, 3) for k, v in c.scores.items()},
            }
            if rank == 1 and do_fuse:
                others = [o for o in ranked[1:]
                          if o.frame_idx in frames and abs(o.t - c.t) <= FUSE_SPAN_S][:KEEP_PER_TRACK - 1]
                fused, used = fuse(frame, c.box, [(frames[o.frame_idx], o.box) for o in others])
                if fused is not None:
                    fused = cv2.resize(fused, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                    write_png(out_dir / f"{stem}_fused.png", fused)
                    entry["fused"] = f"{stem}_fused.png"
                    entry["fused_from_t"] = [round(c.t, 2)] + [round(others[i].t, 2) for i in used]
            res.outputs.append(entry)

    res.note = " / ".join(notes)
    return res


def save_meta(res: EventResult, src: Path, out_dir: Path, file_hash: str) -> None:
    write_json(out_dir / f"{res.event_id}.json", {
        "event_id": res.event_id,
        "source": {"name": src.name, "size": src.stat().st_size, "sha256": file_hash},
        "impact": res.impact,
        "window": [round(v, 2) for v in res.window],
        "segments": res.segments,
        "outputs": res.outputs,
        "note": res.note,
        "software_version": __version__,
    })
