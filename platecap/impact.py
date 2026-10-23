"""영상 기반 충격 시점 추정 (설계서 6.2). AI가 아닌 규칙 기반 신호 처리다.

전역 이동량(t) = 연속 축소 프레임 간 위상 상관 이동 벡터 크기
흔들림 지수(t) = 전역 이동량의 고주파 성분 크기 (0.5초 창)
충격 후보      = 흔들림 지수가 클립 중앙값의 k배를 넘는 첫 피크
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video import iter_frames, probe


@dataclass
class ImpactResult:
    time: float | None
    method: str  # "video", "prior", "none"
    prior: float | None
    video_peak: float | None
    shake: list[float]
    times: list[float]


def global_motion(path: Path, fps: float = 10.0, width: int = 320, progress=None) -> tuple[np.ndarray, np.ndarray]:
    times, mags = [], []
    prev = None
    win = None
    total = max(probe(path).duration * fps, 1)
    for i, (t, frame) in enumerate(iter_frames(path, fps)):
        if progress and i % 10 == 0:
            progress(min(i / total, 1.0))
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g, win)
            times.append(t)
            mags.append(np.hypot(dx, dy))
        prev = g
    return np.asarray(times), np.asarray(mags)


def shake_index(mags: np.ndarray, fps: float, window_s: float = 0.5) -> np.ndarray:
    if len(mags) == 0:
        return mags
    n = max(int(round(window_s * fps)), 1)
    kernel = np.ones(n) / n
    low = np.convolve(mags, kernel, mode="same")  # 저주파(완만한 주행 이동)
    high = np.abs(mags - low)
    return np.convolve(high, kernel, mode="same")


def estimate(
    path: Path, prior: float | None, fps: float = 10.0, k: float = 4.0, tol: float = 3.0, progress=None
) -> ImpactResult:
    times, mags = global_motion(path, fps, progress=progress)
    shake = shake_index(mags, fps)
    peak = None
    if len(shake):
        thr = k * max(float(np.median(shake)), 1e-3)
        above = np.flatnonzero(shake > thr)
        if prior is not None:
            above = above[np.abs(times[above] - prior) <= tol]
        if len(above):
            # 첫 임계 초과 구간 안에서 최댓값 위치
            start = above[0]
            stop = start
            while stop + 1 < len(shake) and shake[stop + 1] > thr:
                stop += 1
            peak = float(times[start + int(np.argmax(shake[start : stop + 1]))])

    if peak is not None:
        t, method = peak, "video"
    elif prior is not None:
        t, method = prior, "prior"
    else:
        t, method = None, "none"
    return ImpactResult(t, method, prior, peak, shake.round(3).tolist(), times.round(2).tolist())
