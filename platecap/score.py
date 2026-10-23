"""가독성 점수 (설계서 7.3). 규칙 기반이며 AI가 아니다.

기준값(REF)은 초기값이고 사람 판독 실험으로 조정한다.
"""
from __future__ import annotations

import cv2
import numpy as np

REF = {
    "sharpness": 8.0,     # 높이 48px 정규화 후 방향별 2차 미분 분산 / 밝기 분산의 최솟값 (합성 영상 기준 초기값)
    "blockiness": 2.0,    # 8×8 블록 경계 열의 밝기 차 / 내부 열의 밝기 차 (중앙값 비)
    "aspect": 2.2,        # 국내 번호판 가로세로비 (335×155mm)
}
WEIGHTS = {
    "size": 1.0, "sharpness": 1.0, "tilt": 1.0,
    "exposure": 1.0, "artifact": 1.0, "conf": 1.0,
}


def crop(frame: np.ndarray, box, pad: float = 0.0) -> np.ndarray:
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    h, w = frame.shape[:2]
    a, b = int(max(x1 - pw, 0)), int(max(y1 - ph, 0))
    c, d = int(min(x2 + pw, w)), int(min(y2 + ph, h))
    return frame[b:d, a:c]


def sharpness(gray: np.ndarray, norm_h: int = 48) -> float:
    """크기와 대비에 무관한 선명도. 크기는 별도 항목이 담당한다.

    가로·세로 2차 미분 에너지 중 작은 쪽을 쓴다. 주행 중 모션 블러는 한 방향으로 생기므로
    등방성 Laplacian은 블러되지 않은 방향의 에지에 속아 흐린 프레임을 선명하다고 본다.
    """
    h, w = gray.shape
    g = cv2.resize(gray, (max(round(w * norm_h / h), 1), norm_h), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    v = g.var() + 1e-3
    sx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3).var() / v
    sy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3).var() / v
    return float(min(sx, sy))


def blockiness(gray: np.ndarray, ox: int = 0, oy: int = 0) -> float:
    """8픽셀 경계 위치의 밝기 차와 경계가 아닌 위치의 밝기 차의 비. 1이면 블록 노이즈 없음.

    ox, oy는 잘라낸 영역의 원본 프레임 내 좌상단 좌표로, 코덱 블록 격자에 맞추는 데 쓴다.
    글자 획이 우연히 경계에 걸리는 영향을 줄이려고 열(행)별 평균의 중앙값을 비교한다.
    """
    g = gray.astype(np.float32)
    if g.shape[0] < 16 or g.shape[1] < 16:
        return 1.0
    dx = np.abs(np.diff(g, axis=1)).mean(axis=0)  # 열별
    dy = np.abs(np.diff(g, axis=0)).mean(axis=1)  # 행별
    bx = ((np.arange(dx.size) + ox) % 8) == 7
    by = ((np.arange(dy.size) + oy) % 8) == 7
    edge = np.median(np.concatenate([dx[bx], dy[by]]))
    inner = np.median(np.concatenate([dx[~bx], dy[~by]]))
    return float(edge / (inner + 1e-3))


def legibility(frame: np.ndarray, box, conf: float, ref_px: int) -> dict[str, float]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    roi = crop(frame, box)
    if roi.size == 0 or bw < 2 or bh < 2:
        return {"total": 0.0}
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    s = {}
    s["size"] = float(np.clip(bw / ref_px, 0, 1))
    s["sharpness"] = float(np.clip(sharpness(gray) / REF["sharpness"], 0, 1))
    s["tilt"] = float(1 - np.clip(abs(bw / bh - REF["aspect"]) / 1.0, 0, 1))
    sat = (gray >= 250).mean()
    dark = (gray <= 5).mean()
    s["exposure"] = float(np.clip(1 - (sat + dark), 0, 1))
    ox, oy = int(max(x1, 0)), int(max(y1, 0))
    s["artifact"] = float(1 - np.clip((blockiness(gray, ox, oy) - 1) / (REF["blockiness"] - 1), 0, 1))
    s["conf"] = float(conf)
    s["total"] = sum(WEIGHTS[k] * s[k] for k in WEIGHTS) / sum(WEIGHTS.values())
    return s
