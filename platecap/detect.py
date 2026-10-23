"""번호판 탐지기.

- OnnxYoloDetector: YOLO 계열(ultralytics export, 출력 [1, 4+C, N]) ONNX 모델을 CPU로 실행.
- AnnotationDetector: 정답 JSON을 읽어 탐지 결과처럼 돌려준다. 학습 모델이 준비되기 전
  파이프라인 검증용이며 실제 탐지기가 아니다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # 원본 해상도 x1, y1, x2, y2
    conf: float


MAX_WIDTH_RATIO = 0.25    # 번호판 가로가 화면 가로의 25%를 넘으면 오탐으로 본다
ASPECT_RANGE = (1.0, 6.0)  # 국내 번호판 2.2:1 기준, 기울기·구형 2단 번호판(약 1.6:1) 여유 포함
MIN_WIDTH_PX = 12


def plausible(d: "Detection", frame_shape) -> bool:
    x1, y1, x2, y2 = d.box
    bw, bh = x2 - x1, y2 - y1
    if bw < MIN_WIDTH_PX or bh <= 0:
        return False
    return bw <= frame_shape[1] * MAX_WIDTH_RATIO and ASPECT_RANGE[0] <= bw / bh <= ASPECT_RANGE[1]


class Detector(Protocol):
    def detect(self, frame: np.ndarray, t: float) -> list[Detection]: ...


class OnnxYoloDetector:
    def __init__(self, model: Path, input_size: int = 640, conf: float = 0.25, iou: float = 0.45):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = input_size
        self.conf = conf
        self.iou = iou

    def detect(self, frame: np.ndarray, t: float) -> list[Detection]:
        h, w = frame.shape[:2]
        s = self.size / max(h, w)
        nw, nh = round(w * s), round(h * s)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: x})[0][0]  # [4+C, N]
        if out.shape[0] > out.shape[1]:
            out = out.T
        scores = out[4:].max(axis=0)
        keep = scores >= self.conf
        if not keep.any():
            return []
        cx, cy, bw, bh = out[:4, keep]
        sc = scores[keep]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1) / s
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), self.conf, self.iou)
        res = []
        for i in np.asarray(idx).flatten():
            x1, y1, bw_, bh_ = (float(v) for v in boxes[i])
            res.append(Detection(
                (max(x1, 0.0), max(y1, 0.0), min(x1 + bw_, w), min(y1 + bh_, h)), float(sc[i])
            ))
        return res


class AnnotationDetector:
    """정답 파일 형식: {"frames": [{"t": 초, "boxes": [[x1,y1,x2,y2], ...]}, ...]}"""

    def __init__(self, path: Path, tol: float = 0.051):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.frames = [(f["t"], f["boxes"]) for f in data["frames"]]
        self.tol = tol

    def detect(self, frame: np.ndarray, t: float) -> list[Detection]:
        best = min(self.frames, key=lambda f: abs(f[0] - t), default=None)
        if best is None or abs(best[0] - t) > self.tol:
            return []
        return [Detection(tuple(b), 1.0) for b in best[1]]
