"""탐지기 평가: 정답 박스(*.gt.json) 대비 재현율·정밀도와 프레임당 추론 시간 (설계서 12).

사용: python tools/eval_detector.py <모델.onnx> <영상.MP4> [<영상.MP4> ...] [--conf 0.25] [--iou 0.5]
정답 파일은 영상 옆의 같은 이름 *.gt.json 을 쓴다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from platecap.detect import AnnotationDetector, OnnxYoloDetector  # noqa: E402
from platecap.track import iou  # noqa: E402
from platecap.video import iter_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()

    det = OnnxYoloDetector(Path(a.model), conf=a.conf)
    tp = fp = fn = 0
    times, confs = [], []
    for v in map(Path, a.videos):
        gt = AnnotationDetector(v.with_suffix(".gt.json"))
        for t, frame in iter_frames(v, a.fps):
            t0 = time.perf_counter()
            pred = det.detect(frame, t)
            times.append(time.perf_counter() - t0)
            truth = [d.box for d in gt.detect(frame, t)]
            matched = set()
            for p in sorted(pred, key=lambda d: -d.conf):
                j = max(range(len(truth)), key=lambda k: iou(p.box, truth[k]), default=None)
                if j is not None and j not in matched and iou(p.box, truth[j]) >= a.iou:
                    matched.add(j)
                    tp += 1
                    confs.append(p.conf)
                else:
                    fp += 1
            fn += len(truth) - len(matched)

    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    ms = sorted(times)
    print(f"프레임 {len(times)}장, 정답 {tp + fn}개")
    print(f"재현율 {rec:.3f}  정밀도 {prec:.3f}  (TP {tp}, FP {fp}, FN {fn}, IoU≥{a.iou}, conf≥{a.conf})")
    if confs:
        print(f"맞힌 탐지 신뢰도 평균 {sum(confs) / len(confs):.3f}")
    print(f"추론 시간 중앙값 {ms[len(ms) // 2] * 1000:.1f}ms, 95% {ms[int(len(ms) * 0.95)] * 1000:.1f}ms")


if __name__ == "__main__":
    main()
