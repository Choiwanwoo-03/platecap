"""라벨링용 프레임 추출 (설계서 9.2).

영상마다 세션 폴더를 만들고 일정 간격으로 JPG를 저장한다. 세션 = 거리·각도·속도·시간대 조합 하나이며,
같은 세션의 프레임은 학습/평가에 나뉘어 들어가지 않도록 폴더 단위로 관리한다 (설계서 9.3).
현재 모델로 미리 탐지한 박스를 YOLO 형식 txt로 함께 저장해 라벨링 시작점으로 쓸 수 있다(--prelabel).

사용: python tools/export_frames.py <출력 dataset 폴더> <세션이름> <영상...> [--fps 2] [--prelabel]
결과: <dataset>/raw/<세션이름>/images/*.jpg, labels/*.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from platecap.runner import DEFAULT_MODEL  # noqa: E402
from platecap.detect import OnnxYoloDetector, plausible  # noqa: E402
from platecap.video import iter_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("session")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--prelabel", action="store_true")
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()

    root = Path(a.dataset) / "raw" / a.session
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    det = OnnxYoloDetector(DEFAULT_MODEL, conf=a.conf) if a.prelabel else None
    n = 0
    for v in map(Path, a.videos):
        for t, frame in iter_frames(v, a.fps):
            stem = f"{v.stem}_{int(round(t * 1000)):06d}"
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (root / "images" / f"{stem}.jpg").write_bytes(buf.tobytes())
            lines = []
            if det:
                h, w = frame.shape[:2]
                for d in det.detect(frame, t):
                    if not plausible(d, frame.shape):
                        continue
                    x1, y1, x2, y2 = d.box
                    lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            (root / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            n += 1
    print(f"{root}: {n}장" + (" (사전 라벨 포함, 반드시 사람이 검수)" if det else ""))


if __name__ == "__main__":
    main()
