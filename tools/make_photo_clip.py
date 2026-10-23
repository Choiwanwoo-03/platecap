"""실제 차량 사진으로 블랙박스 유사 이벤트 클립을 만든다 (실제 탐지 모델 검증용).

사진을 점점 확대(접근)하며 시점마다 모션 블러를 바꾸고, 충격 시각에 화면을 흔든 뒤
블랙박스 수준의 비트레이트로 H.264 인코딩한다. 정답 박스는 만들지 않는다.

사용: python tools/make_photo_clip.py <사진> <출력.MP4> [--focus x y] [--impact 10]
  --focus: 확대 중심(사진 기준 0~1 비율). 번호판 근처를 주면 접근하는 효과가 난다.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

FPS = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--focus", type=float, nargs=2, default=(0.5, 0.6))
    ap.add_argument("--impact", type=float, default=10.0)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--bitrate", default="8000k")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    img = cv2.imdecode(np.fromfile(a.photo, np.uint8), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    w, h = a.width, a.width * 9 // 16
    fx, fy = a.focus[0] * W, a.focus[1] * H
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
         "-b:v", a.bitrate, "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE,
    )
    full_w = W  # 확대 1배일 때 잘라낼 폭 (16:9 맞춤)
    full_w = min(full_w, H * 16 / 9)
    for i in range(int(a.dur * FPS)):
        t = i / FPS
        # 0→12초 접근(확대 1→2.2), 이후 유지
        z = 1 + 1.2 * np.clip(t / 12, 0, 1)
        cw = full_w / z
        ch = cw * 9 / 16
        # 확대 중심을 화면 중앙에서 focus로 서서히 이동
        k = np.clip(t / 12, 0, 1)
        cx = W / 2 + (fx - W / 2) * k + 15 * np.sin(t * 0.8)
        cy = H / 2 + (fy - H / 2) * k
        cx = np.clip(cx, cw / 2, W - cw / 2)
        cy = np.clip(cy, ch / 2, H - ch / 2)
        M = np.float32([[w / cw, 0, -(cx - cw / 2) * w / cw], [0, h / ch, -(cy - ch / 2) * h / ch]])
        if a.impact <= t < a.impact + 0.6:
            s = 60 * np.exp(-(t - a.impact) * 5)
            M[0, 2] += rng.uniform(-s, s)
            M[1, 2] += rng.uniform(-s, s)
        frame = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # 6~9초는 선명, 그 외는 가로 모션 블러
        kb = 1 if 6 <= t <= 9 else int(5 + 12 * abs(np.sin(t * 2)))
        if kb > 1:
            ker = np.zeros((kb, kb), np.float32)
            ker[kb // 2, :] = 1 / kb
            frame = cv2.filter2D(frame, -1, ker)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"생성: {out}")


if __name__ == "__main__":
    main()
