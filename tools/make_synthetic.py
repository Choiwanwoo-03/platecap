"""블랙박스 도착 전 파이프라인 검증용 합성 SD카드 생성.

Z9900 폴더 구조와 파일명 규칙을 흉내 내고, 다음을 담는다.
- Driving_Shock/REC_..._F.MP4 : 20초, 앞차 번호판이 다가오다 10초에 충격(화면 흔들림), 이후 흐려짐
- Driving_Shock/REC_..._R.MP4 : 후방 파일 (1차 처리 대상 아님)
- Manual/REC_..._F.MP4        : 번호판 없는 수동녹화 (미탐 경로 확인)
각 전방 파일 옆에 정답 박스 파일 *.gt.json 을 둔다. 번호판 문자는 가상의 값이다.

사용: python tools/make_synthetic.py <출력 폴더> [--width 2560]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import imageio_ffmpeg

FPS = 30


def plate_image(text: str, h: int = 155) -> np.ndarray:
    w = int(h * 335 / 155)
    img = Image.new("RGB", (w, h), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([2, 2, w - 3, h - 3], outline=(20, 20, 20), width=5)
    size = int(h * 0.7)
    while True:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", size)
        except OSError:
            font = ImageFont.load_default()
            break
        bb = d.textbbox((0, 0), text, font=font)
        if bb[2] - bb[0] <= w * 0.9 or size < 10:
            break
        size -= 2
    bb = d.textbbox((0, 0), text, font=font)
    d.text(((w - (bb[2] - bb[0])) / 2 - bb[0], (h - (bb[3] - bb[1])) / 2 - bb[1]), text, fill=(15, 15, 15), font=font)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def road_texture(w: int, h: int, rng) -> np.ndarray:
    base = rng.integers(60, 120, (h // 8, w // 8, 3), dtype=np.uint8)
    tex = cv2.resize(base, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    tex = cv2.GaussianBlur(tex, (0, 0), 3)
    for y in range(0, h * 2, 90):  # 구조물 같은 가로 에지
        cv2.line(tex, (0, y), (w * 2, y + 40), (160, 160, 150), 3)
    return tex


def name_time(path: Path) -> datetime:
    m = re.search(r"(\d{8})_(\d{6})", path.name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def encoder(path: Path, w: int, h: int, bitrate: str):
    created = name_time(path).strftime("%Y-%m-%dT%H:%M:%S")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-b:v", bitrate, "-pix_fmt", "yuv420p",
           "-metadata", f"creation_time={created}", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def dashcam_finalize(path: Path, dur: float, rng) -> None:
    """실제 블랙박스 파일처럼 꾸민다: 제조사 G센서 상자(가상 'gsen')를 끝에 붙이고,
    파일 수정 시각을 녹화 종료 시각(파일명 시각 + 길이)으로 맞춘다. 파일명 = 녹화 시작 규칙."""
    n = int(dur * 10)
    payload = rng.normal(0, 0.05, (n, 3)).astype(">f4").tobytes()
    with open(path, "ab") as f:
        f.write(struct.pack(">I4s", 8 + len(payload), b"gsen") + payload)
    end = (name_time(path) + timedelta(seconds=dur)).timestamp()
    os.utime(path, (end, end))


def make_clip(path: Path, w: int, h: int, dur: float, impact: float | None, plate: np.ndarray | None, seed: int):
    rng = np.random.default_rng(seed)
    tex = road_texture(w, h, rng)
    enc = encoder(path, w, h, bitrate=f"{max(w * h * 3 // 1000, 2000)}k")
    gt = []
    n = int(dur * FPS)
    s = w / 1280
    for i in range(n):
        t = i / FPS
        # 완만한 주행 이동 + 미세 진동
        ox = int(w / 2 + 40 * s * np.sin(t * 0.3)) + rng.integers(-1, 2)
        oy = int(h / 2 + t * 6 * s) % h
        frame = tex[oy:oy + h, ox:ox + w].copy() if ox + w <= tex.shape[1] else tex[:h, :w].copy()
        shake = 0
        if impact is not None and impact <= t < impact + 0.6:
            shake = int(60 * s * np.exp(-(t - impact) * 5))
        if plate is not None:
            # 앞차 번호판: 0~12초 다가오며 커짐, 이후 멀어짐
            pw = int((40 + 160 * np.clip(t / 12, 0, 1) - 80 * np.clip((t - 12) / 8, 0, 1)) * s)
            ph = int(pw * 155 / 335)
            cx = int(w * 0.5 + 60 * s * np.sin(t * 0.7))
            cy = int(h * 0.62)
            x1, y1 = cx - pw // 2, cy - ph // 2
            p = cv2.resize(plate, (pw, ph), interpolation=cv2.INTER_AREA)
            # 시점에 따른 모션 블러 (6~9초 구간은 선명, 나머지는 흐림)
            k = 1 if 6 <= t <= 9 else int((5 + 10 * abs(np.sin(t * 2))) * s)
            if k > 1:
                ker = np.zeros((k, k), np.float32)
                ker[k // 2, :] = 1 / k
                p = cv2.filter2D(p, -1, ker)
            car = (40, 40, 45)
            cv2.rectangle(frame, (x1 - pw, y1 - ph * 3), (x1 + pw * 2, y1 + ph * 2), car, -1)
            frame[y1:y1 + ph, x1:x1 + pw] = p
            gt.append((t, [x1, y1, x1 + pw, y1 + ph]))
        if shake:
            dx, dy = (int(v) for v in rng.integers(-shake, shake + 1, 2))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            if gt and gt[-1][0] == t:
                b = gt[-1][1]
                gt[-1] = (t, [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy])
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    enc.wait()
    dashcam_finalize(path, dur, rng)
    if path.stem.endswith("_F"):
        # 10fps 샘플 시각에 맞춘 정답만 저장. 번호판이 없는 클립은 빈 목록.
        frames = [{"t": round(t, 3), "boxes": [b]} for t, b in gt if abs(t * 10 - round(t * 10)) < 1e-6]
        path.with_suffix(".gt.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--width", type=int, default=1280)
    a = ap.parse_args()
    # 후방·축소 영상(절반 크기)도 yuv420p 인코딩이 되도록 4의 배수로 맞춘다
    w = a.width // 4 * 4
    h = (w * 9 // 16) // 4 * 4
    root = Path(a.out)
    for d in ("Driving", "Driving_Shock", "Parking", "Parking_Shock", "Manual", "Safety_Box"):
        (root / d).mkdir(parents=True, exist_ok=True)
    plate = plate_image("12가3456")
    # 이벤트 클립 30초 전에 시작한 일반 주행 파일 (충격 전 15초 확보용 이어붙이기 검증)
    # 그 앞에 끊김 없이 이어지는 파일 하나 더 (인수 시험 도구의 연속성 분석 검증)
    make_clip(root / "Driving/REC_20261101_101430_F.MP4", w // 2, h // 2, 30, None, None, 5)
    make_clip(root / "Driving/REC_20261101_101500_F.MP4", w, h, 30, None, None, 4)
    make_clip(root / "Driving_Shock/REC_20261101_101530_F.MP4", w, h, 20, 10.0, plate, 1)
    make_clip(root / "Driving_Shock/REC_20261101_101530_R.MP4", w // 2, h // 2, 20, 10.0, None, 2)
    make_clip(root / "Manual/REC_20261101_103000_F.MP4", w, h, 20, None, None, 3)
    print(f"합성 카드 생성: {root} ({w}x{h})")


if __name__ == "__main__":
    main()
