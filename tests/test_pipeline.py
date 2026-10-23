import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from platecap.profiles import INAVI_Z9900, detect_profile  # noqa: E402
from platecap.score import legibility, sharpness  # noqa: E402
from platecap.track import Candidate, Tracker, iou  # noqa: E402


@pytest.fixture(scope="session")
def card(tmp_path_factory):
    out = tmp_path_factory.mktemp("card")
    subprocess.run([sys.executable, str(ROOT / "tools/make_synthetic.py"), str(out), "--width", "960"], check=True)
    return out


def test_profile_parse():
    from datetime import datetime

    ts, ch = INAVI_Z9900.parse_name(Path("REC_20250701_102530_F.MP4"))
    assert ts == datetime(2025, 7, 1, 10, 25, 30) and ch == "F"
    assert INAVI_Z9900.parse_name(Path("IMG_0001.MP4")) is None


def test_iou_and_tracker():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    tr = Tracker()
    for i in range(5):
        tr.update([Candidate(i * 0.1, i, (i, 0, 100 + i, 45), 0.9, {"total": 0.5}),
                   Candidate(i * 0.1, i, (500, 0, 600, 45), 0.9, {"total": 0.5})])
    assert len(tr.tracks) == 2 and all(len(t.items) == 5 for t in tr.tracks)


def test_sharpness_drops_with_blur():
    import cv2

    rng = np.random.default_rng(0)
    img = (rng.random((60, 130)) > 0.5).astype(np.uint8) * 255
    blurred = cv2.blur(img, (9, 1))
    assert sharpness(img) > 2 * sharpness(blurred)
    big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    frame = np.dstack([big] * 3)
    s = legibility(frame, (0, 0, big.shape[1], big.shape[0]), 0.9, ref_px=130)
    assert s["size"] == 1.0 and 0 < s["total"] <= 1


def test_end_to_end(card, tmp_path):
    assert detect_profile(card) is INAVI_Z9900
    subprocess.run([sys.executable, "-m", "platecap", "run", str(card), "--out", str(tmp_path), "--use-gt"],
                   check=True, cwd=ROOT)
    meta = json.loads((tmp_path / "REC_20261101_101530_F.json").read_text(encoding="utf-8"))
    assert meta["impact"]["method"] == "video"
    assert abs(meta["impact"]["time"] - 10.0) <= 0.3
    # 직전 주행 파일을 이어붙여 충격 전 15초를 확보한다
    assert [s["file"] for s in meta["segments"]] == ["REC_20261101_101500_F.MP4", "REC_20261101_101530_F.MP4"]
    assert meta["window"][0] == pytest.approx(meta["impact"]["time"] - 15, abs=0.05)
    best = meta["outputs"][0]
    assert 6.0 <= best["t"] <= 9.0, "선명 구간(6~9초)에서 최적 프레임을 골라야 한다"
    assert (tmp_path / best["file"]).exists() and (tmp_path / best["plate"]).exists()

    manual = json.loads((tmp_path / "REC_20261101_103000_F.json").read_text(encoding="utf-8"))
    assert manual["outputs"] == [] and "번호판을 찾지 못했습니다" in manual["note"]
    assert (tmp_path / "report.html").exists()

    # 재실행 시 처리 기록으로 건너뛴다
    r = subprocess.run([sys.executable, "-m", "platecap", "run", str(card), "--out", str(tmp_path), "--use-gt"],
                       check=True, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert r.stdout.count("건너뜀") == 2


MODEL = ROOT / "models" / "lp_yolov11n.onnx"
PHOTO = ROOT / "testdata" / "commons" / "SeoulGangseoPoliceStationPatrolCar.JPG.jpg"


@pytest.mark.skipif(not (MODEL.exists() and PHOTO.exists()), reason="모델 또는 시험 사진 없음")
def test_real_model_on_photo_clip(tmp_path):
    card = tmp_path / "card"
    clip = card / "Driving_Shock" / "REC_20261101_120000_F.MP4"
    subprocess.run([sys.executable, str(ROOT / "tools/make_photo_clip.py"), str(PHOTO), str(clip),
                    "--focus", "0.23", "0.66", "--width", "1280"], check=True)
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "platecap", "run", str(card), "--out", str(out)], check=True, cwd=ROOT)
    meta = json.loads((out / "REC_20261101_120000_F.json").read_text(encoding="utf-8"))
    best = max(meta["outputs"], key=lambda o: o["scores"]["total"])
    assert best["scores"]["conf"] >= 0.5
    assert 6.0 <= best["t"] <= 9.0, "선명 구간에서 실제 번호판 프레임을 골라야 한다"
