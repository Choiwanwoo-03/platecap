"""AI Hub 도구 검증. 실제 데이터 없이 문서의 스키마대로 만든 가짜 zip으로 확인한다."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import aihub  # noqa: E402
from aihub71573_to_yolo import guess_format  # noqa: E402

TREE = """\
    └─185.CCTV 기반 차량정보 및 교통정보 계측 데이터
        └─01-1.정식개방데이터
            └─Validation
                ├─02.라벨링데이터
                │  ├─VL_차량번호판인식_교차로_[cr01]비산사거리_04번.zip | 6 MB | 521146
                │  └─VL_차량번호판인식_이면도로_[sr07]부성카인테리어_01번.zip | 188 KB | 521170
                └─01.원천데이터
                    ├─VS_차량번호판인식_교차로_[cr01]비산사거리_04번.zip | 3 GB | 521000
                    └─VS_차량번호판인식_이면도로_[sr07]부성카인테리어_01번.zip | 170 MB | 521001
"""


def test_parse_tree_and_plan(tmp_path):
    items = aihub.parse_tree(TREE)
    assert len(items) == 4
    assert items[0]["path"].endswith("Validation/02.라벨링데이터/VL_차량번호판인식_교차로_[cr01]비산사거리_04번.zip")
    assert items[1]["gb"] == pytest.approx(188 / 1024 / 1024)
    tree = tmp_path / "tree.txt"
    tree.write_text(TREE, encoding="utf-8")
    plan = tmp_path / "plan.json"
    subprocess.run([sys.executable, str(ROOT / "tools/aihub.py"), "--tree", str(tree), "plan", "71573",
                    "--max-gb", "1", "--save", str(plan)], check=True)
    p = json.loads(plan.read_text(encoding="utf-8"))
    assert [x["location"] for x in p["items"]] == ["sr07"]
    assert p["items"][0]["source"]["key"] == "521001" and p["items"][0]["label"]["key"] == "521170"


def test_guess_format():
    xyxy = [[1325, 872, 1398, 893], [845, 937, 930, 962]]
    xywh = [[1325, 872, 73, 21], [845, 937, 85, 25]]
    assert guess_format(xyxy, (3840, 2160)) == "xyxy"
    assert guess_format(xywh, (3840, 2160)) == "xywh"


def _cp949_zip(path: Path, files: dict[str, bytes]):
    # AI Hub zip처럼 UTF-8 플래그 없이 cp949 파일명으로 저장
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            info = zipfile.ZipInfo(name.encode("cp949").decode("cp437"))
            zf.writestr(info, data)


@pytest.mark.parametrize("fmt", ["xyxy", "xywh"])
def test_convert(tmp_path, fmt):
    W, H = 3840, 2160
    img = np.full((H, W, 3), 90, np.uint8)
    plates = [(1500, 1200, 1620, 1240), (2600, 900, 2690, 930)]
    for x1, y1, x2, y2 in plates:
        cv2.rectangle(img, (x1, y1), (x2, y2), (240, 240, 240), -1)
    ok, jpg = cv2.imencode(".jpg", img)
    img_id = "C-220701_06_SR07_01_N0001"
    bbox = [list(p) if fmt == "xyxy" else [p[0], p[1], p[2] - p[0], p[3] - p[1]] for p in plates]
    label = {
        "Raw_Data_Info.": {"location_id": "sr07", "cctv_number": "01", "resolution": "3840, 2160"},
        "Source_Data_Info.": {"source_data_id": img_id},
        "annotations": [{"license_plate": [{"class_id": "no_01", "bbox": b}]} for b in bbox],
    }
    zips = tmp_path / "zips"
    zips.mkdir()
    _cp949_zip(zips / "VS_차량번호판인식_이면도로_[sr07]부성카인테리어_01번.zip", {f"이미지/{img_id}.jpg": jpg.tobytes()})
    _cp949_zip(zips / "VL_차량번호판인식_이면도로_[sr07]부성카인테리어_01번.zip",
               {f"라벨/{img_id}.json": json.dumps(label, ensure_ascii=False).encode("utf-8")})
    ds = tmp_path / "ds"
    subprocess.run([sys.executable, str(ROOT / "tools/aihub71573_to_yolo.py"), str(zips), str(ds),
                    "--crops-per-image", "3"], check=True)
    sess = ds / "raw" / "public_aihub71573_sr07_01"
    imgs = sorted((sess / "images").glob("*.jpg"))
    assert len(imgs) == 3
    for im in imgs:
        crop = cv2.imdecode(np.fromfile(str(im), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert crop.shape == (720, 1280)
        lines = (sess / "labels" / f"{im.stem}.txt").read_text(encoding="utf-8").split("\n")
        assert lines and lines[0]
        for ln in lines:
            _, x, y, w, h = map(float, ln.split())
            cx, cy = int(x * 1280), int(y * 720)
            assert crop[cy, cx] > 200, "라벨 중심이 흰 번호판 위에 있어야 한다"
            assert 2.5 < (w * 1280) / (h * 720) < 3.5
