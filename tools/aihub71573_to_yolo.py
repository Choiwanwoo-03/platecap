"""AI Hub 71573 (CCTV 기반 차량정보 및 교통정보 계측 데이터) 번호판 → YOLO 학습 데이터.

원천 zip(TS_/VS_)과 라벨 zip(TL_/VL_)을 압축 해제 없이 읽는다.
CCTV 4K 장면은 번호판이 작고 시점이 위에서 내려다보므로, 번호판 주변을 원본 해상도로 잘라
블랙박스 축소본과 비슷한 번호판 크기가 되게 한다.

- 세션 = 촬영 장소 + 카메라 방향. 이름은 public_aihub71573_<장소>_<방향> 이며 split_sessions.py 에서
  학습 전용으로 취급된다 (블랙박스 평가셋과 섞지 않음).
- 연속 프레임은 거의 같으므로 장소마다 고르게 --max-per-session 장만 쓴다.
- 박스 형식은 문서([x,y,w,h])와 예시([x1,y1,x2,y2])가 달라 자동 판별하고, --preview 로 확인 이미지를 남긴다.

사용: python tools/aihub71573_to_yolo.py <zip 폴더> <dataset> [--max-per-session 400] [--preview 20]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CROP_W, CROP_H = 1280, 720
MIN_VISIBLE = 0.6   # 잘린 번호판이 이 비율 이상 보이면 라벨, 미만이면 회색으로 지운다
MIN_PLATE_W = 8


def zip_names(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """UTF-8 플래그 없는 cp949 파일명을 복원해 {파일명(stem): ZipInfo}."""
    out = {}
    for info in zf.infolist():
        name = info.filename
        if not info.flag_bits & 0x800:
            try:
                name = name.encode("cp437").decode("cp949")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
        if not name.endswith("/"):
            out[Path(name).stem] = info
    return out


def pair_zips(folder: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for z in folder.rglob("*.zip"):
        if re.match(r"^[TV]S_", z.name):
            lab = z.with_name(re.sub(r"^([TV])S_", r"\1L_", z.name))
            if not lab.exists():
                lab = next((p for p in folder.rglob(lab.name)), None)
            if lab:
                pairs.append((z, lab))
    return sorted(pairs)


def read_labels(lab: Path) -> list[dict]:
    recs = []
    with zipfile.ZipFile(lab) as zf:
        for stem, info in zip_names(zf).items():
            if not info.filename.lower().endswith(".json"):
                continue
            d = json.loads(zf.read(info).decode("utf-8-sig"))
            raw = d.get("Raw_Data_Info.", d.get("Raw_Data_Info", {}))
            src = d.get("Source_Data_Info.", d.get("Source_Data_Info", {}))
            anns = d.get("annotations", d.get("Annotations", []))
            if isinstance(anns, dict):
                anns = [anns]
            plates = []
            for a in anns:
                lp = a.get("license_plate", a)
                for p in (lp if isinstance(lp, list) else [lp]):
                    if isinstance(p, dict) and "bbox" in p:
                        plates.append([float(v) for v in p["bbox"]])
            res = str(raw.get("resolution", "3840, 2160")).replace(" ", "").split(",")
            recs.append({
                "image": src.get("source_data_id", stem),
                "session": f"{raw.get('location_id', 'unk')}_{raw.get('cctv_number', '00')}",
                "size": (int(res[0]), int(res[1])) if len(res) == 2 else None,
                "plates": plates,
            })
    return recs


def guess_format(boxes: list[list[float]], size) -> str:
    """xyxy로 읽었을 때 번호판 비율(1~8)과 화면 안에 드는 비율이 더 그럴듯한 쪽을 고른다."""
    W, H = size or (3840, 2160)
    score = {"xyxy": 0, "xywh": 0}
    for b in boxes[:500]:
        x1, y1, a, c = b
        if a > x1 and c > y1:
            w, h = a - x1, c - y1
            score["xyxy"] += 1 <= w / h <= 8 and w < W * 0.3
        w, h = a, c
        score["xywh"] += h > 0 and 1 <= w / h <= 8 and x1 + w <= W and y1 + h <= H and w < W * 0.3
    return max(score, key=score.get)


def to_xyxy(b, fmt):
    return b if fmt == "xyxy" else [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def make_crops(img, plates, rng, n=1):
    H, W = img.shape[:2]
    cw, ch = min(CROP_W, W), min(CROP_H, H)
    out = []
    targets = [p for p in plates if p[2] - p[0] >= MIN_PLATE_W] or plates
    for _ in range(n):
        if not targets:
            break
        x1, y1, x2, y2 = targets[rng.integers(len(targets))]

        def place(lo_edge, hi_edge, size, total):
            # 번호판 전체가 들어가는 범위에서 무작위, 불가능하면 번호판 중심에 맞춘다.
            lo, hi = max(hi_edge - size, 0), min(lo_edge, total - size)
            if lo <= hi:
                return int(rng.uniform(lo, hi))
            return int(np.clip((lo_edge + hi_edge) / 2 - size / 2, 0, total - size))

        cx, cy = place(x1, x2, cw, W), place(y1, y2, ch, H)
        crop = img[cy:cy + ch, cx:cx + cw].copy()
        labels = []
        for px1, py1, px2, py2 in plates:
            ix1, iy1 = max(px1, cx), max(py1, cy)
            ix2, iy2 = min(px2, cx + cw), min(py2, cy + ch)
            inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
            area = max((px2 - px1) * (py2 - py1), 1)
            if inter <= 0:
                continue
            bx1, by1, bx2, by2 = ix1 - cx, iy1 - cy, ix2 - cx, iy2 - cy
            if inter / area >= MIN_VISIBLE and bx2 - bx1 >= MIN_PLATE_W:
                labels.append(((bx1 + bx2) / 2 / cw, (by1 + by2) / 2 / ch, (bx2 - bx1) / cw, (by2 - by1) / ch))
            else:
                crop[int(by1):int(by2), int(bx1):int(bx2)] = 114
        out.append((crop, labels))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zips")
    ap.add_argument("dataset")
    ap.add_argument("--max-per-session", type=int, default=400)
    ap.add_argument("--crops-per-image", type=int, default=1)
    ap.add_argument("--bbox", choices=["auto", "xyxy", "xywh"], default="auto")
    ap.add_argument("--preview", type=int, default=20, help="확인용 박스 그림 장수")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    raw = Path(a.dataset) / "raw"
    prev_dir = Path(a.dataset) / "preview_aihub71573"
    prev_dir.mkdir(parents=True, exist_ok=True)
    n_prev = 0
    stats = defaultdict(lambda: [0, 0])
    for src_zip, lab_zip in pair_zips(Path(a.zips)):
        recs = [r for r in read_labels(lab_zip) if r["plates"]]
        if not recs:
            print(f"라벨 없음: {lab_zip.name}")
            continue
        fmt = a.bbox if a.bbox != "auto" else guess_format([b for r in recs for b in r["plates"]], recs[0]["size"])
        print(f"{src_zip.name}: 라벨 {len(recs)}건, 박스 형식 {fmt}")
        by_sess = defaultdict(list)
        for r in recs:
            by_sess[r["session"]].append(r)
        with zipfile.ZipFile(src_zip) as zf:
            names = zip_names(zf)
            for sess, rs in by_sess.items():
                rs.sort(key=lambda r: r["image"])
                step = max(len(rs) / a.max_per_session, 1)
                picked = [rs[int(i * step)] for i in range(min(a.max_per_session, len(rs)))]
                d = raw / f"public_aihub71573_{sess}"
                (d / "images").mkdir(parents=True, exist_ok=True)
                (d / "labels").mkdir(parents=True, exist_ok=True)
                for r in picked:
                    info = names.get(r["image"])
                    if info is None:
                        continue
                    img = cv2.imdecode(np.frombuffer(zf.read(info), np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    plates = [to_xyxy(b, fmt) for b in r["plates"]]
                    for k, (crop, labels) in enumerate(make_crops(img, plates, rng, a.crops_per_image)):
                        stem = f"{r['image']}_{k}"
                        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        (d / "images" / f"{stem}.jpg").write_bytes(buf.tobytes())
                        (d / "labels" / f"{stem}.txt").write_text(
                            "\n".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in labels), encoding="utf-8")
                        stats[sess][0] += 1
                        stats[sess][1] += len(labels)
                        if n_prev < a.preview and labels:
                            vis = crop.copy()
                            H, W = vis.shape[:2]
                            for x, y, w, h in labels:
                                cv2.rectangle(vis, (int((x - w / 2) * W), int((y - h / 2) * H)),
                                              (int((x + w / 2) * W), int((y + h / 2) * H)), (0, 0, 255), 2)
                            ok, buf = cv2.imencode(".jpg", vis)
                            (prev_dir / f"{stem}.jpg").write_bytes(buf.tobytes())
                            n_prev += 1
    for s, (ni, nb) in sorted(stats.items()):
        print(f"  public_aihub71573_{s}: 이미지 {ni}장, 번호판 {nb}개")
    print(f"확인용 그림: {prev_dir} — 박스가 번호판에 맞는지 반드시 눈으로 확인하세요.")


if __name__ == "__main__":
    main()
