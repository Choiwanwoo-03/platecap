import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from platecap.inspect_card import media_info, mp4_boxes, riff_chunks  # noqa: E402


def test_inspect_synthetic_card(tmp_path):
    card = tmp_path / "card"
    subprocess.run([sys.executable, str(ROOT / "tools/make_synthetic.py"), str(card), "--width", "480"], check=True)
    before = {p: p.stat().st_mtime for p in card.rglob("*")}
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "platecap", "inspect", str(card), "--out", str(out)], check=True, cwd=ROOT)
    # 카드는 읽기만 한다
    assert {p: p.stat().st_mtime for p in card.rglob("*")} == before

    dest = next(out.glob("inspect_*"))
    d = json.loads((dest / "report.json").read_text(encoding="utf-8"))
    assert d["profile"] == "inavi_z9900"
    t = d["timing"]
    assert t["verdict"].startswith("파일명 시각 = 녹화 시작")
    driving = next(g for g in t["groups"] if g["folder"] == "Driving")
    assert driving["n"] == 2 and driving["gap_median"] == 0.0
    shock = next(g for g in t["groups"] if g["folder"] == "Driving_Shock" and g["channel"] == "F")
    assert shock["duration_median"] == 20.0
    assert any("creation_time" in r for r in t["reasons"])
    assert d["structure"]["Driving_Shock"]["vendor_boxes"] == ["gsen"]
    assert d["channel_pairs"].get("F+R") == 1
    ov = [o for o in d["event_overlap"] if o["event"].endswith("101530_F.MP4")]
    assert ov and ov[0]["event_minus_normal_s"] == 30
    frames = {p.name for p in (dest / "frames").glob("*.png")}
    assert "REC_20261101_101530_F_first.png" in frames and "REC_20261101_101530_F_last.png" in frames
    assert (dest / "report.md").read_text(encoding="utf-8").startswith("# SD카드 인수 시험 보고서")


def test_mp4_boxes_detects_truncation(tmp_path):
    card = tmp_path / "card"
    subprocess.run([sys.executable, str(ROOT / "tools/make_synthetic.py"), str(card), "--width", "320"], check=True)
    src = card / "Manual" / "REC_20261101_103000_F.MP4"
    boxes, msg = mp4_boxes(src)
    assert [b["path"] for b in boxes if "/" not in b["path"]][-1] == "gsen" and msg == ""
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(src.read_bytes()[: src.stat().st_size // 2])  # 전원 차단으로 잘린 파일 흉내
    _, msg = mp4_boxes(cut)
    assert "크기 이상" in msg
    assert media_info(src).duration == 20.0


def test_riff_chunks(tmp_path):
    import struct

    data = b"AVI " + b"LIST" + struct.pack("<I", 12) + b"hdrl" + b"avih" + struct.pack("<I", 0)
    p = tmp_path / "a.avi"
    p.write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data + b"GPSDATA!")
    chunks, msg = riff_chunks(p)
    assert [c["path"] for c in chunks] == ["LIST:hdrl", "LIST:hdrl/avih"]
    assert "8바이트 추가 데이터" in msg
