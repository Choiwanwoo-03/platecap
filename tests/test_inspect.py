import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from platecap import inspect_card  # noqa: E402
from platecap.inspect_card import MediaInfo, inspect, media_info, mp4_boxes, riff_chunks  # noqa: E402

OK_MP4 = struct.pack(">I4s", 8, b"free")


def make_card(root: Path, files: dict[str, bytes]) -> Path:
    """영상으로는 열리지 않는 작은 가짜 파일로 된 카드."""
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def snapshot(root: Path) -> dict:
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in [root, *root.rglob("*")]}


def run_inspect(card: Path, out: Path) -> dict:
    dest = inspect(card, out, log=lambda m: None)
    assert (dest / "report.md").exists()
    return json.loads((dest / "report.json").read_text(encoding="utf-8"))


def link_dir(link: Path, target: Path) -> None:
    if os.name == "nt":  # junction은 관리자 권한 없이 만들 수 있다
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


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


# ---------------------------------------------------------------- 출력 경로가 카드 안이면 거부
@pytest.mark.parametrize("sub", [".", "인수시험", "Driving/a/b", "없는폴더/../인수시험", "../card/인수시험"])
def test_out_inside_card_rejected(tmp_path, sub):
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    before = snapshot(card)
    with pytest.raises(ValueError, match="카드"):
        inspect(card, card / sub, log=lambda m: None)
    assert snapshot(card) == before


def test_default_relative_out_inside_card_rejected(tmp_path):
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    before = snapshot(card)
    r = subprocess.run([sys.executable, "-m", "platecap", "inspect", "."], cwd=card, capture_output=True,
                       text=True, encoding="utf-8", env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"})
    assert snapshot(card) == before
    assert r.returncode == 1 and "카드" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("linked", ["out", "root"])
def test_out_inside_card_through_link_rejected(tmp_path, linked):
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    link = tmp_path / "link"
    link_dir(link, card)
    before = snapshot(card)
    root, out = (card, link / "인수시험") if linked == "out" else (link, card / "인수시험")
    with pytest.raises(ValueError, match="카드"):
        inspect(root, out, log=lambda m: None)
    assert snapshot(card) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows 경로 규칙")
@pytest.mark.parametrize("spell", [str.swapcase, lambda s: "\\\\?\\" + s, lambda s: s.replace("\\", "/")])
def test_out_inside_card_windows_spelling_rejected(tmp_path, spell):
    card = make_card(tmp_path / "Card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    before = snapshot(card)
    with pytest.raises(ValueError, match="카드"):
        inspect(card, Path(spell(str(card))) / "인수시험", log=lambda m: None)
    assert snapshot(card) == before


def test_out_on_card_drive_root_rejected(tmp_path, monkeypatch):
    def no_walk(root):  # 거부하지 못해도 드라이브 전체를 훑지는 않게 한다
        raise RuntimeError("거부하지 않고 진행함")

    monkeypatch.setattr(inspect_card.os, "walk", no_walk)
    with pytest.raises(ValueError, match="카드"):
        inspect(Path(tmp_path.anchor), tmp_path / "인수시험", log=lambda m: None)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("sub", ["인수시험", "card2", "card/../인수시험"])
def test_out_beside_card_allowed(tmp_path, sub):
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    before = snapshot(card)
    assert len(run_inspect(card, tmp_path / sub)["files"]) == 1
    assert snapshot(card) == before


@pytest.mark.parametrize("prefix", ["", pytest.param("\\\\?\\", marks=pytest.mark.skipif(os.name != "nt", reason="Windows 경로 표기"))])
def test_out_leaving_card_through_missing_folder(tmp_path, prefix):
    """카드 안의 없는 폴더를 거쳐 밖으로 나가는 경로. 중간 폴더를 카드에 만들면 안 된다."""
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    before = snapshot(card)
    out = Path(prefix + os.path.join(str(card), "없는폴더", "..", "..", "out"))
    try:
        run_inspect(card, out)
    finally:
        assert snapshot(card) == before
    assert len(list((tmp_path / "out").glob("inspect_*/report.md"))) == 1


# ---------------------------------------------------------------- 파일 하나 때문에 보고서를 잃지 않는다
def test_mixed_channel_names(tmp_path, monkeypatch):
    card = make_card(tmp_path / "card", {f"Driving/{n}": OK_MP4 for n in (
        "REC_20261101_101500_F.MP4", "20261101_101600.mp4")})
    monkeypatch.setattr(inspect_card, "media_info", lambda p: MediaInfo(duration=60.0))
    d = run_inspect(card, tmp_path / "out")
    assert [(g["channel"], g["n"]) for g in d["timing"]["groups"]] == [(None, 1), ("F", 1)]


@pytest.mark.parametrize("tail", [0, 4, 7])
def test_truncated_extended_size(tmp_path, tail):
    """확장 크기(size == 1) 헤더가 8바이트 뒤에서 잘린 파일."""
    card = make_card(tmp_path / "card", {
        "Driving/REC_20261101_101500_F.MP4": OK_MP4,
        "Manual/REC_20261101_101600_F.MP4": OK_MP4 + struct.pack(">I4s", 1, b"mdat") + b"\0" * tail})
    d = run_inspect(card, tmp_path / "out")
    assert "mdat" in d["structure"]["Manual"]["note"] and "잘림" in d["structure"]["Manual"]["note"]
    assert d["structure"]["Driving"]["note"] == ""


def test_extended_size_ok(tmp_path):
    p = tmp_path / "a.mp4"
    p.write_bytes(struct.pack(">I4sQ", 1, b"mdat", 20) + b"data" + OK_MP4)
    boxes, msg = mp4_boxes(p)
    assert [(b["path"], b["size"]) for b in boxes] == [("mdat", 20), ("free", 8)] and msg == ""


@pytest.mark.parametrize("data", [
    b"RIFF\x10",  # 크기 칸이 잘림
    b"RIFF" + struct.pack("<I", 1000) + b"AVI " + b"LIST" + struct.pack("<I", 900) + b"movi" + b"00dc\0",  # LIST 안에서 잘림
], ids=["riff-header", "in-list"])
def test_truncated_avi(tmp_path, data):
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4, "Etc/20261101_101600.avi": data})
    assert "잘림" in run_inspect(card, tmp_path / "out")["structure"]["Etc"]["note"]


def chunk(cid: bytes, body: bytes, size: int | None = None) -> bytes:
    return cid + struct.pack("<I", len(body) if size is None else size) + body


@pytest.mark.parametrize("body, where", [
    (chunk(b"LIST", b"movi" + b"00dc\0", 900), "LIST:movi"),                                  # LIST가 파일 끝을 넘음
    (chunk(b"LIST", b"movi" + chunk(b"00dc", b"ab", 900)), "LIST:movi/00dc"),                 # 청크가 부모 끝을 넘음
    (chunk(b"LIST", b"hdrl" + chunk(b"LIST", b"strl", 40)) + chunk(b"idx1", b"\0" * 64), "LIST:hdrl/LIST:strl"),
    (chunk(b"idx1", b"ab", 900), "idx1"),
    (chunk(b"LIST", b"movi" + b"00dc\0"), "LIST:movi/"),                                      # 청크 헤더가 중간에 끝남
    (chunk(b"LIST", b"", 0) + chunk(b"idx1", b""), "LIST"),                                   # 종류 4바이트가 없음
], ids=["list-eof", "chunk-parent", "list-parent", "leaf-eof", "header", "list-type"])
def test_riff_inner_overrun(tmp_path, body, where):
    """바깥 RIFF 크기는 맞고 안쪽만 잘린 AVI도 비고에 남긴다."""
    card = make_card(tmp_path / "card", {"Etc/20261101_101600.avi": chunk(b"RIFF", b"AVI " + body)})
    note = run_inspect(card, tmp_path / "out")["structure"]["Etc"]["note"]
    assert note.startswith(where) and "잘림" in note


def test_riff_odd_chunk_ok(tmp_path):
    p = tmp_path / "a.avi"
    p.write_bytes(chunk(b"RIFF", b"AVI " + chunk(b"LIST", b"movi" + chunk(b"00dc", b"abc") + b"\0") + chunk(b"idx1", b"abc")))
    chunks, msg = riff_chunks(p)
    assert [c["path"] for c in chunks] == ["LIST:movi", "LIST:movi/00dc", "idx1"] and msg == ""


def box(typ: bytes, body: bytes, size: int | None = None) -> bytes:
    return struct.pack(">I4s", 8 + len(body) if size is None else size, typ) + body


@pytest.mark.parametrize("data, where", [
    (box(b"moov", box(b"trak", b"", 900)), "moov/"),                    # 파일 끝을 넘음
    (box(b"moov", box(b"trak", b"", 12)) + OK_MP4, "moov/"),            # 부모 끝만 넘음
    (box(b"moov", box(b"mdat", b"", 1)) + b"\0" * 32, "moov/"),         # 확장 크기 칸이 부모 끝을 넘음
    (box(b"moov", b"\0" * 5) + OK_MP4, "moov/"),                        # 상자 헤더가 중간에 끝남
    (box(b"moov", box(b"meta", b"\0\0")) + OK_MP4, "moov/"),            # version/flags 4바이트가 잘림
], ids=["eof", "parent", "ext-size", "header", "meta"])
def test_mp4_inner_overrun(tmp_path, data, where):
    p = tmp_path / "a.mp4"
    p.write_bytes(data)
    assert mp4_boxes(p)[1].startswith(where)


def test_mp4_short_hdlr(tmp_path):
    """짧은 hdlr에서 다음 상자의 바이트를 트랙 종류로 읽지 않는다."""
    p = tmp_path / "a.mp4"
    p.write_bytes(box(b"moov", box(b"trak", box(b"mdia", box(b"hdlr", b"\0" * 4) + box(b"free", b"abcdefgh")))))
    boxes, _ = mp4_boxes(p)
    assert inspect_card.mp4_track_handlers(p, boxes) == ["?"]


def test_unreadable_structure(tmp_path, monkeypatch):
    def bad(path):
        raise OSError("읽기 오류")

    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    monkeypatch.setattr(inspect_card, "mp4_boxes", bad)
    assert "읽기 오류" in run_inspect(card, tmp_path / "out")["structure"]["Driving"]["note"]


def test_impossible_date_in_profile_name(tmp_path):
    card = make_card(tmp_path / "card", {"Manual/REC_20261399_101500_F.MP4": OK_MP4})
    f = run_inspect(card, tmp_path / "out")["files"][0]
    assert f["ts"] is None and not f["profile_match"]


def test_mtime_out_of_range(tmp_path, monkeypatch):
    """FAT 날짜 칸이 비면 1601년으로 읽히고, Windows의 fromtimestamp는 이 값에서 OSError를 낸다."""
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    os.utime(card / "Driving/REC_20261101_101500_F.MP4", (-11644473000, -11644473000))
    monkeypatch.setattr(inspect_card, "media_info", lambda p: MediaInfo(duration=60.0))
    d = run_inspect(card, tmp_path / "out")
    assert len(d["files"]) == 1 and d["timing"]["groups"][0]["n"] == 1


@pytest.mark.parametrize("t", [float("inf"), float("nan"), 1e20])
def test_mtime_iso_unreadable(t):
    assert inspect_card.mtime_iso(t) is None


def test_mtime_none(tmp_path, monkeypatch):
    """OS와 상관없이, 수정 시각을 읽지 못한 파일은 수정 시각 비교에서만 빠진다."""
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    monkeypatch.setattr(inspect_card, "mtime_iso", lambda t: None)
    monkeypatch.setattr(inspect_card, "media_info", lambda p: MediaInfo(duration=60.0))
    t = run_inspect(card, tmp_path / "out")["timing"]
    assert t["groups"][0]["n"] == 1 and t["mtime_minus_name"] == []


def test_undecodable_file_name(tmp_path):
    """UTF-8로 쓸 수 없는 이름(짝 없는 서로게이트)이 있어도 보고서를 쓴다."""
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    try:
        (card / "a\udc80.txt").write_bytes(b"x")
    except OSError:
        pytest.skip("이 파일 시스템은 이런 이름을 만들 수 없음")
    assert len(run_inspect(card, tmp_path / "out")["other_files"]) == 1


def test_undecodable_video_name_cli(tmp_path):
    """이런 이름의 영상에서 프레임 추출이 실패해도 로그 출력 때문에 멈추지 않는다."""
    card = make_card(tmp_path / "card", {"Driving/REC_20261101_101500_F.MP4": OK_MP4})
    try:
        (card / "a\udc80.mp4").write_bytes(OK_MP4)
    except OSError:
        pytest.skip("이 파일 시스템은 이런 이름을 만들 수 없음")
    r = subprocess.run([sys.executable, "-m", "platecap", "inspect", str(card), "--out", str(tmp_path / "out")],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "utf-8:strict"})
    assert r.returncode == 0, r.stderr
    assert len(list((tmp_path / "out").glob("inspect_*/report.md"))) == 1
