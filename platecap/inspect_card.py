"""블랙박스 SD카드 인수 시험 (설계서 18.5). 카드는 읽기만 하고 보고서는 PC에 쓴다.

측정 항목
- 폴더 구조, 파일 수·용량·확장자, 파일명 규칙 일치 여부
- 영상 형식: 컨테이너, 코덱, 해상도, fps, 길이, 비트레이트, 스트림 구성(오디오·데이터·자막 트랙)
- 컨테이너 내부 구조: MP4 상자(box) / AVI RIFF 청크 목록. G센서·GPS 같은 제조사 데이터가 숨어 있는 곳
- 시각 규칙: 연속 주행 파일 간 간격, 파일 수정 시각과 파일명 시각의 차이, 내장 creation_time
  → "파일명 시각 = 녹화 시작 시각"인지 판정 (직전 파일 이어붙이기의 전제)
- 전방/후방 파일 짝, 영상 외 부속 파일(.txt/.gps/.nmea/.dat 등)
- 사람 확인용: 각 폴더 대표 파일의 첫·마지막 프레임 (화면에 찍힌 시계와 파일명 비교)
"""
from __future__ import annotations

import json
import os
import re
import statistics
import struct
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .profiles import PROFILES, detect_profile
from .video import downscale, ffmpeg_exe, iter_frames, write_png

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".ts"}
GENERIC_TS = re.compile(r"(?P<date>(?:19|20)\d{6})[_-]?(?P<time>\d{6})")
MP4_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts", b"dinf", b"meta", b"ilst", b"mvex", b"moof", b"traf"}
MP4_STANDARD = MP4_CONTAINERS | {
    b"ftyp", b"mdat", b"free", b"skip", b"wide", b"mvhd", b"tkhd", b"mdhd", b"hdlr", b"vmhd", b"smhd", b"nmhd",
    b"gmhd", b"dref", b"stsd", b"stts", b"stss", b"ctts", b"stsc", b"stsz", b"stco", b"co64", b"elst", b"sdtp",
    b"sgpd", b"sbgp", b"keys", b"uuid", b"pasp", b"colr", b"btrt", b"tref", b"iods", b"mfhd", b"tfhd", b"trun",
    b"tfdt", b"mehd", b"trex", b"sidx", b"mfra", b"\xa9too", b"\xa9nam", b"\xa9day", b"\xa9xyz", b"data",
}


# ---------------------------------------------------------------- ffmpeg 정보
@dataclass
class StreamInfo:
    index: str
    kind: str          # Video / Audio / Data / Subtitle
    codec: str
    detail: str
    handler: str = ""


@dataclass
class MediaInfo:
    container: str = ""
    duration: float | None = None
    bitrate_kbps: int | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    vcodec: str = ""
    creation_time: str | None = None
    tags: dict = field(default_factory=dict)
    streams: list[StreamInfo] = field(default_factory=list)
    error: str = ""


def media_info(path: Path) -> MediaInfo:
    p = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    err = p.stderr
    mi = MediaInfo()
    m = re.search(r"Input #0, ([^,]+(?:,[^,]+)*?), from", err)
    mi.container = m.group(1) if m else ""
    if not m:
        mi.error = err.strip().splitlines()[-1] if err.strip() else "ffmpeg 출력 없음"
        return mi
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if d:
        mi.duration = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3))
    b = re.search(r"bitrate: (\d+) kb/s", err)
    mi.bitrate_kbps = int(b.group(1)) if b else None

    # 'Metadata:' 줄보다 깊게 들여쓴 줄이 그 블록의 키:값이다. 스트림 앞이면 전역, 뒤면 해당 스트림.
    cur_stream = None
    meta_indent = None
    for ln in err.splitlines():
        indent = len(ln) - len(ln.lstrip())
        if meta_indent is not None and indent <= meta_indent:
            meta_indent = None
        s = re.match(r"\s+Stream #(\d+:\d+)\S*: (\w+): (.*)", ln)
        if s:
            kind, rest = s.group(2), s.group(3)
            codec = rest.split(",")[0].split(" ")[0]
            cur_stream = StreamInfo(s.group(1), kind, codec, rest)
            mi.streams.append(cur_stream)
            if kind == "Video" and not mi.vcodec:
                mi.vcodec = codec
                r = re.search(r", (\d{2,5})x(\d{2,5})", rest)
                if r:
                    mi.width, mi.height = int(r.group(1)), int(r.group(2))
                f = re.search(r"([\d.]+) fps", rest)
                mi.fps = float(f.group(1)) if f else None
            continue
        if ln.strip() == "Metadata:":
            meta_indent = indent
            continue
        kv = re.match(r"\s+([^:]+?)\s*: (.*)", ln)
        if meta_indent is not None and kv:
            k, v = kv.group(1).strip(), kv.group(2).strip()
            if cur_stream is None:
                mi.tags[k] = v
                if k == "creation_time":
                    mi.creation_time = v
            elif k == "handler_name":
                cur_stream.handler = v
    return mi


# ---------------------------------------------------------------- 컨테이너 구조
def mp4_boxes(path: Path, limit: int = 400) -> tuple[list[dict], str]:
    """MP4/MOV 상자 트리. 반환: ([{path, size}], 이상 메시지)."""
    out: list[dict] = []
    total = path.stat().st_size

    def walk(f, start, end, prefix, depth):
        pos = start
        while pos + 8 <= end and len(out) < limit:
            f.seek(pos)
            hdr = f.read(8)
            size, typ = struct.unpack(">I4s", hdr)
            hlen = 8
            if size == 1:
                if pos + 16 > end:
                    return f"{prefix}{typ!r} 확장 크기 헤더 잘림 (위치 {pos}, 남은 {end - pos})"
                size = struct.unpack(">Q", f.read(8))[0]
                hlen = 16
            elif size == 0:
                size = end - pos
            if size < hlen or pos + size > end:
                return f"{prefix}{typ!r} 크기 이상 (위치 {pos}, 크기 {size}, 남은 {end - pos})"
            name = typ.decode("latin-1")
            out.append({"path": prefix + name, "size": size, "offset": pos})
            if typ in MP4_CONTAINERS and depth < 8:
                body = pos + hlen + (4 if typ == b"meta" else 0)  # meta는 version/flags 4바이트
                if hlen < size and pos + size < body:
                    return f"{prefix}{name}/ version/flags 잘림 (위치 {pos}, 크기 {size})"
                msg = walk(f, body, pos + size, prefix + name + "/", depth + 1)
                if msg:
                    return msg
            pos += size
        if pos < end and len(out) < limit:
            return f"{prefix} 끝에 해석하지 못한 {end - pos}바이트"
        return ""

    with open(path, "rb") as f:
        msg = walk(f, 0, total, "", 0)
    return out, msg


def mp4_track_handlers(path: Path, boxes: list[dict]) -> list[str]:
    """각 trak의 hdlr handler_type (vide/soun/meta/text/sbtl 등). 상자가 짧아 읽을 수 없으면 "?"."""
    res = []
    with open(path, "rb") as f:
        for b in boxes:
            if b["path"].endswith("trak/mdia/hdlr"):
                if b["size"] < 20:
                    res.append("?")
                    continue
                f.seek(b["offset"] + 8 + 8)  # header + version/flags + pre_defined
                res.append(f.read(4).decode("latin-1"))
    return res


def riff_chunks(path: Path, limit: int = 200) -> tuple[list[dict], str]:
    """AVI 청크 목록. 반환: ([{path, size}], 이상 메시지). 안쪽 청크는 처음 잘린 곳만 적는다."""
    out: list[dict] = []
    cuts: list[str] = []
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF":
            return out, "RIFF 아님"
        if len(head) < 12:
            return out, f"RIFF 헤더 잘림 ({len(head)}바이트)"
        total = path.stat().st_size

        def walk(start, end, prefix):
            pos = start
            while pos + 8 <= end and len(out) < limit:
                f.seek(pos)
                cid, size = struct.unpack("<4sI", f.read(8))
                name = cid.decode("latin-1")
                is_list = cid in (b"LIST", b"RIFF")
                if is_list and size >= 4:
                    name += ":" + f.read(4).decode("latin-1")
                if pos + 8 + size > end or (is_list and size < 4):
                    cuts.append(f"{prefix}{name} 청크 잘림 (위치 {pos}, 크기 {size}, 남은 {end - pos - 8})")
                out.append({"path": prefix + name, "size": size})
                if is_list:
                    walk(pos + 12, min(end, pos + 8 + size), f"{prefix}{name}/")
                pos += 8 + size + (size & 1)
            if pos < end and len(out) < limit:
                cuts.append(f"{prefix} 청크 헤더 잘림 (위치 {pos}, 남은 {end - pos})")

        walk(12, min(total, 8 + struct.unpack("<I", head[4:8])[0]), "")
        extra = total - (8 + struct.unpack("<I", head[4:8])[0])
    notes = cuts[:1]
    if extra < 0:
        notes.append(f"파일 잘림 (RIFF 크기보다 {-extra}바이트 모자람)")
    elif extra:
        notes.append(f"RIFF 뒤에 {extra}바이트 추가 데이터")
    return out, "; ".join(notes)


def container_structure(path: Path) -> dict | None:
    """대표 파일의 상자/청크 요약. MP4·AVI가 아니면 None."""
    ext = path.suffix.lower()
    if ext in (".mp4", ".mov"):
        boxes, msg = mp4_boxes(path)
        vendor = {b["path"] for b in boxes if b["path"].split("/")[-1].encode("latin-1") not in MP4_STANDARD}
        return {"boxes": [f"{b['path']} ({b['size']:,})" for b in boxes[:80]],
                "track_handlers": mp4_track_handlers(path, boxes), "vendor_boxes": sorted(vendor), "note": msg}
    if ext == ".avi":
        chunks, msg = riff_chunks(path)
        return {"boxes": [f"{c['path']} ({c['size']:,})" for c in chunks[:80]],
                "track_handlers": [], "vendor_boxes": [], "note": msg}
    return None


# ---------------------------------------------------------------- 파일 수집
@dataclass
class FileRec:
    rel: str
    folder: str
    size: int
    mtime: str | None  # 날짜 칸이 비었거나 깨져 읽을 수 없으면 None
    ts: str | None = None
    channel: str | None = None
    profile_match: bool = False
    media: MediaInfo | None = None


def mtime_iso(t: float) -> str | None:
    try:
        return datetime.fromtimestamp(t).isoformat(timespec="seconds")
    except (OSError, OverflowError, ValueError):  # Windows는 1970년 이전 값에서 OSError
        return None


def parse_ts(name: str, prof) -> tuple[datetime | None, str | None, bool]:
    if prof:
        try:
            r = prof.parse_name(Path(name))
        except ValueError:  # 규칙에는 맞지만 없는 날짜
            r = None
        if r:
            return r[0], r[1], True
    m = GENERIC_TS.search(name)
    if not m:
        return None, None, False
    try:
        ts = datetime.strptime(m.group("date") + m.group("time"), "%Y%m%d%H%M%S")
    except ValueError:
        return None, None, False
    ch = re.search(r"_([A-Za-z])\.\w+$", name)
    return ts, ch.group(1).upper() if ch else None, False


# ---------------------------------------------------------------- 시각 규칙 분석
def timing_analysis(recs: list[FileRec]) -> dict:
    """연속 파일 간격과 수정 시각으로 파일명 시각이 시작인지 끝인지 판정한다."""
    res: dict = {"groups": [], "mtime_minus_name": [], "verdict": "판정 불가", "reasons": []}
    by = defaultdict(list)
    for r in recs:
        if r.ts and r.media and r.media.duration:
            by[(r.folder, r.channel)].append(r)
    gaps_all = []
    for (folder, ch), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):  # 채널 미상은 None
        rs.sort(key=lambda r: r.ts)
        gaps = []
        for a, b in zip(rs, rs[1:]):
            dt = (datetime.fromisoformat(b.ts) - datetime.fromisoformat(a.ts)).total_seconds()
            gaps.append(round(dt - a.media.duration, 2))
        durs = [r.media.duration for r in rs]
        res["groups"].append({
            "folder": folder, "channel": ch, "n": len(rs),
            "duration_median": round(statistics.median(durs), 2),
            "duration_min": round(min(durs), 2), "duration_max": round(max(durs), 2),
            "gap_median": round(statistics.median(gaps), 2) if gaps else None,
            "gaps_sample": gaps[:10],
        })
        gaps_all += [g for g in gaps if abs(g) < 30]
    # 파일 수정 시각은 보통 녹화를 마치고 파일을 닫을 때 기록된다 (FAT, 2초 단위)
    diffs = []
    for r in recs:
        if r.ts and r.mtime and r.media and r.media.duration:
            d = (datetime.fromisoformat(r.mtime) - datetime.fromisoformat(r.ts)).total_seconds()
            diffs.append(round(d - r.media.duration, 1))
    res["mtime_minus_name"] = diffs[:20]
    if diffs:
        med = statistics.median(diffs)
        res["mtime_minus_name_median"] = med
        dur_med = statistics.median(r.media.duration for r in recs if r.media and r.media.duration)
        if abs(med) <= 5:
            res["verdict"] = "파일명 시각 = 녹화 시작 (수정 시각 ≈ 파일명 시각 + 길이)"
        elif abs(med + dur_med) <= 5:
            res["verdict"] = "파일명 시각 = 녹화 종료 (수정 시각 ≈ 파일명 시각)"
        else:
            res["verdict"] = f"판정 불가 (수정 시각 − (파일명 + 길이) 중앙값 {med:.0f}초; 시계·시간대 차이 가능)"
    # 영상 내장 creation_time과 파일명 시각의 차이. 시간 단위로 어긋나면 시간대 처리 방식 차이다.
    cdiffs = []
    for r in recs:
        if r.ts and r.media and r.media.creation_time:
            try:
                ct = datetime.fromisoformat(r.media.creation_time.replace("Z", "+00:00")).replace(tzinfo=None)
            except ValueError:
                continue
            cdiffs.append((ct - datetime.fromisoformat(r.ts)).total_seconds())
    if cdiffs:
        c = statistics.median(cdiffs)
        res["creation_minus_name_median_s"] = c
        hours, rem = divmod(abs(c), 3600)
        hint = ""
        if rem <= 5 or rem >= 3595:
            hint = " (시간 단위 차이: 내장 시각을 UTC로 변환해 기록한 것으로 보임)" if hours else " (파일명과 같은 시작 시각)"
        res["reasons"].append(f"내장 creation_time − 파일명 시각 중앙값 {c:+.0f}초{hint}")
    if gaps_all:
        g = statistics.median(gaps_all)
        res["reasons"].append(
            f"연속 파일 간격(다음 파일명 − (이전 파일명 + 이전 길이)) 중앙값 {g:+.1f}초: "
            + ("끊김 없이 이어짐" if abs(g) <= 2 else "간격 또는 겹침 있음"))
    res["reasons"].append("화면에 찍힌 시계(OSD)를 첫/마지막 프레임 그림에서 직접 확인해 판정을 확정한다.")
    return res


def event_overlap(recs: list[FileRec], prof) -> list[dict]:
    """이벤트 파일이 같은 시각의 주행 파일과 어떻게 겹치는지 (이벤트 파일이 주행 파일에서 잘라낸 것인지 확인)."""
    if not prof:
        return []
    normal = [r for r in recs if r.folder in prof.normal_folders and r.ts and r.media and r.media.duration]
    out = []
    for e in recs:
        if e.folder not in prof.event_folders or not e.ts:
            continue
        et = datetime.fromisoformat(e.ts)
        for n in normal:
            if n.channel != e.channel:
                continue
            nt = datetime.fromisoformat(n.ts)
            off = (et - nt).total_seconds()
            if -n.media.duration <= off <= n.media.duration:
                out.append({"event": e.rel, "normal": n.rel, "event_minus_normal_s": off})
    return out[:30]


# ---------------------------------------------------------------- 실행
class OutInsideCardError(ValueError):
    pass


def out_inside_root(root: Path, out: Path) -> bool:
    """out이 root와 같거나 그 안인지. out은 resolve()한 경로여야 한다 (상대 경로, `..`, 링크·junction)."""
    root = root.resolve()
    if out.is_relative_to(root):
        return True
    # `\\?\E:\`처럼 표기가 달라 문자열로는 못 잡는 경우. 아직 없는 폴더는 건너뛰고 상위 폴더를 비교한다.
    for p in (out, *out.parents):
        try:
            if p.samefile(root):
                return True
        except OSError:
            continue
    return False


def inspect(root: Path, out: Path, max_media_per_folder: int = 12, thumbs_per_folder: int = 2, log=print) -> Path:
    out = out.resolve()  # 검사한 경로에 그대로 쓴다. 원래 표기로 만들면 `카드/없는폴더/../..`에서 카드에 폴더가 생길 수 있다
    if out_inside_root(root, out):
        raise OutInsideCardError(f"결과 폴더를 카드 안에 둘 수 없습니다: {out}. --out으로 PC의 다른 폴더를 지정하세요.")
    raw_log = log

    def log(msg: str) -> None:  # 깨진 파일명을 출력하다 멈추지 않게 한다
        raw_log(msg.encode("utf-8", "backslashreplace").decode("utf-8"))

    prof = detect_profile(root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = out / f"inspect_{stamp}"
    (dest / "frames").mkdir(parents=True, exist_ok=True)
    log(f"카드: {root}  모델 프로필: {prof.name if prof else '없음'}")

    recs: list[FileRec] = []
    tree = Counter()
    ext_count = Counter()
    others = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(("System Volume Information", "$"))]
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            tree[rel_dir] += 1
            ext_count[p.suffix.lower()] += 1
            if p.suffix.lower() not in VIDEO_EXT:
                others.append({"rel": p.relative_to(root).as_posix(), "size": st.st_size})
                continue
            ts, ch, matched = parse_ts(fn, prof)
            recs.append(FileRec(
                rel=p.relative_to(root).as_posix(), folder=Path(rel_dir).parts[-1] if rel_dir != "." else ".",
                size=st.st_size, mtime=mtime_iso(st.st_mtime),
                ts=ts.isoformat() if ts else None, channel=ch, profile_match=matched,
            ))
    log(f"영상 {len(recs)}개, 기타 파일 {len(others)}개")

    # 폴더마다 최신 파일 위주로 영상 정보 측정 (전체를 다 열면 오래 걸린다)
    by_folder = defaultdict(list)
    for r in recs:
        by_folder[r.folder].append(r)
    structure = {}
    for folder, rs in sorted(by_folder.items()):
        rs.sort(key=lambda r: r.ts or r.rel)
        sample = rs[-max_media_per_folder:]
        for r in sample:
            r.media = media_info(root / r.rel)
        # 컨테이너 구조는 폴더마다 1개 파일
        rel = sample[-1].rel
        try:
            st = container_structure(root / rel)
        except Exception as ex:  # 읽기 실패는 보고서에 남긴다
            log(f"컨테이너 구조 분석 실패 {rel}: {ex}")
            st = {"boxes": [], "track_handlers": [], "vendor_boxes": [], "note": f"분석 실패: {ex}"}
        if st:
            structure[folder] = {"file": rel, **st}
        # 사람 확인용 첫/마지막 프레임
        for r in sample[-thumbs_per_folder:]:
            dur = r.media.duration if r.media else None
            for tag, t in (("first", 0.0), ("last", max((dur or 2) - 1.0, 0))):
                try:
                    for _, frame in iter_frames(root / r.rel, 5.0, t, t + 1.0):
                        write_png(dest / "frames" / f"{Path(r.rel).stem}_{tag}.png", downscale(frame, 1280))
                        break
                except Exception as ex:  # 디코드 실패는 보고서에 남긴다
                    log(f"프레임 추출 실패 {r.rel}: {ex}")
        log(f"  {folder}: {len(rs)}개 중 {len(sample)}개 측정")

    timing = timing_analysis(recs)
    overlap = event_overlap(recs, prof)
    pairs = Counter()
    keyed = defaultdict(set)
    for r in recs:
        if r.ts:
            keyed[(r.folder, r.ts)].add(r.channel)
    for chans in keyed.values():
        pairs["+".join(sorted(c or "?" for c in chans))] += 1

    data = {
        "root": str(root), "inspected_at": stamp, "profile": prof.name if prof else None,
        "known_profiles": [p.name for p in PROFILES],
        "tree": dict(sorted(tree.items())), "extensions": dict(ext_count),
        "other_files": others[:100], "structure": structure, "timing": timing,
        "event_overlap": overlap, "channel_pairs": dict(pairs),
        "files": [asdict(r) for r in recs],
    }
    # 깨진 파일명에는 UTF-8로 쓸 수 없는 글자가 있을 수 있어 \udc80 꼴로 남긴다
    (dest / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str),
                                      encoding="utf-8", errors="backslashreplace")
    (dest / "report.md").write_text(render_md(data, recs, prof), encoding="utf-8", errors="backslashreplace")
    log(f"보고서: {dest / 'report.md'}")
    return dest


def render_md(d: dict, recs: list[FileRec], prof) -> str:
    L = [f"# SD카드 인수 시험 보고서", "", f"- 카드: `{d['root']}`", f"- 측정 시각: {d['inspected_at']}",
         f"- 모델 프로필 일치: **{d['profile'] or '없음'}**", ""]
    L += ["## 1. 폴더 구조", "", "| 폴더 | 파일 수 |", "|---|---|"]
    L += [f"| `{k}` | {v} |" for k, v in d["tree"].items()]
    L += ["", "확장자: " + ", ".join(f"`{k or '(없음)'}` {v}" for k, v in d["extensions"].items()), ""]
    unmatched = [r.rel for r in recs if not r.profile_match]
    if prof:
        L += [f"프로필 파일명 규칙에 맞지 않는 영상 {len(unmatched)}개" + (": " + ", ".join(f"`{u}`" for u in unmatched[:10]) if unmatched else ""), ""]
    L += ["## 2. 영상 형식 (폴더별 표본)", "", "| 폴더 | 파일 | 컨테이너 | 코덱 | 해상도 | fps | 길이(초) | kb/s | 스트림 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        m = r.media
        if not m:
            continue
        st = " / ".join(f"{s.kind}:{s.codec}" + (f"({s.handler})" if s.handler else "") for s in m.streams)
        L.append(f"| {r.folder} | `{Path(r.rel).name}` | {m.container.split(',')[0]} | {m.vcodec} | "
                 f"{m.width}×{m.height} | {m.fps} | {m.duration} | {m.bitrate_kbps} | {st or m.error} |")
    tags = {k: v for r in recs if r.media for k, v in r.media.tags.items()}
    if tags:
        L += ["", "전역 메타데이터 예: " + ", ".join(f"`{k}`={v}" for k, v in list(tags.items())[:12])]
    L += ["", "## 3. 컨테이너 내부 구조 (G센서·GPS 데이터 위치 후보)", ""]
    for folder, s in d["structure"].items():
        L += [f"### {folder} — `{s['file']}`", "",
              f"- 트랙 종류: {', '.join(s['track_handlers']) or '-'}",
              f"- 표준이 아닌 상자: {', '.join(f'`{v}`' for v in s['vendor_boxes']) or '없음'}",
              f"- 비고: {s['note'] or '-'}", "", "<details><summary>상자 목록</summary>", "", "```"]
        L += s["boxes"] + ["```", "", "</details>", ""]
    t = d["timing"]
    L += ["## 4. 시각 규칙", "", f"**판정: {t['verdict']}**", ""]
    L += [f"- {x}" for x in t["reasons"]]
    L += ["", "| 폴더 | 채널 | 파일 수 | 길이 중앙값 | 최소 | 최대 | 연속 간격 중앙값 |", "|---|---|---|---|---|---|---|"]
    for g in t["groups"]:
        L.append(f"| {g['folder']} | {g['channel']} | {g['n']} | {g['duration_median']} | {g['duration_min']} | "
                 f"{g['duration_max']} | {g['gap_median']} |")
    if "mtime_minus_name_median" in t:
        L += ["", f"수정 시각 − (파일명 시각 + 길이) 중앙값: {t['mtime_minus_name_median']}초 (표본 {t['mtime_minus_name'][:8]})"]
    if d["event_overlap"]:
        L += ["", "이벤트 파일과 같은 시각의 주행 파일:", "", "| 이벤트 | 주행 파일 | 이벤트 − 주행 (초) |", "|---|---|---|"]
        L += [f"| `{o['event']}` | `{o['normal']}` | {o['event_minus_normal_s']:+.0f} |" for o in d["event_overlap"][:10]]
    L += ["", "## 5. 전방/후방 짝", "", ", ".join(f"{k}: {v}건" for k, v in d["channel_pairs"].items()) or "-", ""]
    if d["other_files"]:
        L += ["## 6. 영상 외 파일 (GPS·설정 등)", ""] + [f"- `{o['rel']}` ({o['size']:,} B)" for o in d["other_files"][:40]] + [""]
    L += ["## 7. 사람이 확인할 것", "",
          "- [ ] `frames/` 의 첫·마지막 프레임에 찍힌 시계와 파일명 시각 비교 → 시작/종료 판정 확정",
          "- [ ] 충격 이벤트 영상에서 실제 충격(버튼·방지턱) 시점이 몇 초에 있는지 확인 → 프로필 `event_folders` 사전값",
          "- [ ] 3장의 표준이 아닌 상자나 데이터 트랙이 G센서/GPS인지 확인",
          "- [ ] 위 결과로 `platecap/profiles.py` 갱신, 설계서 18.5 표에 기록", ""]
    return "\n".join(L)
