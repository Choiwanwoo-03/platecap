"""카드/폴더 단위 처리. 명령줄과 GUI가 같이 쓴다 (설계서 8)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .detect import AnnotationDetector, OnnxYoloDetector
from .pipeline import EventResult, process_event, save_meta, sha256
from .profiles import Profile
from .report import write_report

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "lp_yolov11n.onnx"


class Cancelled(Exception):
    pass


@dataclass
class Options:
    out: Path
    model: Path | None = None
    conf: float = 0.25
    annot: Path | None = None
    use_gt: bool = False
    fuse: bool = True
    force: bool = False


@dataclass
class Summary:
    results: list[EventResult] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    report: Path | None = None

    @property
    def n_images(self) -> int:
        return sum(len(r.outputs) for r in self.results)


def make_detector(opts: Options, video: Path):
    # 정답 파일을 명시하면 검증용 탐지기를 우선한다.
    if opts.annot:
        return AnnotationDetector(opts.annot)
    if opts.use_gt:
        return AnnotationDetector(video.with_suffix(".gt.json"))
    model = opts.model or (DEFAULT_MODEL if DEFAULT_MODEL.exists() else None)
    if model:
        return OnnxYoloDetector(model, conf=opts.conf)
    annot = video.with_suffix(".gt.json")
    if annot.exists():
        return AnnotationDetector(annot)
    raise RuntimeError("탐지기가 없습니다: ONNX 모델을 models 폴더에 두거나 --model 로 지정하세요.")


def ledger_load(out: Path) -> dict:
    p = out / "processed.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def ledger_save(out: Path, led: dict) -> None:
    (out / "processed.json").write_text(json.dumps(led, ensure_ascii=False, indent=1), encoding="utf-8")


def collect_jobs(root: Path, prof: Profile) -> list[tuple[Path, float | None]]:
    jobs = []
    for folder, prior in prof.event_folders.items():
        d = root / folder
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            parsed = prof.parse_name(f)
            if parsed and parsed[1] == prof.front_suffix:  # 1차는 전방만 (설계서 6.1)
                jobs.append((f, prior))
    return jobs


def pending_jobs(jobs, out: Path) -> list:
    """처리 기록에 없는 것만. 해시 대신 이름·크기로 빠르게 거른다 (GUI 표시용)."""
    names = {(v["name"], v.get("size")) for v in ledger_load(out).values()}
    return [j for j in jobs if (j[0].name, j[0].stat().st_size) not in names]


def find_neighbors(video: Path, prof: Profile | None, root: Path | None) -> list[tuple[Path, float]]:
    """같은 채널의 일반 주행 파일 중 이벤트 클립보다 먼저 시작한 것.

    파일명 시각을 클립 시작 시각으로 가정한다. 실물 카드로 확인 필요 (설계서 18.5).
    """
    if prof is None or root is None:
        return []
    me = prof.parse_name(video)
    if me is None:
        return []
    out = []
    for folder in prof.normal_folders:
        d = root / folder
        if not d.is_dir():
            continue
        for f in d.iterdir():
            p = prof.parse_name(f)
            if p and p[1] == me[1]:
                off = (p[0] - me[0]).total_seconds()
                if -120 <= off < 0:
                    out.append((f, off))
    return out


def run(
    jobs: list[tuple[Path, float | None]], opts: Options,
    prof: Profile | None = None, root: Path | None = None,
    log: Callable[[str], None] = print,
    on_event: Callable[[int, int, str], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Summary:
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    led = ledger_load(out)
    s = Summary()

    def progress(frac: float) -> None:
        if cancelled():
            raise Cancelled
        if on_progress:
            on_progress(frac)

    try:
        for i, (video, prior) in enumerate(jobs, 1):
            if cancelled():
                raise Cancelled
            if on_event:
                on_event(i, len(jobs), video.name)
            h = sha256(video)
            if h in led and not opts.force:
                log(f"[{i}/{len(jobs)}] 건너뜀(처리 기록 있음) {video.name}")
                s.skipped.append(video.name)
                continue
            t0 = time.perf_counter()
            log(f"[{i}/{len(jobs)}] 처리 중 {video.name}")
            try:
                det = make_detector(opts, video)
                res = process_event(video, out, det, prior, do_fuse=opts.fuse,
                                    neighbors=find_neighbors(video, prof, root), progress=progress)
            except Cancelled:
                raise
            except Exception as ex:  # 설계서 8: 실패 파일만 건너뛰고 기록
                log(f"    실패: {ex}")
                s.failed.append((video.name, str(ex)))
                continue
            save_meta(res, video, out, h)
            if sha256(video) != h:
                log("    경고: 처리 중 원본 파일이 변경되었습니다")
            led[h] = {"name": video.name, "size": video.stat().st_size, "event_id": res.event_id}
            s.results.append(res)
            imp = res.impact
            it = f"{imp['time']:.1f}초({imp['method']})" if imp["time"] is not None else "미추정"
            log(f"    충격 {it}, 정지영상 {len(res.outputs)}장, {time.perf_counter() - t0:.1f}초"
                + (f" — {res.note}" if res.note else ""))
    except Cancelled:
        log("사용자가 중단했습니다. 처리된 이벤트까지 저장합니다.")
    finally:
        ledger_save(out, led)
        if s.results:
            s.report = write_report(s.results, out)
            log(f"리포트: {s.report}")
    return s
