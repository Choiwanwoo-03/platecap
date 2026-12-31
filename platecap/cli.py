"""명령줄 진입점. GUI 없이도 전체 처리가 된다 (설계서 5).

예)
  python -m platecap run E:\\ --out 결과
  python -m platecap file REC_..._F.MP4 --out 결과 --prior 10
  python -m platecap gui
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .profiles import detect_profile
from .runner import Options, collect_jobs, run


def options(args) -> Options:
    return Options(
        out=Path(args.out), model=Path(args.model) if args.model else None, conf=args.conf,
        annot=Path(args.annot) if args.annot else None, use_gt=args.use_gt,
        fuse=not args.no_fuse, force=args.force,
    )


def log(msg: str) -> None:
    print(msg, flush=True)


def cmd_run(args) -> None:
    root = Path(args.root)
    prof = detect_profile(root)
    if prof is None:
        sys.exit(f"알려진 블랙박스 폴더 구조가 아닙니다: {root}. 'file' 명령으로 직접 지정하세요.")
    log(f"모델 프로필: {prof.name}")
    jobs = collect_jobs(root, prof)
    if not jobs:
        log("이벤트 파일이 없습니다.")
        return
    run(jobs, options(args), prof, root, log=log)


def cmd_file(args) -> None:
    run([(Path(args.video), args.prior)], options(args), log=log)


def cmd_inspect(args) -> None:
    from .inspect_card import OutInsideCardError, inspect

    try:
        inspect(Path(args.root), Path(args.out), max_media_per_folder=args.max_per_folder, log=log)
    except OutInsideCardError as ex:
        sys.exit(str(ex))


def cmd_gui(args) -> None:
    from .gui import main as gui_main

    gui_main(Path(args.out) if args.out else None)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="platecap", description="이벤트 영상 번호판 최적 프레임 추출")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("file", cmd_file)):
        p = sub.add_parser(name)
        p.add_argument("root" if name == "run" else "video")
        p.add_argument("--out", default="platecap_out")
        p.add_argument("--model", help="번호판 탐지 ONNX 모델")
        p.add_argument("--conf", type=float, default=0.25)
        p.add_argument("--annot", help="정답 JSON (모델 없이 파이프라인 검증용)")
        p.add_argument("--use-gt", action="store_true", help="영상 옆 *.gt.json 정답을 탐지 결과로 사용 (검증용)")
        p.add_argument("--no-fuse", action="store_true")
        p.add_argument("--force", action="store_true", help="처리 기록 무시")
        if name == "file":
            p.add_argument("--prior", type=float, default=None, help="충격 시점 사전값(초)")
        p.set_defaults(fn=fn)
    p = sub.add_parser("inspect", help="SD카드 인수 시험 보고서 (설계서 18.5)")
    p.add_argument("root")
    p.add_argument("--out", default="인수시험")
    p.add_argument("--max-per-folder", type=int, default=12, help="폴더마다 형식을 측정할 영상 수")
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("gui")
    p.add_argument("--out", default=None, help="결과 폴더 (기본: 문서\\platecap_결과)")
    p.set_defaults(fn=cmd_gui)
    args = ap.parse_args(argv)
    args.fn(args)
