"""AI Hub 데이터 목록 조회·부분 다운로드 (Windows에서 WSL 없이 동작하는 aihubshell 대체).

API 키는 환경 변수 AIHUB_APIKEY 에서만 읽는다. 키를 명령줄이나 파일에 적지 않는다.
다운로드 전 AI Hub 웹에서 해당 데이터셋 '다운로드 신청'이 승인되어 있어야 한다.

사용:
  python tools/aihub.py list 71573 --grep 차량번호판인식
  python tools/aihub.py plan 71573 --split Validation --kind 차량번호판인식 --max-gb 15
  python tools/aihub.py download 71573 --keys 521069,521179 --out D:\\aihub
  python tools/aihub.py download 71573 --plan plan.json --out D:\\aihub
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://api.aihub.or.kr"
VER = "0.6"
UNITS = {"KB": 1 / 1024 / 1024, "MB": 1 / 1024, "GB": 1.0, "TB": 1024.0}


TREE_FILE: str | None = None  # --tree 로 저장된 목록 파일을 쓸 때


def fetch_tree(dataset: str) -> str:
    if TREE_FILE:
        return Path(TREE_FILE).read_text(encoding="utf-8", errors="replace")
    import time

    req = urllib.request.Request(f"{BASE}/info/{dataset}.do", headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(5):  # AI Hub API가 간헐적으로 502를 돌려준다
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


def parse_tree(text: str) -> list[dict]:
    """트리 텍스트에서 파일 항목을 뽑는다. 경로는 들여쓰기 깊이로 복원한다."""
    items, stack = [], []
    for line in text.splitlines():
        m = re.match(r"^(.*?)[├└]─(.+)$", line)
        if not m:
            continue
        depth = max(len(m.group(1)) - 4, 0) // 3  # 최상위 4칸 들여쓰기 뒤로 단계마다 3칸
        body = m.group(2).strip()
        stack = stack[:depth]
        f = re.match(r"^(.+?) \| ([\d.]+) (KB|MB|GB|TB) \| (\d+)$", body)
        if f:
            items.append({
                "path": "/".join(stack + [f.group(1)]), "name": f.group(1),
                "gb": float(f.group(2)) * UNITS[f.group(3)], "key": f.group(4),
            })
        else:
            stack.append(body)
    return items


def pair_key(name: str) -> str:
    # TS_/TL_/VS_/VL_ 접두어를 떼어 원천·라벨 짝을 맞춘다.
    return re.sub(r"^[TV][SL]_", "", name)


def cmd_list(a):
    items = parse_tree(fetch_tree(a.dataset))
    for it in items:
        if a.grep and a.grep not in it["path"]:
            continue
        print(f"{it['key']:>8}  {it['gb']:8.2f} GB  {it['path']}")


def cmd_plan(a):
    """원천+라벨 짝을 촬영 장소가 겹치지 않게, 용량 한도 안에서 작은 것부터 고른다."""
    items = parse_tree(fetch_tree(a.dataset))
    sel = [it for it in items if a.split in it["path"] and a.kind in it["name"]]
    src = {pair_key(it["name"]): it for it in sel if re.match(r"^[TV]S_", it["name"])}
    lab = {pair_key(it["name"]): it for it in sel if re.match(r"^[TV]L_", it["name"])}
    pairs = sorted(((src[k], lab[k]) for k in src.keys() & lab.keys()), key=lambda p: (p[0]["gb"], p[0]["name"]))
    plan, used, seen = [], 0.0, set()
    for s, l in pairs:
        loc = re.search(r"\[(\w+)\]", s["name"])
        loc = loc.group(1) if loc else s["name"]
        if loc in seen or used + s["gb"] + l["gb"] > a.max_gb:
            continue
        seen.add(loc)
        used += s["gb"] + l["gb"]
        plan.append({"location": loc, "source": s, "label": l})
    for p in plan:
        print(f"{p['location']:>5}  {p['source']['gb']:6.2f} GB  {p['source']['name']}")
    print(f"장소 {len(plan)}곳, 합계 {used:.1f} GB")
    out = Path(a.save)
    out.write_text(json.dumps({"dataset": a.dataset, "items": plan}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"계획 저장: {out}")


def merge_parts(root: Path) -> None:
    groups: dict[Path, list[Path]] = {}
    for p in root.rglob("*.part*"):
        m = re.match(r"^(.*)\.part(\d+)$", p.name)
        if m:
            groups.setdefault(p.with_name(m.group(1)), []).append(p)
    for target, parts in groups.items():
        parts.sort(key=lambda p: int(re.search(r"\.part(\d+)$", p.name).group(1)))
        print(f"병합: {target.name} ({len(parts)}개)")
        with open(target, "wb") as w:
            for p in parts:
                with open(p, "rb") as r:
                    shutil.copyfileobj(r, w, 1 << 22)
        for p in parts:
            p.unlink()


def cmd_download(a):
    key = os.environ.get("AIHUB_APIKEY")
    if not key:
        sys.exit("환경 변수 AIHUB_APIKEY 가 없습니다. PowerShell: $env:AIHUB_APIKEY = '<AI Hub에서 발급한 키>'")
    if a.plan:
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        keys = [x[k]["key"] for x in plan["items"] for k in ("label", "source")]
    else:
        keys = [k.strip() for k in a.keys.split(",") if k.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in keys:  # 한 번에 하나씩 받아 중단 시 재개 범위를 줄인다
        if (out / f".done_{k}").exists():
            print(f"[{k}] 이미 받음")
            continue
        tar = out / f"download_{k}.tar"
        url = f"{BASE}/down/{VER}/{a.dataset}.do?fileSn={k}"
        print(f"[{k}] 다운로드 중...", flush=True)
        req = urllib.request.Request(url, headers={"apikey": key, "User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tar, "wb") as w:
                done = 0
                while chunk := r.read(1 << 22):
                    w.write(chunk)
                    done += len(chunk)
                    print(f"\r    {done / 1e9:.2f} GB", end="", flush=True)
            print()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            tar.unlink(missing_ok=True)
            sys.exit(f"[{k}] 실패 HTTP {e.code}: {body}\n승인 여부와 API 키를 확인하세요.")
        with tarfile.open(tar) as t:
            t.extractall(out, filter="data")
        tar.unlink()
        merge_parts(out)
        (out / f".done_{k}").write_text("", encoding="utf-8")
    print(f"완료: {out}. 각 zip은 tools/aihub71573_to_yolo.py 가 직접 읽는다 (압축 해제 불필요).")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("dataset"); p.add_argument("--grep"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("plan"); p.add_argument("dataset")
    p.add_argument("--split", default="Validation"); p.add_argument("--kind", default="차량번호판인식")
    p.add_argument("--max-gb", type=float, default=15); p.add_argument("--save", default="aihub_plan.json")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("download"); p.add_argument("dataset"); p.add_argument("--out", required=True)
    g = p.add_mutually_exclusive_group(required=True); g.add_argument("--keys"); g.add_argument("--plan")
    p.set_defaults(fn=cmd_download)
    ap.add_argument("--tree", help="미리 저장한 파일 목록 텍스트 (API 장애 시)")
    a = ap.parse_args()
    global TREE_FILE
    TREE_FILE = a.tree
    a.fn(a)


if __name__ == "__main__":
    main()
