"""세션 단위 학습/검증/평가 분할 (설계서 9.3).

<dataset>/raw/<세션>/{images,labels} 를 세션 단위로 train/val/test에 배정하고 YOLO data.yaml을 쓴다.
같은 세션의 프레임은 한 분할에만 들어간다. 합성·공개 데이터 세션(이름이 synth_ 또는 public_ 으로 시작)은
학습에만 넣는다(단, --public-val N 이면 공개 세션 N곳을 검증용으로 뗀다). 평가 세션은 --test 로 직접 지정하는 것을 권장한다 (피사체 차량 단위 분리).

사용: python tools/split_sessions.py <dataset> [--test 세션 ...] [--val-ratio 0.2] [--seed 0]
결과: <dataset>/split.json, <dataset>/data.yaml, <dataset>/{train,val,test}.txt (이미지 경로 목록)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TRAIN_ONLY = ("synth_", "public_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--public-val", type=int, default=0, help="검증용으로 뗄 공개 데이터 세션(장소) 수")
    a = ap.parse_args()

    ds = Path(a.dataset).resolve()
    sessions = sorted(p.name for p in (ds / "raw").iterdir() if (p / "images").is_dir())
    fixed = [s for s in sessions if s.startswith(TRAIN_ONLY)]
    real = [s for s in sessions if s not in fixed]
    test = [s for s in a.test if s in real]
    rest = [s for s in real if s not in test]
    random.Random(a.seed).shuffle(rest)
    if not a.test:
        k = max(round(len(rest) * a.test_ratio), 1) if len(rest) >= 3 else 0
        test, rest = rest[:k], rest[k:]
    kv = max(round(len(rest) * a.val_ratio), 1) if len(rest) >= 2 else 0
    # 공개 데이터 일부 장소를 검증용으로 뗀다 (블랙박스 실측이 없을 때 학습 진행용. 실측 성능 아님)
    pub = sorted(s for s in fixed if s.startswith("public_"))
    random.Random(a.seed).shuffle(pub)
    pub_val = pub[:a.public_val]
    fixed = [s for s in fixed if s not in pub_val]
    split = {"train": sorted(rest[kv:] + fixed), "val": sorted(rest[:kv] + pub_val), "test": sorted(test)}

    for name, ss in split.items():
        imgs = [str(p) for s in ss for p in sorted((ds / "raw" / s / "images").glob("*.jpg"))]
        (ds / f"{name}.txt").write_text("\n".join(imgs), encoding="utf-8")
        print(f"{name}: 세션 {len(ss)}개, 이미지 {len(imgs)}장")
    (ds / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    (ds / "data.yaml").write_text(
        f"path: {ds.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: License_Plate\n",
        encoding="utf-8",
    )
    if not split["val"] or not split["test"]:
        print("경고: 실측 세션이 부족해 검증 또는 평가 분할이 비었습니다. 결과를 실측 성능으로 보고하지 마세요.")


if __name__ == "__main__":
    main()
