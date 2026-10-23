"""번호판 탐지기 미세조정 (Colab 또는 GPU PC에서 실행, 설계서 9.4).

시작 가중치는 morsetechlab/yolov11-license-plate-detection 의 v1n(.pt)이다 (AGPL-3.0).
학습 후 ONNX로 내보내고, 변환 전후 성능을 함께 기록한다.

Colab:
  !pip install ultralytics==8.3.* huggingface_hub
  !python train/train.py --data /content/dataset/data.yaml --epochs 60
결과: runs/detect/<이름>/weights/best.pt, best.onnx, metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default=None, help="시작 가중치 .pt (기본: HF에서 v1n 다운로드)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="kr_plate")
    a = ap.parse_args()

    from ultralytics import YOLO

    w = a.weights
    if w is None:
        from huggingface_hub import hf_hub_download

        w = hf_hub_download("morsetechlab/yolov11-license-plate-detection", "license-plate-finetune-v1n.pt")
    model = YOLO(w)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, name=a.name,
        # 블랙박스 영상 특성: 좌우 반전은 번호판 문자를 뒤집으므로 끈다. 블러·밝기 증강은 유지.
        fliplr=0.0, hsv_v=0.5, degrees=5, perspective=0.0005, close_mosaic=10,
    )
    run = Path(model.trainer.save_dir)
    best = YOLO(run / "weights" / "best.pt")
    m_pt = best.val(data=a.data, split="test", imgsz=a.imgsz)
    onnx = best.export(format="onnx", imgsz=a.imgsz, dynamic=True, simplify=True)
    m_onnx = YOLO(onnx, task="detect").val(data=a.data, split="test", imgsz=a.imgsz)
    metrics = {
        "pt": {"mAP50": m_pt.box.map50, "mAP50_95": m_pt.box.map, "P": m_pt.box.mp, "R": m_pt.box.mr},
        "onnx": {"mAP50": m_onnx.box.map50, "mAP50_95": m_onnx.box.map, "P": m_onnx.box.mp, "R": m_onnx.box.mr},
        "start_weights": str(w), "epochs": a.epochs,
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"ONNX: {onnx}  →  platecap/models/ 에 복사 후 --model 로 지정")


if __name__ == "__main__":
    main()
