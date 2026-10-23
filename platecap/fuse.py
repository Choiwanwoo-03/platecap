"""비생성형 다중 프레임 융합 (설계서 7.5). 고전적 영상 처리이며 AI가 아니다.

번호판 영역을 기준 프레임에 ECC 호모그래피로 정렬하고 픽셀별 중앙값을 취한다.
해상도를 늘리거나 글자를 보완하지 않는다.
"""
from __future__ import annotations

import cv2
import numpy as np

from .score import crop


def fuse(ref_frame, ref_box, others, min_cc: float = 0.8):
    """others: [(frame, box), ...]. 반환: (융합 이미지 또는 None, 사용된 others 인덱스)."""
    ref = crop(ref_frame, ref_box, pad=0.15)
    if ref.size == 0:
        return None, []
    h, w = ref.shape[:2]
    ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    aligned, used = [ref.astype(np.float32)], []
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    for i, (frame, box) in enumerate(others):
        roi = crop(frame, box, pad=0.15)
        if roi.size == 0:
            continue
        roi = cv2.resize(roi, (w, h), interpolation=cv2.INTER_LINEAR)
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        warp = np.eye(3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(ref_g, g, warp, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
        except cv2.error:
            continue
        if cc < min_cc:
            continue
        out = cv2.warpPerspective(roi, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        aligned.append(out.astype(np.float32))
        used.append(i)
    if len(aligned) < 3:  # 기준 + 정렬 성공 2장 미만이면 생략
        return None, used
    return np.median(np.stack(aligned), axis=0).astype(np.uint8), used
