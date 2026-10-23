"""블랙박스 모델 프로필.

모델마다 다른 폴더 구조, 파일명 규칙, 이벤트 클립 내 충격 위치를 정의한다.
Z9900 값은 공식 매뉴얼 기준이며, 실물 카드 측정(설계서 18.5) 후 갱신한다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    name: str
    # 처리 대상 폴더와, 해당 폴더 클립에서 충격 시점의 사전 위치(초). None이면 사전 정보 없음.
    event_folders: dict[str, float | None]
    normal_folders: tuple[str, ...]
    filename_re: re.Pattern
    front_suffix: str = "F"
    rear_suffix: str = "R"
    plate_ref_px: int = 130  # 크기 점수 기준 번호판 가로 픽셀 (판독 실험으로 조정)
    extra: dict = field(default_factory=dict)

    def parse_name(self, path: Path) -> tuple[datetime, str] | None:
        m = self.filename_re.fullmatch(path.name)
        if not m:
            return None
        ts = datetime.strptime(m.group("date") + m.group("time"), "%Y%m%d%H%M%S")
        return ts, m.group("ch").upper()

    def matches(self, root: Path) -> bool:
        return any((root / f).is_dir() for f in self.event_folders)


INAVI_Z9900 = Profile(
    name="inavi_z9900",
    event_folders={
        "Driving_Shock": 10.0,  # 매뉴얼: 충격 전 10초 + 후 10초
        "Manual": None,         # 수동녹화 60초, 사전 정보 없음
    },
    normal_folders=("Driving",),
    filename_re=re.compile(
        r"REC_(?P<date>\d{8})_(?P<time>\d{6})_(?P<ch>[FR])\.MP4", re.IGNORECASE
    ),
)

PROFILES = [INAVI_Z9900]


def detect_profile(root: Path) -> Profile | None:
    for p in PROFILES:
        if p.matches(root):
            return p
    return None
