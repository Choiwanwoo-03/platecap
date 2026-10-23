"""SD카드(이동식 드라이브) 삽입 감지 (설계서 8 '대기 → 카드 인식').

Windows API로 이동식 드라이브 목록을 주기적으로 비교한다. 카드에는 아무것도 쓰지 않는다.
"""
from __future__ import annotations

import ctypes
import string
import sys
from pathlib import Path

DRIVE_REMOVABLE = 2
SEM_FAILCRITICALERRORS = 0x0001


def _kernel32():
    k = ctypes.windll.kernel32
    # 빈 카드리더 슬롯을 조회할 때 "디스크를 넣으세요" 창이 뜨지 않게 한다.
    k.SetErrorMode(SEM_FAILCRITICALERRORS)
    return k


def removable_drives() -> list[Path]:
    """미디어가 들어 있는 이동식 드라이브 루트 목록. Windows 외에서는 빈 목록."""
    if sys.platform != "win32":
        return []
    k = _kernel32()
    mask = k.GetLogicalDrives()
    out = []
    for i, letter in enumerate(string.ascii_uppercase):
        if not mask & (1 << i):
            continue
        root = f"{letter}:\\"
        if k.GetDriveTypeW(ctypes.c_wchar_p(root)) != DRIVE_REMOVABLE:
            continue
        label = ctypes.create_unicode_buffer(261)
        # 볼륨 정보를 읽을 수 있어야 미디어가 꽂힌 것으로 본다.
        if k.GetVolumeInformationW(ctypes.c_wchar_p(root), label, 261, None, None, None, None, 0):
            out.append(Path(root))
    return out


class CardWatcher:
    """poll()을 주기적으로 부르면 새로 꽂힌 드라이브와 빠진 드라이브를 돌려준다."""

    def __init__(self, lister=removable_drives):
        self.lister = lister
        self.known = set(lister())  # 프로그램 시작 시 이미 꽂혀 있던 카드도 알린다
        self._initial = set(self.known)

    def initial(self) -> list[Path]:
        drives, self._initial = sorted(self._initial), set()
        return drives

    def poll(self) -> tuple[list[Path], list[Path]]:
        now = set(self.lister())
        added, removed = sorted(now - self.known), sorted(self.known - now)
        self.known = now
        return added, removed
