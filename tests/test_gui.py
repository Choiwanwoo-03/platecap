import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from platecap.carddetect import CardWatcher, removable_drives  # noqa: E402


def test_card_watcher_diff():
    seq = iter([[Path("E:/")], [Path("E:/"), Path("F:/")], [Path("F:/")]])
    w = CardWatcher(lambda: next(seq))
    assert w.initial() == [Path("E:/")] and w.initial() == []
    assert w.poll() == ([Path("F:/")], [])
    assert w.poll() == ([], [Path("E:/")])


def test_removable_drives_runs():
    assert isinstance(removable_drives(), list)


@pytest.fixture
def tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("화면 없음")
    yield root
    try:
        root.destroy()
    except Exception:
        pass


def test_gui_processes_card(tk_root, tmp_path, monkeypatch):
    from platecap import gui, runner

    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(gui, "CardWatcher", lambda: CardWatcher(lambda: []))
    # 그린 번호판은 실제 모델이 잡지 못하므로 정답 탐지기로 GUI 흐름만 확인한다
    orig = runner.Options
    monkeypatch.setattr(gui, "Options", lambda out: orig(out=out, use_gt=True))

    card = tmp_path / "card"
    subprocess.run([sys.executable, str(ROOT / "tools/make_synthetic.py"), str(card), "--width", "640"], check=True)
    app = gui.App(tk_root, tmp_path / "out")
    app.load_source(card)
    assert "이벤트 2건" in app.source.get()
    app.start()
    t0 = time.time()
    while (app.busy or app.report is None) and time.time() - t0 < 120:
        tk_root.update()
        time.sleep(0.05)
    for _ in range(5):
        tk_root.update()
    assert "정지영상" in app.state.get(), app.state.get()
    assert app.report and app.report.exists()
    assert str(app.btn_report["state"]) == "normal"
