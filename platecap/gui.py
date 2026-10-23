"""최소 GUI: 폴더 지정 · 카드 감지 · 진행률 · 리포트 열기 (설계서 8).

처리 로직은 runner.run 을 그대로 쓰고, 작업 스레드의 진행 상황을 큐로 받아 화면을 갱신한다.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .carddetect import CardWatcher
from .profiles import detect_profile
from .runner import DEFAULT_MODEL, Options, collect_jobs, pending_jobs, run

SETTINGS = Path(os.environ.get("APPDATA", Path.home())) / "platecap" / "settings.json"
POLL_MS = 2000
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}

STATES = {
    "idle": "대기 중 — SD카드를 꽂거나 폴더를 지정하세요",
    "card": "카드 인식",
    "busy": "처리 중",
    "done": "완료",
    "nofound": "완료 — 번호판을 찾지 못한 이벤트가 있습니다",
    "fail": "완료 — 일부 파일 처리 실패 (기록 참고)",
}


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(d: dict) -> None:
    try:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def short(p: Path, limit: int = 60) -> str:
    """긴 경로는 드라이브와 마지막 두 단계만 보인다."""
    s = str(p)
    if len(s) <= limit or len(p.parts) < 4:
        return s
    return f"{p.parts[0]}…\\{p.parts[-2]}\\{p.parts[-1]}"


def folder_jobs(folder: Path) -> list[tuple[Path, float | None]]:
    """모델 프로필이 맞지 않는 폴더: 사용자가 지정한 이벤트 폴더로 보고 후방(_R)을 뺀 영상 전부."""
    return [(f, None) for f in sorted(folder.iterdir())
            if f.suffix.lower() in VIDEO_EXT and not f.stem.upper().endswith("_R")]


class App:
    def __init__(self, root: tk.Tk, out: Path | None):
        self.root = root
        self.settings = load_settings()
        default_out = Path.home() / "Documents" / "platecap_결과"
        self.out = tk.StringVar(value=str(out or self.settings.get("out", default_out)))
        self.auto = tk.BooleanVar(value=self.settings.get("auto_detect", True))
        self.state = tk.StringVar()
        self.source = tk.StringVar(value="선택된 입력 없음")
        self.event_label = tk.StringVar(value="")
        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.cancel = threading.Event()
        self.jobs: list = []
        self.prof = None
        self.src_root: Path | None = None
        self.report: Path | None = None
        self.from_card = False
        self.watcher = CardWatcher()

        root.title(f"번호판 최적 프레임 추출 {__version__}")
        root.minsize(720, 520)
        self._build()
        self.set_state("idle")
        if not DEFAULT_MODEL.exists():
            self.log(f"경고: 탐지 모델이 없습니다 ({DEFAULT_MODEL}). README의 모델 받기 절차를 따르세요.")
        for d in self.watcher.initial():
            self.on_card(d)
        root.after(POLL_MS, self.poll_cards)
        root.after(100, self.drain)
        root.protocol("WM_DELETE_WINDOW", self.close)

    # ---------- 화면 ----------
    def _build(self):
        pad = {"padx": 10, "pady": 4}
        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)
        ttk.Label(top, textvariable=self.state, font=("Malgun Gothic", 13, "bold")).pack(anchor="w")

        f = ttk.LabelFrame(self.root, text="입력")
        f.pack(fill="x", **pad)
        ttk.Label(f, textvariable=self.source).pack(anchor="w", padx=6, pady=4)
        row = ttk.Frame(f)
        row.pack(fill="x", padx=2, pady=(0, 4))
        ttk.Button(row, text="카드/폴더 선택…", command=self.pick_folder).pack(side="left", padx=4)
        ttk.Button(row, text="수동 지정(파일+시각)…", command=self.pick_manual).pack(side="left", padx=4)
        ttk.Checkbutton(row, text="SD카드 자동 감지", variable=self.auto, command=self._save).pack(side="left", padx=12)

        g = ttk.LabelFrame(self.root, text="결과 폴더")
        g.pack(fill="x", **pad)
        ttk.Entry(g, textvariable=self.out).pack(side="left", fill="x", expand=True, padx=6, pady=4)
        ttk.Button(g, text="변경…", command=self.pick_out).pack(side="left", padx=6)

        h = ttk.Frame(self.root)
        h.pack(fill="x", **pad)
        self.btn_start = ttk.Button(h, text="처리 시작", command=self.start, state="disabled")
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(h, text="중단", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        self.btn_report = ttk.Button(h, text="리포트 열기", command=self.open_report, state="disabled")
        self.btn_report.pack(side="right")
        ttk.Button(h, text="결과 폴더 열기", command=self.open_out).pack(side="right", padx=6)

        p = ttk.Frame(self.root)
        p.pack(fill="x", **pad)
        ttk.Label(p, textvariable=self.event_label).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(p, text="전체").grid(row=1, column=0, sticky="w", padx=(0, 8))
        self.pb_all = ttk.Progressbar(p, maximum=1.0)
        self.pb_all.grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Label(p, text="현재 이벤트").grid(row=2, column=0, sticky="w", padx=(0, 8))
        self.pb_one = ttk.Progressbar(p, maximum=1.0)
        self.pb_one.grid(row=2, column=1, sticky="ew", pady=2)
        p.columnconfigure(1, weight=1)

        lf = ttk.LabelFrame(self.root, text="기록")
        lf.pack(fill="both", expand=True, **pad)
        self.text = tk.Text(lf, height=10, wrap="word", state="disabled", font=("Malgun Gothic", 9))
        sb = ttk.Scrollbar(lf, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        ttk.Label(self.root, foreground="#666",
                  text="원본 카드에는 아무것도 쓰지 않습니다. 카드를 블랙박스에 다시 넣기 전 Windows '하드웨어 안전 제거'를 하세요.",
                  ).pack(fill="x", padx=10, pady=(0, 8))

    def set_state(self, key: str, extra: str = ""):
        self.state.set(STATES[key] + (f" — {extra}" if extra else ""))

    def log(self, msg: str):
        self.text.configure(state="normal")
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.text.configure(state="disabled")

    def _save(self):
        self.settings.update(out=self.out.get(), auto_detect=self.auto.get())
        save_settings(self.settings)

    # ---------- 입력 ----------
    def poll_cards(self):
        try:
            added, removed = self.watcher.poll()
            if self.auto.get() and not self.busy:
                for d in added:
                    self.on_card(d)
            for d in removed:
                if self.src_root and str(self.src_root).upper().startswith(str(d).upper()):
                    if self.busy:
                        self.log(f"카드가 빠졌습니다: {d}. 처리를 중단합니다.")
                        self.stop()
                    else:
                        self.log(f"카드 제거됨: {d}")
                        self.clear_source()
        finally:
            self.root.after(POLL_MS, self.poll_cards)

    def on_card(self, drive: Path):
        self.log(f"이동식 드라이브 감지: {drive}")
        self.load_source(drive, from_card=True)

    def pick_folder(self):
        d = filedialog.askdirectory(title="블랙박스 SD카드 루트 또는 이벤트 폴더 선택")
        if d:
            self.load_source(Path(d))

    def load_source(self, root: Path, from_card: bool = False):
        prof = detect_profile(root)
        if prof:
            jobs = collect_jobs(root, prof)
            desc = f"{short(root)} · 모델 프로필 {prof.name}"
        else:
            if from_card:
                self.log(f"{root}: 알려진 블랙박스 폴더 구조가 아닙니다. '카드/폴더 선택'으로 이벤트 폴더를 지정하세요.")
                return
            jobs = folder_jobs(root)
            desc = f"{short(root)} · 사용자 지정 이벤트 폴더"
        self.prof, self.src_root, self.jobs = prof, root if prof else None, jobs
        self.from_card = from_card
        self._desc = desc
        todo = self.refresh_source()
        self.set_state("card", f"이벤트 {len(jobs)}건, 미처리 {len(todo)}건")
        self.btn_start.configure(state="normal" if jobs else "disabled")
        if not jobs:
            self.log("처리할 이벤트 파일이 없습니다.")

    def refresh_source(self) -> list:
        todo = pending_jobs(self.jobs, Path(self.out.get())) if self.jobs else []
        self.source.set(f"{self._desc} · 이벤트 {len(self.jobs)}건 (미처리 {len(todo)}건)")
        return todo

    def pick_manual(self):
        f = filedialog.askopenfilename(title="영상 파일 선택", filetypes=[("영상", "*.mp4 *.MP4 *.avi *.AVI *.mov"), ("모두", "*.*")])
        if not f:
            return
        win = tk.Toplevel(self.root)
        win.title("수동 지정")
        win.transient(self.root)
        ttk.Label(win, text=f"{Path(f).name}\n\n사고·아차 상황이 있었던 시각(영상 시작 기준 초).\n비워 두면 영상에서 흔들림을 찾습니다.").pack(padx=12, pady=8)
        v = tk.StringVar()
        e = ttk.Entry(win, textvariable=v, width=12)
        e.pack(padx=12)
        e.focus_set()

        def ok():
            txt = v.get().strip()
            try:
                prior = float(txt) if txt else None
            except ValueError:
                messagebox.showerror("입력 오류", "초 단위 숫자를 입력하세요.", parent=win)
                return
            win.destroy()
            self.prof, self.src_root, self.jobs = None, None, [(Path(f), prior)]
            self.from_card = False
            self.source.set(f"수동 지정: {Path(f).name}" + (f" · {prior:.1f}초" if prior is not None else ""))
            self.set_state("card", "수동 지정 1건")
            self.btn_start.configure(state="normal")

        ttk.Button(win, text="확인", command=ok).pack(pady=8)
        win.bind("<Return>", lambda _e: ok())

    def pick_out(self):
        d = filedialog.askdirectory(title="결과 폴더 선택", initialdir=self.out.get())
        if d:
            self.out.set(d)
            self._save()

    def clear_source(self):
        self.jobs, self.prof, self.src_root = [], None, None
        self.source.set("선택된 입력 없음")
        self.btn_start.configure(state="disabled")
        self.set_state("idle")

    # ---------- 처리 ----------
    @property
    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def start(self):
        if self.busy or not self.jobs:
            return
        out = Path(self.out.get())
        if self.src_root and out.resolve().is_relative_to(self.src_root.resolve()):
            messagebox.showerror("결과 폴더", "결과 폴더를 입력(SD카드) 안에 둘 수 없습니다. PC의 다른 폴더를 지정하세요.")
            return
        self._save()
        self.cancel.clear()
        self.report = None
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_report.configure(state="disabled")
        self.pb_all["value"] = self.pb_one["value"] = 0
        self.set_state("busy")
        opts = Options(out=out)
        jobs, prof, root = list(self.jobs), self.prof, self.src_root
        n = len(jobs)

        def work():
            try:
                s = run(
                    jobs, opts, prof, root,
                    log=lambda m: self.q.put(("log", m)),
                    on_event=lambda i, total, name: self.q.put(("event", i, total, name)),
                    on_progress=lambda f: self.q.put(("progress", f)),
                    cancelled=self.cancel.is_set,
                )
                self.q.put(("done", s, n))
            except Exception as ex:  # 예기치 못한 오류도 화면에 남긴다
                self.q.put(("error", ex))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def stop(self):
        if self.busy:
            self.cancel.set()
            self.log("중단 요청… 현재 이벤트를 정리하는 중입니다.")

    def drain(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self.log(msg[1])
                elif kind == "event":
                    _, i, total, name = msg
                    self._cur = (i, total)
                    self.event_label.set(f"이벤트 {i}/{total}: {name}")
                    self.pb_all["value"] = (i - 1) / total
                    self.pb_one["value"] = 0
                elif kind == "progress":
                    self.pb_one["value"] = msg[1]
                    i, total = getattr(self, "_cur", (1, 1))
                    self.pb_all["value"] = (i - 1 + msg[1]) / total
                elif kind == "done":
                    self.finish(msg[1])
                elif kind == "error":
                    self.log(f"오류: {msg[1]}")
                    self.finish(None)
        except queue.Empty:
            pass
        self.root.after(100, self.drain)

    def finish(self, s):
        self.btn_stop.configure(state="disabled")
        self.btn_start.configure(state="normal" if self.jobs else "disabled")
        self.pb_all["value"] = 1.0 if s and not self.cancel.is_set() else self.pb_all["value"]
        if s is None:
            self.set_state("fail")
            return
        nofound = sum(1 for r in s.results if not r.outputs)
        summary = f"이벤트 {len(s.results)}건, 정지영상 {s.n_images}장 저장"
        if s.skipped:
            summary += f", 기존 처리 {len(s.skipped)}건 건너뜀"
        key = "fail" if s.failed else "nofound" if nofound else "done"
        self.set_state(key, summary)
        self.event_label.set(summary)
        self.report = s.report
        if self.src_root:
            self.refresh_source()
        if self.report:
            self.btn_report.configure(state="normal")
        if self.from_card:
            self.log("카드를 블랙박스에 다시 넣기 전 Windows '하드웨어 안전 제거'를 하세요.")

    # ---------- 열기 ----------
    def open_report(self):
        if self.report and self.report.exists():
            os.startfile(self.report)

    def open_out(self):
        out = Path(self.out.get())
        out.mkdir(parents=True, exist_ok=True)
        os.startfile(out)

    def close(self):
        if self.busy and not messagebox.askyesno("종료", "처리 중입니다. 중단하고 종료할까요?"):
            return
        self.cancel.set()
        self._save()
        self.root.destroy()


def main(out: Path | None = None):
    try:
        ctypes_dpi()
    except Exception:
        pass
    root = tk.Tk()
    ttk.Style().theme_use("vista" if "vista" in ttk.Style().theme_names() else "clam")
    root.option_add("*Font", ("Malgun Gothic", 10))
    App(root, out)
    root.mainloop()


def ctypes_dpi():
    # 고해상도 노트북 화면에서 글자가 흐리게 보이지 않게 한다.
    import ctypes

    ctypes.windll.shcore.SetProcessDpiAwareness(1)
