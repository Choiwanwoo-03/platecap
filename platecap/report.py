"""로컬 HTML 리포트 (설계서 7.6). 외부 리소스 없이 파일로 열린다."""
from __future__ import annotations

import html
from pathlib import Path

from .pipeline import EventResult

CSS = """
:root{--bg:#fafafa;--fg:#1d1d1f;--muted:#666;--card:#fff;--line:#ddd;--accent:#c0392b}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--muted:#999;--card:#222;--line:#333;--accent:#ff6b5b}}
body{margin:0;padding:24px 16px;background:var(--bg);color:var(--fg);font-family:'Malgun Gothic',sans-serif}
main{max-width:1100px;margin:0 auto}h1{font-size:22px}h2{font-size:17px;margin:0 0 6px}
.ev{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px;margin:16px 0}
.meta{color:var(--muted);font-size:13px}.note{color:var(--accent);font-size:13px;margin-top:4px}
.grid{display:flex;flex-wrap:wrap;gap:12px;margin-top:12px}
.item{border:1px solid var(--line);border-radius:6px;padding:8px;width:340px;max-width:100%}
.item img{width:100%;display:block;border-radius:4px;margin-bottom:6px;background:#000}
.plates{display:flex;gap:6px}.plates figure{margin:0;flex:1}.plates figcaption{font-size:11px;color:var(--muted)}
table{border-collapse:collapse;font-size:12px;width:100%}td{padding:1px 4px;border-bottom:1px solid var(--line)}
svg{width:100%;height:60px;margin-top:8px}
"""


def _sparkline(ts, ys, mark, win) -> str:
    if not ys:
        return ""
    w, h = 1000, 60
    t0, t1 = ts[0], ts[-1] or 1
    ymax = max(ys) or 1
    sx = lambda t: (t - t0) / max(t1 - t0, 1e-6) * w
    pts = " ".join(f"{sx(t):.1f},{h - y / ymax * (h - 4):.1f}" for t, y in zip(ts, ys))
    band = f'<rect x="{sx(win[0]):.1f}" y="0" width="{sx(win[1]) - sx(win[0]):.1f}" height="{h}" fill="currentColor" opacity=".08"/>'
    line = f'<line x1="{sx(mark):.1f}" x2="{sx(mark):.1f}" y1="0" y2="{h}" stroke="var(--accent)" stroke-width="2"/>' if mark is not None else ""
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{band}<polyline points="{pts}" fill="none" stroke="currentColor" stroke-width="1.5"/>{line}</svg>'


def write_report(results: list[EventResult], out_dir: Path) -> Path:
    e = html.escape
    n_img = sum(len(r.outputs) for r in results)
    parts = [f"<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>번호판 최적 프레임 리포트</title><style>{CSS}</style></head><body><main>"
             f"<h1>번호판 최적 프레임 리포트</h1>"
             f"<p class='meta'>이벤트 {len(results)}건, 정지영상 {n_img}장. 융합 이미지는 여러 프레임의 중앙값이며 글자를 생성하지 않습니다.</p>"]
    for r in results:
        imp = r.impact
        it = f"{imp['time']:.1f}초 ({imp['method']})" if imp["time"] is not None else "미추정"
        parts.append(f"<section class='ev'><h2>{e(r.event_id)}</h2>"
                     f"<div class='meta'>원본 {e(r.source)} · 충격 시점 {it} · 탐색 구간 {r.window[0]:.1f}–{r.window[1]:.1f}초</div>")
        if r.note:
            parts.append(f"<div class='note'>{e(r.note)}</div>")
        parts.append(_sparkline(r.shake_t, r.shake, imp["time"], r.window))
        parts.append("<div class='grid'>")
        for o in sorted(r.outputs, key=lambda o: -o["scores"]["total"]):
            rows = "".join(f"<tr><td>{e(k)}</td><td>{v:.3f}</td></tr>" for k, v in o["scores"].items())
            fused = (f"<figure><img src='{e(o['fused'])}'><figcaption>융합 {len(o['fused_from_t'])}장</figcaption></figure>"
                     if "fused" in o else "")
            parts.append(f"<div class='item'><a href='{e(o['file'])}'><img src='{e(o['file'])}'></a>"
                         f"<div class='plates'><figure><img src='{e(o['plate'])}'><figcaption>단일 프레임 {o['t']:.1f}초</figcaption></figure>{fused}</div>"
                         f"<div class='meta'>차량 {o['track']} · {o['rank']}순위</div><table>{rows}</table></div>")
        parts.append("</div></section>")
    parts.append("</main></body></html>")
    path = out_dir / "report.html"
    path.write_text("".join(parts), encoding="utf-8")
    return path
