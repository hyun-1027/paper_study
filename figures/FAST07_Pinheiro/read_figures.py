"""Pinheiro · Weber · Barroso (FAST 2007) 노트의 그림 읽기.

원문의 그림 2 ~ 14 는 PDF 안에 래스터 이미지(600 x 450, 생존 곡선은 2048 x 600)로 들어 있다.
이 스크립트는 USENIX 발표집 판 PDF 에서 그 이미지를 꺼내
- 막대 그림 여덟(그림 2 · 3 · 5 · 6 · 7 · 9 · 10 · 14)의 막대 높이,
- 생존 곡선 그림 넷(그림 8 · 11 · 12 · 13)의 왼쪽 판 실선과 오른쪽 판 대조군 곡선 값,
- 그림 4 의 온도별 AFR 점(오차 막대와 붙지 않은 점만)
을 픽셀로 읽어 figures_pinheiro.json 에 쓰고, 노트가 싣는 원문 그림 둘을 png 로 저장한다.

눈금은 축의 눈금 표시를 픽셀로 찾아 1 차 식으로 맞춘다. 막대는 테두리(회색 값 30 아래)를 찾아
아래에서 위로 올라가며 가로로 80% 넘게 검은 첫 줄을 윗변으로 본다. 곡선은 세로 한 줄의 검은 구간 가운데를 읽는다.

실행: python read_figures.py <원문 PDF 경로>
필요한 것: pymupdf, numpy, pillow, scipy
"""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent

# (쪽 번호, 쪽 안의 이미지 순서) -> 원문 그림 번호. 쪽 7 은 이미지가 그림 8, 6, 7 순으로 들어 있다.
WHERE = {
    "fig2": (4, 0), "fig3": (5, 0), "fig4": (6, 0), "fig5": (6, 1),
    "fig8": (7, 0), "fig6": (7, 1), "fig7": (7, 2),
    "fig9": (8, 0), "fig10": (8, 1), "fig11": (8, 2),
    "fig12": (9, 0), "fig13": (9, 1), "fig14": (11, 0),
}
# 막대 그림의 왼쪽 축 눈금 값(아래에서 위로)
BAR_TICKS = {
    "fig2": [0, 2, 4, 6, 8, 10], "fig3": [0, 2, 4, 6, 8, 10, 12], "fig5": [0, 5, 10, 15, 20],
    "fig6": [0, 10, 20, 30, 40], "fig7": [0, 5, 10, 15, 20, 25], "fig9": [0, 5, 10, 15, 20],
    "fig10": [0, 10, 20, 30, 40], "fig14": [0, 10, 20, 30, 40, 50, 60],
}
# 막대 이름(그림의 왼쪽에서 오른쪽 순서)
AGES7 = ["3-Month", "6-Month", "1 Year", "2 Year", "3 Year", "4 Year", "5 Year"]
BAR_NAMES = {
    "fig2": AGES7,
    "fig3": [f"{a} {g}" for a in AGES7 for g in ("Low", "Medium", "High")],
    "fig5": [f"{a} {t}" for a in AGES7[:6] for t in ("[15,30)", "[30,35)", "[35,40)", "[40,45)", ">=45")],
    "fig6": [f"{a} {e}" for a in AGES7[1:6] for e in ("No Error", "Error")],
    "fig7": [f"{a} {e}" for a in AGES7 for e in ("No Error", "Error")],
    "fig9": [f"{a} {e}" for a in AGES7[1:] for e in ("No Error", "Error")],
    "fig10": [f"{a} {e}" for a in AGES7[1:6] for e in ("No Error", "Error")],
    # Calibrations 막대(0.5% 아래)는 높이가 테두리 두께와 같아 이 방법으로 잡히지 않는다
    "fig14": ["Seek Errors", "Scan Errors", "Realloc Count", "Prob Count", "Off Realloc", "CRC Errors", "Any Error"],
}
DARK = 30   # 테두리 · 곡선으로 볼 회색 값의 위 끝. 막대 안 가장 진한 회색이 51 이다
CURVE_DARK = 60


def images(pdf):
    doc = pymupdf.open(pdf)
    out = {}
    for name, (page, k) in WHERE.items():
        p = doc[page - 1]
        xref = p.get_images(full=True)[k][0]
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n - pix.alpha > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        img = Image.frombytes("RGB" if pix.n >= 3 else "L", (pix.width, pix.height), pix.samples)
        out[name] = img
    return out


def runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def groups(v, gap=1):
    out = []
    for t in v:
        if out and t - out[-1][-1] <= gap:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def longest(col):
    return max([b - a + 1 for a, b in runs(col)] + [0])


def read_bars(a, tick_vals):
    blk = a < DARK
    h, w = a.shape
    xa = max(range(w // 4), key=lambda x: longest(blk[:, x]))
    ticks = sorted([float(np.mean(g)) for g in groups([y for y in range(h) if blk[y, xa - 6:xa - 1].all()])],
                   reverse=True)
    assert len(ticks) == len(tick_vals), (len(ticks), tick_vals)
    fit = np.polyfit(ticks, tick_vals, 1)
    resid = max(abs(np.polyval(fit, t) - v) for t, v in zip(ticks, tick_vals))
    yb = int(round(ticks[0])) - 3
    edges = [(g[0], g[-1]) for g in groups([x for x in range(xa + 3, w) if blk[yb, x] and blk[yb - 1, x]])]
    bars = []
    for (_, l1), (r0, _) in zip(edges, edges[1:]):
        if r0 - l1 - 1 < 8:
            continue
        top = next((y for y in range(yb, 0, -1) if blk[y, l1 + 1:r0].mean() >= 0.8), None)
        if top is None:
            continue
        bars.append(round(float(np.polyval(fit, top + 0.5)), 2))
    return dict(units_per_px=round(float(abs(fit[0])), 4), tick_fit_resid=round(float(resid), 3), values=bars)


def panels(a):
    blk = a < CURVE_DARK
    h, w = a.shape
    xs = [int(np.mean(g)) for g in groups([x for x in range(w) if longest(blk[:, x]) > 0.6 * h], gap=2)]
    return [(xs[i], xs[i + 1]) for i in range(0, len(xs) - 1, 2)]


def calib(a, xl, xr):
    blk = a < CURVE_DARK
    h, _ = a.shape
    rows = [y for y in range(h) if blk[y, xl + 5:xr - 5].mean() > 0.95]
    top, bot = rows[0], rows[-1]
    yt = [float(np.mean(g)) for g in groups([y for y in range(top, bot) if blk[y, xl - 7:xl - 2].all()])]
    xt = [float(np.mean(g)) for g in groups([x for x in range(xl, xr) if blk[bot + 2:bot + 7, x].all()])]
    fy = np.polyfit(yt, [1.0, 0.9, 0.8, 0.7, 0.6][:len(yt)], 1)
    gx = np.polyfit([0, 2, 4, 6, 8][:len(xt)], xt, 1)
    return top, bot, yt, fy, gx


def read_curves(a):
    """왼쪽 판: 세 선(실선과 95% 신뢰 구간 점선 둘) 가운데 실선. 오른쪽 판: 맨 위의 대조군(모든 디스크) 실선."""
    blk = a < CURVE_DARK
    out = {}
    for pi, (xl, xr) in enumerate(panels(a)):
        top, bot, yt, fy, gx = calib(a, xl, xr)
        if pi == 0:
            vals = {}
            for t in (0.0, 2.0, 7.9):
                x = int(round(np.polyval(gx, t))) + (3 if t == 0 else 0)  # t = 0 은 축 선을 피해 3 픽셀 안
                rr = runs(blk[top + 3:bot - 3, x])
                r = rr[len(rr) // 2]
                vals[str(t)] = round(float(np.polyval(fy, top + 3 + (r[0] + r[1]) / 2)), 4)
            out["left_solid"] = vals
            out["px_per_month"] = round(float(gx[0]), 2)
        if pi == 2:
            y_lim = int(np.polyval(np.polyfit([1.0, 0.9, 0.8, 0.7, 0.6][:len(yt)], yt, 1), 0.955))
            vals = {}
            for t in (2.0, 4.0, 6.0, 7.9):
                x = int(round(np.polyval(gx, t)))
                col = 255 - a[top + 3:y_lim, x].astype(float)
                if col.sum() == 0:
                    vals[str(t)] = None
                    continue
                c = top + 3 + (col * np.arange(len(col))).sum() / col.sum()
                vals[str(t)] = round(float(np.polyval(fy, c)), 4)
            out["control"] = vals
            out["units_per_px"] = round(float(abs(fy[0])), 5)
    return out


def read_fig4(a):
    blk = a < CURVE_DARK
    h, w = a.shape
    xr = max(range(3 * w // 4, w), key=lambda x: longest(blk[:, x]))
    xl = max(range(w // 4), key=lambda x: longest(blk[:, x]))
    rt = sorted([float(np.mean(g)) for g in groups([y for y in range(h) if blk[y, xr + 2:xr + 7].all()])], reverse=True)
    rows = [y for y in range(h) if blk[y, xl + 5:xr - 5].mean() > 0.95]
    bt = [float(np.mean(g)) for g in groups([x for x in range(xl, xr) if blk[rows[-1] + 2:rows[-1] + 7, x].all()])]
    fr = np.polyfit(rt, list(range(len(rt))), 1)          # 오른쪽 축: 눈금 하나가 1%
    fx = np.polyfit(bt, [20, 25, 30, 35, 40, 45, 50][:len(bt)], 1)
    lab, _ = ndimage.label(blk)
    pts = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 6 <= hh <= 11 and 6 <= ww <= 11 and (lab[sl] == i).sum() >= 0.6 * hh * ww:
            cx = (sl[1].start + sl[1].stop - 1) / 2
            cy = (sl[0].start + sl[0].stop - 1) / 2
            t = float(np.polyval(fx, cx))
            if 20 <= t <= 45 and abs(t % 1 - 0.5) < 0.05:     # 범례 점(41.4)과 눈금 글자를 뺀다. 점은 1 도 칸의 가운데(.5)에 있다
                pts.append([round(t, 1), round(float(np.polyval(fr, cy)), 2)])
    return dict(units_per_px=round(float(abs(fr[0])), 4), points=sorted(pts))


def main(pdf):
    imgs = images(pdf)
    res = {"source": Path(pdf).name, "bars": {}, "curves": {}}
    for k, ticks in BAR_TICKS.items():
        r = read_bars(np.asarray(imgs[k].convert("L")).astype(int), ticks)
        assert len(r["values"]) == len(BAR_NAMES[k]), (k, len(r["values"]))
        r["values"] = dict(zip(BAR_NAMES[k], r["values"]))
        res["bars"][k] = r
    for k in ("fig8", "fig11", "fig12", "fig13"):
        res["curves"][k] = read_curves(np.asarray(imgs[k].convert("L")).astype(int))
    res["fig4"] = read_fig4(np.asarray(imgs["fig4"].convert("L")).astype(int))
    (HERE / "figures_pinheiro.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    imgs["fig2"].save(HERE / "paper_fig2_afr_by_age.png")
    imgs["fig14"].save(HERE / "paper_fig14_failed_drives_with_signal.png")
    print("wrote figures_pinheiro.json and two paper figures")


if __name__ == "__main__":
    main(sys.argv[1])
