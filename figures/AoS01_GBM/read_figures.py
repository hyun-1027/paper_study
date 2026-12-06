"""Friedman (2001) 원문 PDF 의 래스터 그림을 픽셀로 읽는다.

사용: python read_figures.py <원문 PDF 경로>
결과: 같은 폴더의 figures_gbm.json, 원문 자른 그림 paper_fig*.png

그림은 모두 1 비트 PNG(가로 2,500 ~ 2,989 px)다. 벡터 좌표가 없어서
  - 그림 1: 틀 바깥의 짧은 눈금으로 축을 맞추고, 열마다 검은 화소 덩어리의 가운데를 곡선 값으로 읽는다.
  - 그림 2 ~ 6: 같은 눈금 맞추기 뒤, 상자 가운데 40% 폭에서 행마다 검은 몫을 세어
    두꺼운 덩어리(상자), 그 안의 밝은 띠(가운데 값), 상자 밖의 얇은 줄(수염 끝 · 이상치)을 가른다.
  - 그림 7 · 10 · 12: 바닥 선에서 위로 막대가 끝나는 행을 찾고, 가장 긴 막대를 100 으로 둔다
    (원문이 가장 큰 변수를 100 으로 맞춘다고 적는다).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from scipy.ndimage import uniform_filter

HERE = Path(__file__).resolve().parent


# ---------- 공용 ----------
def runs(v, minlen):
    out, s = [], None
    for i, x in enumerate(list(v) + [False]):
        if x and s is None:
            s = i
        if not x and s is not None:
            if i - s >= minlen:
                out.append((s, i))
            s = None
    return out


def group(idx, gap=3):
    g = []
    for r in idx:
        if g and r - g[-1][-1] <= gap:
            g[-1].append(r)
        else:
            g.append([r])
    return g


def calib(rows, values):
    A = np.vstack([rows, np.ones(len(rows))]).T
    k, b = np.linalg.lstsq(A, np.array(values, float), rcond=None)[0]
    resid = np.array(values) - (k * np.array(rows) + b)
    return (lambda r: float(k * r + b)), float(k), float(np.abs(resid).max())


def frame_left(a, c, y0, y1):
    colsum = a[y0 + 20:y1 - 20, c - 8:c + 8].sum(0)
    return c - 8 + int(np.argmax(colsum > 0.5 * (y1 - y0 - 40)))


def yticks(a, col, y0, y1, w=14, minrun=5):
    rows = [r for r in range(y0, y1)
            if a[r, col - w:col].sum() >= minrun and a[r, col - w - 14:col - w].sum() <= 2]
    return [float(np.mean(g)) for g in group(rows)]


def yticks_long(a, col, y0, y1, side=60, minrun=12):
    """눈금이 긴 그림(그림 4 · 5): 틀 왼쪽 6 px 앞에서 끝나는 검은 줄을 찾는다."""
    rows = []
    for r in range(y0, y1):
        for cut in (6, 10):
            seg = a[r, max(0, col - side):col - cut]
            n = 0
            for v in seg[::-1]:
                if v:
                    n += 1
                else:
                    break
            if n >= minrun:
                rows.append(r)
                break
    return [float(np.mean(g)) for g in group(rows)]


def xticks(a, row, x0, x1, h=14):
    cols = [c for c in range(x0, min(x1, a.shape[1] - 1)) if a[row + 2:row + 2 + h, c].sum() >= 5]
    return [float(np.mean(g)) for g in group(cols)]


def frame_bottom(a, r, x0, x1):
    rs = a[r - 10:r + 10, x0 + 50:x1 - 50].sum(1)
    return r - 10 + int(np.where(rs > 0.5 * (x1 - x0 - 100))[0].max())


# ---------- 그림 1: 곡선 ----------
def read_fig1(a):
    panels = {
        "LS_abs_error": dict(x0=182, top=155, bot=1207, yv=[1.0, 0.8, 0.6, 0.4, 0.2, 0.0]),
        "LAD_abs_error": dict(x0=1659, top=155, bot=1207, yv=[1.0, 0.8, 0.6, 0.4, 0.2, 0.0]),
        "L2_deviance": dict(x0=173, top=1771, bot=2821, yv=[1.4, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0]),
        "L2_error_rate": dict(x0=1648, top=1771, bot=2821, yv=[0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.0]),
    }
    out = {}
    for name, p in panels.items():
        left = frame_left(a, p["x0"], p["top"], p["bot"])
        yt = yticks(a, left, p["top"] - 10, p["bot"] + 10)
        assert len(yt) == len(p["yv"]), (name, yt)
        fy, ky, ry = calib(yt, p["yv"])
        b = frame_bottom(a, p["bot"], p["x0"], p["x0"] + 1230)
        xt = xticks(a, b, p["x0"] - 60, p["x0"] + 1250)
        assert len(xt) == 6, (name, xt)
        fx, kx, rx = calib(xt, [0, 200, 400, 600, 800, 1000])
        col_of = lambda M: int(round(xt[0] + M * (xt[-1] - xt[0]) / 1000))
        # 틀 안쪽: 위 · 아래 틀과 오른쪽 틀을 피한다
        ytop, ybot = p["top"] + 15, b - 12

        def centers(c):
            col = a[ytop:ybot, c]
            return [round(fy(ytop + (s + e) / 2), 4) for s, e in runs(col, 3)]

        at = {M: centers(col_of(M)) for M in [10, 15, 20, 30, 50, 77, 100, 150, 200, 300, 500, 800, 990]}
        # 아래 껍질: 열마다 가장 낮은 곡선(가장 아래 덩어리)의 가운데
        env = []
        for c in range(col_of(3), col_of(995)):
            cs = centers(c)
            if cs:
                env.append((round(fx(c), 1), min(cs)))
        # 먼지 한 점이 껍질을 끌어내리지 않게, 이웃 9 열의 가운데 값으로 껍질을 고른다
        ev = np.array([v for _, v in env])
        sm = np.array([np.median(ev[max(0, i - 4):i + 5]) for i in range(len(ev))])
        j = int(np.argmin(sm))
        Mmin, vmin = env[j][0], round(float(sm[j]), 4)
        out[name] = dict(
            y_unit_per_px=round(abs(ky), 6), y_tick_fit_max_resid=round(ry, 5),
            x_iter_per_px=round(abs(kx), 4), values_at_M=at,
            lower_envelope_min=dict(M=Mmin, value=vmin),
            lower_envelope=[(env[i][0], round(float(sm[i]), 4)) for i in range(0, len(env), 2)],
        )
    return out


# ---------- 그림 2 ~ 6: 상자 그림 ----------
def box_columns(a, x0, x1, y0, y1, minw=40):
    sub = a[y0:y1, x0:x1].astype(float)
    bl = uniform_filter(sub, size=9) > 0.6
    colrun = np.array([max([e - s for s, e in runs(bl[:, c], 1)] or [0]) for c in range(bl.shape[1])])
    return [(x0 + s, x0 + e) for s, e in runs(colrun >= 10, minw)]


def read_box(a, s, e, y0, y1, f):
    w = e - s
    c0, c1 = s + int(w * 0.3), e - int(w * 0.3)
    frac = a[y0:y1, c0:c1].mean(1)
    segs = [(y0 + p, y0 + q) for p, q in runs(frac > 0.5, 2)]
    thick = [(p, q) for p, q in segs if q - p >= 16]
    thin = [(p, q) for p, q in segs if q - p < 16]
    if not thick:  # 상자가 납작해 두꺼운 덩어리가 없으면 가장 긴 덩어리를 상자로 둔다
        big = max(segs, key=lambda t: t[1] - t[0])
        thick = [big]
        thin = [t for t in segs if t != big]
    # 상자 = 가장 긴 덩어리와, 45 px 아래의 밝은 틈(가운데 값 띠)으로만 떨어진 이웃 덩어리.
    # 이상치 줄이 촘촘히 모인 곳(그림 3 오른쪽 위 LS)은 상자와 떨어져 있어 줄로 남는다.
    big = max(thick, key=lambda t: t[1] - t[0])
    i = thick.index(big)
    lo, hi = i, i
    while lo > 0 and thick[lo][0] - thick[lo - 1][1] <= 45:
        lo -= 1
    while hi < len(thick) - 1 and thick[hi + 1][0] - thick[hi][1] <= 45:
        hi += 1
    btop, bbot = thick[lo][0], thick[hi][1]
    thin = thin + [t for j, t in enumerate(thick) if j < lo or j > hi]
    inner = frac[btop - y0:bbot - y0]
    light = [(btop + p, btop + q) for p, q in runs(inner < 0.35, 3)]
    med = None
    if light:
        p, q = max(light, key=lambda t: t[1] - t[0])
        med = round(f((p + q) / 2), 4)
    lines = sorted(round(f((p + q) / 2), 4) for p, q in thin if q <= btop or p >= bbot)
    return dict(q3=round(f(btop), 4), q1=round(f(bbot), 4), median=med, lines=lines)


BOXFIGS = {
    "fig2": dict(page=21, panels=[
        dict(name="normal_error", x0=186, x1=1415, top=126, bot=708, yv=[0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25], labels=["LS", "LAD", "M"]),
        dict(name="slash_error", x0=182, x1=1415, top=978, bot=1560, yv=[1.2, 1.0, 0.8, 0.6, 0.4, 0.2], labels=["LS", "LAD", "M"]),
        dict(name="normal_ratio", x0=1721, x1=2955, top=126, bot=708, yv=[1.14, 1.12, 1.10, 1.08, 1.06, 1.04, 1.02, 1.00], labels=["LS", "LAD", "M"]),
        dict(name="slash_log_ratio", x0=1716, x1=2955, top=978, bot=1560, yv=[2.0, 1.5, 1.0, 0.5, 0.0], labels=["LS", "LAD", "M"],
             cols=[(1921, 2057), (2278, 2414), (2628, 2756)]),  # LAD 상자가 0 에 붙어 비어 보여 위 칸(normal_ratio)의 열 위치를 쓴다
    ]),
    "fig3": dict(page=24, panels=[
        dict(name="abs_error", x0=176, x1=1372, top=170, bot=1230, yv=[0.6, 0.5, 0.4, 0.3], labels=["LS_TreeBoost", "MARS"]),
        dict(name="rms_error", x0=178, x1=1372, top=1705, bot=2762, yv=[0.7, 0.6, 0.5, 0.4, 0.3], labels=["LS_TreeBoost", "MARS"]),
        dict(name="abs_ratio", x0=1665, x1=2868, top=170, bot=1230, yv=[1.25, 1.20, 1.15, 1.10, 1.05, 1.00], labels=["LS_TreeBoost", "MARS"]),
        dict(name="rms_ratio", x0=1665, x1=2868, top=1705, bot=2762, yv=[1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0], labels=["LS_TreeBoost", "MARS"],
             cols=[(1926, 2119), (2425, 2613)]),  # LS 가 1.0 의 선 하나뿐이라 위 칸(abs_ratio)의 열 위치를 쓴다
    ]),
    "fig4": dict(page=25, panels=[
        dict(name="error_rate", x0=94, x1=1322, top=120, bot=1545, yv=[0.50, 0.45, 0.40, 0.35, 0.30, 0.25], labels=["LK_TreeBoost", "LogitBoost", "AdaBoost"]),
        dict(name="ratio", x0=1630, x1=2868, top=120, bot=1545, yv=[1.30, 1.25, 1.20, 1.15, 1.10, 1.05, 1.00], labels=["LK_TreeBoost", "LogitBoost", "AdaBoost"]),
    ]),
    "fig5": dict(page=26, panels=[
        dict(name="error_rate", x0=87, x1=1325, top=120, bot=1552, yv=[0.45, 0.40, 0.35, 0.30, 0.25], labels=["LK_TreeBoost", "LogitBoost(0.1)", "AdaBoost(0.1)"]),
        dict(name="ratio", x0=1634, x1=2876, top=120, bot=1552, yv=[1.14, 1.12, 1.10, 1.08, 1.06, 1.04, 1.02, 1.00], labels=["LK_TreeBoost", "LogitBoost(0.1)", "AdaBoost(0.1)"]),
    ]),
    "fig6": dict(page=28, panels=[
        dict(name="abs_error", x0=91, x1=1370, top=118, bot=1575, yv=[0.8, 0.7, 0.6, 0.5, 0.4, 0.3], labels=["J2", "J3", "J6", "J11", "J21"]),
        dict(name="ratio", x0=1687, x1=2970, top=118, bot=1575, yv=[1.6, 1.4, 1.2, 1.0], labels=["J2", "J3", "J6", "J11", "J21"]),
    ]),
}


def read_boxfig(a, spec):
    out = {}
    for p in spec["panels"]:
        left = frame_left(a, p["x0"], p["top"], p["bot"])
        yt = yticks(a, left, p["top"] - 12, p["bot"] + 12)
        if len(yt) != len(p["yv"]):  # 오른쪽 그림처럼 눈금이 길면 넓게 다시 찾는다
            yt = yticks_long(a, left + 4, p["top"] - 12, p["bot"] + 12)
        assert len(yt) == len(p["yv"]), (p["name"], yt)
        f, k, r = calib(yt, p["yv"])
        cols = p.get("cols") or box_columns(a, left + 15, p["x1"], p["top"] + 10, p["bot"] - 10)
        boxes = {}
        for lab, (s, e) in zip(p["labels"], cols):
            boxes[lab] = read_box(a, s, e, p["top"] + 10, p["bot"] - 10, f)
        assert len(cols) == len(p["labels"]), (p["name"], cols)
        out[p["name"]] = dict(unit_per_px=round(abs(k), 6), tick_fit_max_resid=round(r, 5), boxes=boxes)
    return out


# ---------- 그림 7 · 10 · 12: 막대 ----------
def read_bars(a, labels):
    H, W = a.shape
    rs = a.sum(1)
    base = int(np.argmax(rs[H // 2:])) + H // 2
    band = a[base - 60:base - 12].mean(0)
    groups = [(s, e) for s, e in runs(band > 0.35, 41)]
    tops = []
    for s, e in groups:
        frac = a[:base - 5, s + (e - s) // 4:e - (e - s) // 4].mean(1)
        r = base - 5
        while r > 0 and frac[r - 1] > 0.3:
            r -= 1
        while r > 3 and frac[r - 4:r].max() > 0.3:
            r -= 1
            while r > 0 and frac[r - 1] > 0.3:
                r -= 1
        tops.append(r)
    tmax = min(tops)
    assert len(tops) == len(labels), (len(tops), labels)
    vals = {lab: round(100 * (base - t) / (base - tmax), 2) for lab, t in zip(labels, tops)}
    return dict(baseline_row=base, px_per_100=base - tmax, values=vals)


def main(pdf):
    d = pymupdf.open(pdf)

    def page_img(pn, idx=0):
        p = d[pn - 1]
        x = p.get_images(full=True)[idx][0]
        b = d.extract_image(x)
        from io import BytesIO
        return Image.open(BytesIO(b["image"])).convert("L")

    res = {}
    im = page_img(17)
    im.save(HERE / "paper_fig1.png")
    res["fig1"] = read_fig1(np.array(im) < 128)
    for key, spec in BOXFIGS.items():
        res[key] = read_boxfig(np.array(page_img(spec["page"])) < 128, spec)
    bars = {
        "fig7": (34, 0, ["7", "2", "8", "9", "3", "5", "4", "1", "10", "6"]),
        "fig10": (38, 0, ["Ga", "Zr", "MnO", "Y", "Zn", "MgO", "CaO", "FeO", "Cr2O3", "Tec", "Sr"]),
        "fig12": (40, 0, ["occ", "hsld", "mar", "age", "edu", "hme", "eth", "lan", "dinc", "num", "sex", "<18", "yBA"]),
    }
    for key, (pn, idx, labels) in bars.items():
        im = page_img(pn, idx)
        if key == "fig10":
            im.save(HERE / "paper_fig10.png")
        res[key] = read_bars(np.array(im) < 128, labels)
    (HERE / "figures_gbm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
