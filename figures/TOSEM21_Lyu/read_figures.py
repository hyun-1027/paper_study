"""Lyu 외 (ACM TOSEM 2021) 원문 PDF 에서 그림 값을 읽고 원문 그림을 잘라 둔다.

python read_figures.py <원문 PDF 경로>
- 원문 그림은 모두 R(ggplot2) 이 그린 PDF 벡터다. 점은 ZapfDingbats 글자, 상자 그림의 가운데 선은
  굵은 선분, 기준선은 빨강 · 파랑 선분이다. 값은 회색 눈금 막대의 위치에 1 차 식으로 옮긴다.
- 그림 4 (RQ1 상자 그림, 가운데 선 · 파랑 기준선), 그림 5 (고장률 꺾은선의 꼭짓점),
  그림 7 · 8 (RQ2 검증 · 시험 가운데 선, 빨강 기준선, 위쪽 효과 크기 글자 N · S · M · L),
  그림 9 (Scott-Knott 무리 띠와 상자 가운데 선), 그림 12 (표류 판정 점: 빨강 글자 = FALSE, 청록 세모 = TRUE),
  그림 16 · 17 (갱신 횟수별 AUC · 비용 점) 을 읽는다.
결과는 figures_lyu.json 에 쓴다. pymupdf 가 필요하다.
"""
import json
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
SPLITS = ["R50", "R60", "R70", "R80", "R90", "T50", "T60", "T70", "T80", "T90"]
MODELS = ["RF", "NN", "CART", "RGF", "SVM"]
GREY = (0.2, 0.2, 0.2)


def rgb(c):
    return tuple(round(x, 2) for x in (c or ()))


def ticks(page):
    """회색 눈금 막대: (세로 눈금 = 짧은 가로 선분, 가로 눈금 = 짧은 세로 선분)."""
    rs = [q["rect"] for q in page.get_drawings()
          if q["type"] == "s" and q.get("color") and tuple(round(x, 1) for x in q["color"]) == GREY]
    yt = [r for r in rs if r.height < 0.05 and r.width < 3]
    xt = [r for r in rs if r.width < 0.05 and r.height < 3]
    return yt, xt


def dingbats(page):
    """ZapfDingbats 글자(점)의 가운데와 색."""
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                if s["font"] != "ZapfDingbats":
                    continue
                for ch in s["chars"]:
                    if ch["c"].strip():
                        x0, y0, x1, y1 = ch["bbox"]
                        out.append(((x0 + x1) / 2, (y0 + y1) / 2, s["color"]))
    return out


def lin(y, ya, va, yb, vb):
    return va + (y - ya) / (yb - ya) * (vb - va)


def fig4(doc):
    """그림 4: 15 쪽. 패널 2 (Google · Backblaze) x 줄 2 (CART · RF) x 지표 3, 칸마다 상자 10 개."""
    p = doc[14]
    dr = p.get_drawings()
    meds = [q["rect"] for q in dr if q["type"] == "s" and abs((q.get("width") or 0) - 1.29) < 0.02]
    blue = [q["rect"] for q in dr if q["type"] == "s" and q.get("color") == (0.0, 0.0, 1.0)]
    out = {}
    for ds, (xl, xr) in (("Google", (90, 300)), ("Backblaze", (305, 520))):
        for model, (ytop, y0, y1) in (("CART", (118, 163.96, 120.48)), ("RF", (169, 215.11, 171.62))):
            # 눈금 글자 0.00 · 1.00 의 가운데 높이 (네 패널 모두 같다)
            M = sorted(((r.x0 + r.x1) / 2, r.y0) for r in meds if xl < r.x0 < xr and ytop < r.y0 < y0 + 2)
            B = [r for r in blue if xl < r.x0 < xr and ytop < r.y0 < y0 + 2]
            for k, met in enumerate(("AUC", "F1", "MCC")):
                seg = M[k * 10:(k + 1) * 10]
                base = [r for r in B if r.x0 <= seg[0][0] <= r.x1]
                out[f"{ds}/{model}/{met}"] = dict(
                    base=round(lin(base[0].y0, y0, 0, y1, 1), 3),
                    median={n: round(lin(y, y0, 0, y1, 1), 3) for n, (x, y) in zip(SPLITS, seg)})
    return out


def fig5(doc):
    """그림 5: 16 쪽. 꺾은선(검정)의 꼭짓점. 세로 눈금 0% 는 y 204.84, 맨 위 눈금(3.0% · 0.20%)은 113.64."""
    p = doc[15]
    out = {}
    for q in p.get_drawings():
        if q["type"] == "s" and q.get("color") == (0.0, 0.0, 0.0) and q["rect"].width > 50:
            pts = []
            for it in q["items"]:
                if it[0] == "l":
                    for pt in it[1:3]:
                        if not pts or abs(pts[-1].x - pt.x) > 0.01 or abs(pts[-1].y - pt.y) > 0.01:
                            pts.append(pt)
            top = 3.0 if q["rect"].x0 < 300 else 0.20
            name = "Google_daily_pct" if q["rect"].x0 < 300 else "Backblaze_monthly_pct"
            out[name] = [round(lin(pt.y, 204.8404, 0, 113.6441, top), 4) for pt in pts]
    return out


def fig78(doc):
    """그림 7 (19 쪽, Google) · 그림 8 (20 쪽, Backblaze). 짙은 파랑 = 검증, 짙은 초록 = 시험(범례 순서와 무작위 분할의 높낮이로 확인)."""
    out = {}
    for pn, ds in ((19, "Google"), (20, "Backblaze")):
        p = doc[pn - 1]
        dr = p.get_drawings()
        yt, _ = ticks(p)
        meds = [q for q in dr if q["type"] == "s" and abs((q.get("width") or 0) - 1.01) < 0.02]
        red = [q["rect"] for q in dr if q["type"] == "s" and q.get("color") == (1.0, 0.0, 0.0)]
        xs = sorted({round(r.x0) for r in yt})
        res = {}
        for mi, m in enumerate(MODELS):
            for ki, met in enumerate(("AUC", "F1", "MCC")):
                col = sorted([r for r in yt if abs(r.x0 - xs[ki]) < 2], key=lambda r: r.y0)
                row = col[mi * 4:(mi + 1) * 4]
                vals = [1.0, 0.9, 0.8, 0.7] if met == "AUC" else [0.6, 0.4, 0.2, 0.0]
                ytop, ybot = row[0].y0, row[-1].y0
                xr = (xs[ki], xs[ki + 1] - 10 if ki < 2 else xs[ki] + 110)
                M = sorted(((q["rect"].x0 + q["rect"].x1) / 2, q["rect"].y0, q["color"][1] > 0.2)
                           for q in meds if xr[0] < q["rect"].x0 < xr[1] and ytop - 6 < q["rect"].y0 < ybot + 6)
                R = [r for r in red if xr[0] < r.x0 < xr[1] and ytop - 6 < r.y0 < ybot + 6]
                v = lambda y: lin(y, ybot, vals[-1], ytop, vals[0])
                res[f"{m}/{met}"] = dict(
                    validation={n: round(v(y), 3) for n, (x, y, g) in zip(SPLITS, [t for t in M if not t[2]])},
                    testing={n: round(v(y), 3) for n, (x, y, g) in zip(SPLITS, [t for t in M if t[2]])},
                    baseline=round(v(R[0].y0), 3))
        # 효과 크기 글자: 세로 자리마다 30 자 (지표 3 x 분할 10), 가로 순서로 읽는다
        rows = {}
        for w in p.get_text("words"):
            if w[4] in ("N", "S", "M", "L") and w[1] < 480:
                rows.setdefault(round(w[1]), []).append((w[0], w[4]))
        letters = {}
        for mi, y in enumerate(sorted(rows)):
            s = "".join(c for _, c in sorted(rows[y]))
            for ki, met in enumerate(("AUC", "F1", "MCC")):
                letters[f"{MODELS[mi]}/{met}"] = dict(zip(SPLITS, s[ki * 10:(ki + 1) * 10]))
        out[ds] = dict(medians=res, effect=letters)
    return out


def fig9(doc):
    """그림 9: 21 쪽. 무리 띠(회색 0.85 채움)와 상자 가운데 선(굵기 0.85), 기운 이름 글자의 오른쪽 끝."""
    p = doc[20]
    dr = p.get_drawings()
    strips = sorted([q["rect"] for q in dr if q["type"] == "f" and rgb(q["fill"]) == (0.85, 0.85, 0.85)],
                    key=lambda r: (r.y0, r.x0))
    labels = []
    for b in p.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            t = "".join(s["text"] for s in line["spans"])
            if "/" in t and len(t) < 12:
                labels.append((t, line["bbox"][2], line["bbox"][1]))
    med = [q for q in dr if q["type"] == "s" and rgb(q.get("color")) in ((0.97, 0.46, 0.43), (0.0, 0.75, 0.77))
           and abs(q["width"] - 0.85) < 0.05]
    out = {}
    # 눈금 글자 0.00 의 가운데 높이와 맨 위 글자의 높이
    for ds, (ylo, yhi, y0, y1, v1) in (("Google", (100, 200, 138.17, 126.07, 0.10)),
                                       ("Backblaze", (200, 300, 231.63, 215.79, 0.15))):
        ms = sorted(((q["items"][0][1].x + q["items"][0][2].x) / 2, q["items"][0][1].y, q["color"][0] > 0.5)
                    for q in med if ylo < q["rect"].y0 < yhi)
        labs = sorted([lb for lb in labels if ylo < lb[2] < yhi], key=lambda lb: lb[1])
        assert len(ms) == len(labs) == 50
        boxes = {}
        for lb, (x, y, is_red) in zip(labs, ms):
            assert ("/R" in lb[0]) == is_red  # 빨강 = 무작위, 청록 = 시간
            assert 3.0 < lb[1] - x < 3.3      # 이름 글자 끝과 상자 가운데의 간격이 모두 같다
            rank = 1 + [i for i, r in enumerate([s for s in strips if ylo < s.y0 < yhi])
                        if r.x0 - 0.5 <= x <= r.x1 + 0.5][0]
            boxes[lb[0]] = dict(median=round(lin(y, y0, 0, y1, v1), 4), rank=rank)
        out[ds] = boxes
    return out


def fig12(doc):
    """그림 12: 25 쪽. 청록 세모(TRUE)는 R 의 세모 꼴이라 점이 상자 위에서 2/3 높이에 있다."""
    p = doc[24]
    dr = p.get_drawings()
    yt, xt = ticks(p)
    tri = [q["rect"] for q in dr if q.get("fill") and rgb(q["fill"]) == (0.0, 0.75, 0.77)]
    pts = [((r.x0 + r.x1) / 2, r.y0 + r.height * 2 / 3, True) for r in tri]
    pts += [(x, y, False) for x, y, c in dingbats(p)]
    pts = [t for t in pts if t[0] < 440]  # 범례 빼기
    out = {}
    for ds, ylo, yhi, top, ntick, step in (("Google", 0, 250, 3.0, 9, 3), ("Backblaze", 250, 420, 1.5, 6, 2)):
        ys = sorted(r.y0 for r in yt if ylo < r.y0 < yhi)
        xs = sorted(r.x0 for r in xt if ylo < r.y0 < yhi)
        for i, m in enumerate(MODELS):
            f = xs[i * ntick:(i + 1) * ntick]
            per = (f[1] - f[0]) / step
            P = sorted((round(2 + (x - f[0]) / per), round(lin(y, ys[-1], 0, ys[0], top), 3), t)
                       for x, y, t in pts if ylo < y < yhi and f[0] - per * 1.5 < x < f[-1] + per * 1.5)
            out[f"{ds}/{m}"] = [dict(period=a, rel_diff=b, drift=t) for a, b, t in P]
    return out


def fig1617(doc):
    """그림 16 (30 쪽, AUC) · 17 (31 쪽, 정지 모형에 대한 시간 비용 비). 가로 눈금 2 · 6 · ... · 22, 점은 N = 2, 4, ..., 24."""
    out = {}
    for pn, name, top, bot in ((30, "fig16_auc", 0.95, 0.75), (31, "fig17_cost", 12, 2)):
        p = doc[pn - 1]
        yt, xt = ticks(p)
        ys = sorted(r.y0 for r in yt)
        rows = [ys[:len(ys) // 2], ys[len(ys) // 2:]]
        xs = sorted(r.x0 for r in xt)
        fac = [xs[i * 6:(i + 1) * 6] for i in range(5)]
        pts = [(x, y) for x, y, c in dingbats(p)]
        for ri, ds in enumerate(("Google", "Backblaze")):
            r = rows[ri]
            for m, f in zip(MODELS, fac):
                per = (f[1] - f[0]) / 4
                P = sorted((round(2 + (x - f[0]) / per), round(lin(y, r[-1], bot, r[0], top), 4))
                           for x, y in pts if r[0] - 8 < y < r[-1] + 8 and f[0] - per * 2 < x < f[-1] + per * 4)
                out[f"{name}/{ds}/{m}"] = {str(n): v for n, v in P}
    return out


CROPS = {  # (쪽 번호 1 부터, 자를 사각형 pt) -> 파일 이름
    "paper_fig1.png": (3, (78, 90, 500, 232)),
    "paper_fig4.png": (15, (72, 100, 505, 301)),
    "paper_fig5.png": (16, (128, 100, 522, 258)),
    "paper_fig6.png": (17, (90, 90, 485, 219)),
    "paper_fig7.png": (19, (80, 90, 535, 491)),
    "paper_fig8.png": (20, (116, 90, 572, 491)),
    "paper_fig9.png": (21, (72, 100, 508, 290)),
    "paper_fig10_11.png": (22, (100, 100, 545, 470)),
    "paper_fig12.png": (25, (72, 100, 508, 425)),
    "paper_fig16.png": (30, (90, 90, 522, 278)),
    "paper_fig17.png": (31, (90, 90, 485, 278)),
}


def crops(doc):
    for name, (pn, rect) in CROPS.items():
        doc[pn - 1].get_pixmap(dpi=200, clip=pymupdf.Rect(*rect)).save(str(HERE / name))


def main():
    doc = pymupdf.open(sys.argv[1])
    out = dict(fig4=fig4(doc), fig5=fig5(doc), fig7_8=fig78(doc), fig9=fig9(doc), fig12=fig12(doc),
               fig16_17=fig1617(doc))
    (HERE / "figures_lyu.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    crops(doc)
    print("ok", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
