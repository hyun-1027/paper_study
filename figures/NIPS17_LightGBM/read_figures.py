"""LightGBM(NIPS 2017) 본문 PDF 와 보충 자료 PDF 의 시간-정확도 곡선을 벡터 좌표로 읽는다.

본문 그림 1 · 2, 보충 그림 1 ~ 5. 곡선은 matplotlib 꺾은선이라 꼭짓점 좌표가 PDF 안에 그대로 있다.
축은 축 틀에 붙은 짧은 눈금 선의 자리와 눈금 글자의 값으로 맞춘다. 결과는 같은 폴더의 figures_lgb.json.

실행: python read_figures.py <본문 PDF> <보충 자료 PDF>
"""
import json
import sys
from pathlib import Path

import pymupdf

OUT = Path(__file__).with_name("figures_lgb.json")
COLOR = {(0.12, 0.47, 0.71): "blue", (1.0, 0.5, 0.05): "orange", (0.17, 0.63, 0.17): "green", (0.84, 0.15, 0.16): "red"}
# (어느 PDF, 쪽) -> 칸 이름과 색마다의 방법 (범례에서 읽음). 칸은 위 -> 아래, 왼쪽 -> 오른쪽
FOUR = {"blue": "LightGBM", "orange": "lgb_baseline", "green": "xgb_his", "red": "xgb_exa"}
THREE = {"blue": "LightGBM", "orange": "lgb_baseline", "green": "xgb_exa"}
PANELS = {
    (0, 7): [("main_fig1_flight", FOUR), ("main_fig2_letor", FOUR)],
    (1, 4): [("supp_fig1_allstate", FOUR), ("supp_fig2_flight", FOUR)],
    (1, 5): [("supp_fig3_letor", FOUR), ("supp_fig4_kdd10", THREE), ("supp_fig5_kdd12", THREE)],
}


def color_name(c):
    if not c:
        return None
    return COLOR.get(tuple(round(v, 2) for v in c))


def linfit(pairs):
    n = len(pairs)
    mx = sum(p for p, _ in pairs) / n
    my = sum(v for _, v in pairs) / n
    a = sum((p - mx) * (v - my) for p, v in pairs) / sum((p - mx) ** 2 for p, _ in pairs)
    b = my - a * mx
    return a, b, max(abs(a * p + b - v) for p, v in pairs)


def step(lo, hi, d):
    n = round((hi - lo) / d)
    return [round(lo + i * d, 6) for i in range(n + 1)]


# 눈금 값(글자 층에서 읽어 옮김). 자리는 축 틀 바깥의 짧은 눈금 선에서 얻는다
TICKS = {
    "main_fig1_flight": (step(0, 1000, 200), step(0.73, 0.79, 0.01)),
    "main_fig2_letor": (step(0, 400, 50), step(0.40, 0.52, 0.02)),
    "supp_fig1_allstate": (step(0, 3500, 500), step(0.590, 0.605, 0.005)),
    "supp_fig2_flight": (step(0, 1000, 200), step(0.73, 0.79, 0.01)),
    "supp_fig3_letor": (step(0, 400, 50), step(0.40, 0.52, 0.02)),
    "supp_fig4_kdd10": (step(0, 4000, 500), step(0.74, 0.80, 0.01)),
    "supp_fig5_kdd12": (step(0, 20000, 2500), step(0.680, 0.710, 0.005)),
}


def main(paths):
    docs = [pymupdf.open(p) for p in paths]
    result = {}
    for (di, pn), specs in PANELS.items():
        page = docs[di][pn - 1]
        draws = page.get_drawings()
        # 그림 바탕(흰 사각형) 다음에 바로 축 틀(안쪽 흰 사각형)이 온다
        whites = [d["rect"] for d in draws if d.get("fill") == (1.0, 1.0, 1.0) and d["type"] == "f"
                  and len(d["items"]) == 1 and d["rect"].width > 100]
        inner = [r for r in whites if any(o != r and o.contains(r) for o in whites)]
        assert len(inner) == len(specs), (pn, inner)
        for ax, (name, legend) in zip(inner, specs):
            xp = sorted(d["rect"].x0 for d in draws if d["type"] == "fs" and d["rect"].width < 0.1
                        and abs(d["rect"].y0 - ax.y1) < 0.2 and ax.x0 - 1 < d["rect"].x0 < ax.x1 + 1)
            yp = sorted((d["rect"].y0 for d in draws if d["type"] == "fs" and d["rect"].height < 0.1
                         and abs(d["rect"].x1 - ax.x0) < 0.2 and ax.y0 - 1 < d["rect"].y0 < ax.y1 + 1), reverse=True)
            xv, yv = TICKS[name]
            assert (len(xp), len(yp)) == (len(xv), len(yv)), (name, len(xp), len(xv), len(yp), len(yv))
            xt, yt = list(zip(xp, xv)), list(zip(yp, yv))
            ax_a, ax_b, xr = linfit(xt)
            ay_a, ay_b, yr = linfit(yt)
            curves = {}
            for d in draws:
                c = color_name(d.get("color"))
                if c is None or len(d["items"]) < 20:
                    continue
                mid = (d["rect"].x0 + d["rect"].x1) / 2
                if not (ax.x0 - 5 < mid < ax.x1 + 5 and d["rect"].y0 < ax.y1 and d["rect"].y1 > ax.y0):
                    continue
                pts = []
                for it in d["items"]:
                    if it[0] == "l":
                        for p in (it[1], it[2]):
                            if not pts or abs(pts[-1][0] - p.x) + abs(pts[-1][1] - p.y) > 1e-6:
                                pts.append((p.x, p.y))
                vals = [(round(ax_a * x + ax_b, 2), round(ay_a * y + ay_b, 5)) for x, y in pts
                        if ax.x0 - 0.5 <= x <= ax.x1 + 0.5 and ax.y0 - 0.5 <= y <= ax.y1 + 0.5]
                curves[legend[c]] = vals
            result[name] = {
                "x_ticks": sorted(v for _, v in xt), "y_ticks": sorted(v for _, v in yt),
                "x_resid": round(xr, 4), "y_resid": round(yr, 6),
                "x_per_pt": round(abs(ax_a), 4), "y_per_pt": round(abs(ay_a), 6),
                "x_axis": [round(ax_a * ax.x0 + ax_b, 1), round(ax_a * ax.x1 + ax_b, 1)],
                "y_axis": [round(ay_a * ax.y1 + ay_b, 4), round(ay_a * ax.y0 + ay_b, 4)],
                "curves": curves,
            }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=0), encoding="utf-8")
    for k, v in result.items():
        print(k, {a: v[a] for a in v if a != "curves"})
        for m, p in v["curves"].items():
            print("   ", m, len(p), p[:2], "...", p[-2:], "max", max(q[1] for q in p))


if __name__ == "__main__":
    main(sys.argv[1:3])
