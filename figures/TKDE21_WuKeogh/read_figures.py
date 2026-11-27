"""Wu · Keogh 원문 그림 10(야후 A1 의 가장 오른쪽 이상 라벨 위치 막대그래프)을 PDF 벡터 좌표로 읽는다.

    python read_figures.py <원문 PDF>
PyMuPDF 를 쓴다. 결과는 figures_wu_keogh.json 에 쓴다.
세로축은 눈금 0 과 35 의 선 높이로, 가로축은 막대 폭으로 칸 번호를 센다(0% 와 100% 사이를 같은 폭으로 나눈 칸).
"""
import json
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent


def main():
    doc = pymupdf.open(sys.argv[1])
    page = doc[5]  # 6 쪽
    ticks, bars, axis = [], [], None
    for g in page.get_drawings():
        r = g["rect"]
        if not (380 < r.y1 < 460 and r.x0 < 280):
            continue
        if g["type"] == "f":
            bars.append((r.x0, r.x1, r.y0, r.y1))
        elif abs(r.y0 - r.y1) < 0.01 and r.x1 - r.x0 < 3 and r.x1 < 42:  # 세로축 눈금만(가로축 끝 눈금은 뺀다)
            ticks.append(r.y0)
        elif abs(r.x0 - r.x1) < 0.01:
            axis = (r.x0, r.y0, r.y1)
    y0, y35 = max(ticks), min(ticks)  # 눈금 0 과 35
    unit = (y0 - y35) / 35
    width = sum(b[1] - b[0] for b in bars) / len(bars)
    x_left = axis[0]
    out = []
    for x0, x1, top, bottom in sorted(bars):
        out.append({"bin": round((x0 - x_left) / width), "x0": x0, "height_pt": bottom - top,
                    "count": (bottom - top) / unit})
    nbins = round((max(b[1] for b in bars) - x_left) / width)
    res = {"unit_pt_per_series": unit, "bar_width_pt": width, "x_left": x_left, "nbins": nbins, "bars": out}
    (HERE / "figures_wu_keogh.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for b in out:
        print(b["bin"], round(b["count"], 3))
    print("nbins", nbins)


if __name__ == "__main__":
    main()
