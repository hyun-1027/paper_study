"""원문 그림 4(정밀도-재현율 산점도)의 점 좌표를 읽는다.

그림 4 는 PDF 안에 800 x 800 래스터 그림으로 들어 있다. 주황(비모수) · 파랑(가우스 꼬리) 표지를
색으로 골라 덩어리마다 중심을 잡고, 축 눈금 글자의 중심으로 픽셀을 값으로 바꾼다.
두 표지가 겹친 덩어리는 넓이가 표지 하나의 두 배 가까이라 y(또는 x) 로 두 무리로 나눈다.

    python read_fig4.py <arXiv v3 PDF 경로>      -> fig4_readings.json

numpy · scipy · Pillow · PyMuPDF 가 필요하다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent


def load(pdf_path):
    doc = pymupdf.open(pdf_path)
    page = doc[6]
    xref = page.get_images(full=True)[0][0]
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n - pix.alpha > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return arr[..., :3].astype(int)


def label_centers(mask):
    lab, n = ndimage.label(mask)
    out = []
    sizes = [int((lab == i).sum()) for i in range(1, n + 1)]
    big = [s for s in sizes if s >= 200]
    one = min(big)  # 표지 하나의 넓이
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) < 200:
            continue
        k = int(round(len(ys) / one))
        k = max(1, min(k, 2))
        if k == 1:
            out.append((xs.mean(), ys.mean()))
            continue
        # 두 표지: 위 · 아래(또는 왼 · 오른)로 나눈다. 고르는 축은 퍼짐이 큰 쪽
        coord = ys if ys.ptp() >= xs.ptp() else xs
        lo, hi = coord.min(), coord.max()
        c1, c2 = lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75
        for _ in range(50):
            g = np.abs(coord - c1) <= np.abs(coord - c2)
            c1, c2 = coord[g].mean(), coord[~g].mean()
        for g in (np.abs(coord - c1) <= np.abs(coord - c2), np.abs(coord - c1) > np.abs(coord - c2)):
            out.append((xs[g].mean(), ys[g].mean()))
    return out


def tick_centers(gray):
    dark = gray < 100
    # y 눈금 글자: 왼쪽 띠
    rows = dark[:, 50:100].sum(1) > 0
    lab, n = ndimage.label(rows)
    ylab = [float(np.where(lab == i)[0].mean()) for i in range(1, n + 1)]
    # x 눈금 글자: 아래 띠. 「0.5」 처럼 세 조각(0 · 점 · 5)이 한 글자 묶음이다
    cols = dark[705:745, :].sum(0) > 0
    lab, n = ndimage.label(cols)
    segs = [np.where(lab == i)[0] for i in range(1, n + 1)]
    groups, cur = [], [segs[0]]
    for s in segs[1:]:
        if s.min() - cur[-1].max() <= 10:
            cur.append(s)
        else:
            groups.append(cur)
            cur = [s]
    groups.append(cur)
    xlab = [float((g[0].min() + g[-1].max()) / 2) for g in groups]
    return ylab, xlab


def main(pdf_path):
    a = load(pdf_path)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    gray = (R + G + B) / 3
    orange = (R > 200) & (G > 120) & (G < 175) & (B < 80)
    blue = (R < 110) & (G > 100) & (G < 145) & (B > 140)
    ylab, xlab = tick_centers(gray)
    # 눈금 글자 여섯(0.5 ~ 1.0) 가운데 양 끝 글자는 그림 가장자리에서 안쪽으로 밀려 있다.
    # 가운데 넷(0.6 ~ 0.9)으로 직선을 맞춘다.
    yv = [0.9, 0.8, 0.7, 0.6]
    yp = ylab[1:5]
    xv = [0.6, 0.7, 0.8, 0.9]
    xp = xlab[1:5]
    ay, by = np.polyfit(yp, yv, 1)
    ax, bx = np.polyfit(xp, xv, 1)
    resid_y = float(np.max(np.abs(np.polyval([ay, by], yp) - yv)))
    resid_x = float(np.max(np.abs(np.polyval([ax, bx], xp) - xv)))
    pts = []
    for name, m in (("nonparametric", orange), ("gaussian", blue)):
        for x, y in label_centers(m):
            pts.append({
                "series": name,
                "px": [round(float(x), 1), round(float(y), 1)],
                "recall": round(float(ax * x + bx), 4),
                "precision": round(float(ay * y + by), 4),
            })
    pts.sort(key=lambda p: (p["series"], p["recall"], -p["precision"]))
    out = {
        "image_size": list(a.shape[:2]),
        "y_tick_label_centers_px": ylab,
        "x_tick_label_centers_px": xlab,
        "px_per_0.1": {"x": round(0.1 / ax, 2), "y": round(-0.1 / ay, 2)},
        "tick_fit_max_residual": {"x": resid_x, "y": resid_y},
        "points": pts,
    }
    (HERE / "fig4_readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for p in pts:
        print(p)
    print(out["px_per_0.1"], out["tick_fit_max_residual"])


if __name__ == "__main__":
    main(sys.argv[1])
