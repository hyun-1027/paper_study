"""Anomaly Transformer (ICLR 2022) 원문 그림 1 ~ 7 을 PDF 에서 잘라 PNG 로 쓴다.

PyMuPDF 가 필요하다. 쪽의 해당 자리를 200 dpi 로 그려 잘라 낸다.
자리는 캡션까지 넣은 사각형(pt, 왼쪽 위 원점)이다. arXiv v5 기준이다.

    python crop_paper_figures.py <arXiv v5 PDF 경로>
"""
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
# (쪽 번호(1 부터), (x0, y0, x1, y1), 저장 이름)
TARGETS = [
    (4, (108, 76, 504, 286), "paper_fig1_architecture.png"),
    (5, (108, 76, 504, 227), "paper_fig2_minimax.png"),
    (7, (108, 78, 504, 187), "paper_fig3_roc.png"),
    (7, (372, 556, 506, 696), "paper_fig4_neurips_ts.png"),
    (8, (108, 388, 504, 669), "paper_fig5_criterion_cases.png"),
    (9, (108, 132, 504, 290), "paper_fig6_learned_sigma.png"),
    (13, (108, 238, 504, 392), "paper_fig7_sensitivity.png"),
]


def main(pdf_path):
    doc = pymupdf.open(pdf_path)
    for page_no, box, name in TARGETS:
        page = doc[page_no - 1]
        pix = page.get_pixmap(dpi=200, clip=pymupdf.Rect(*box))
        pix.save(HERE / name)
        print(name, pix.width, pix.height)


if __name__ == "__main__":
    main(sys.argv[1])
