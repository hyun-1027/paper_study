"""OmniAnomaly (KDD 2019) 원문 그림 1 ~ 7 을 PDF 에서 잘라 PNG 로 쓴다.

PyMuPDF 가 필요하다. 그림 1 만 래스터 그림이고 나머지는 벡터라, 쪽의 해당 자리를 200 dpi 로 그려 잘라 낸다.
자리는 캡션까지 넣은 사각형(pt, 왼쪽 위 원점)이다.

    python crop_paper_figures.py <camera-ready PDF 경로>
"""
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
# (쪽 번호(1 부터), (x0, y0, x1, y1), 저장 이름)
TARGETS = [
    (2, (53, 184, 298, 324), "paper_fig1_server_snippet.png"),
    (3, (318, 312, 560, 425), "paper_fig2_overall_structure.png"),
    (4, (318, 84, 560, 406), "paper_fig3_architecture.png"),
    (6, (318, 370, 560, 467), "paper_fig4_f1best_baselines.png"),
    (7, (318, 588, 560, 692), "paper_fig5_ablation.png"),
    (8, (318, 411, 560, 554), "paper_fig6_z_space.png"),
    (10, (318, 210, 560, 335), "paper_fig7_z_dimension.png"),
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
