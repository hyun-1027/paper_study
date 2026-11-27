"""Wu · Keogh 원문(arXiv v5)에서 노트가 싣는 그림 다섯을 잘라 PNG 로 쓴다.

    python crop_paper_figures.py <원문 PDF>
PyMuPDF 를 쓴다. 자리는 쪽 좌표(pt)로 적었다. 캡션은 자르지 않고 노트 본문에 그림 번호를 적는다.
"""
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
CROPS = {
    "paper_fig1_smd_one_liners.png": (2, (30, 55, 290, 131)),
    "paper_fig3_yahoo_real1.png": (2, (286, 133, 545, 234)),
    "paper_fig9_msl_g1_snippets.png": (5, (24, 130, 284, 292)),
    "paper_fig10_rightmost_location.png": (5, (24, 388, 284, 466)),
    "paper_fig13_noise_invariance.png": (7, (24, 245, 284, 452)),
}


def main():
    doc = pymupdf.open(sys.argv[1])
    for name, (page, rect) in CROPS.items():
        doc[page].get_pixmap(dpi=200, clip=pymupdf.Rect(*rect)).save(HERE / name)
        print("wrote", name)


if __name__ == "__main__":
    main()
