"""Telemanom (KDD 2018) 원문 그림 넷을 PDF 에서 꺼낸다.

PyMuPDF 와 Pillow 가 필요하다. 원문의 그림 1 ~ 4 는 모두 PDF 안에 래스터 그림 하나씩으로 들어 있어
잘라 내지 않고 그 그림을 그대로 꺼내 긴 변을 1,000 픽셀로 줄인다.

    python crop_paper_figures.py <arXiv v3 PDF 경로>
"""
import sys
from pathlib import Path

import pymupdf
from PIL import Image

HERE = Path(__file__).resolve().parent
# (쪽 번호(1 부터), 저장 이름)
TARGETS = [
    (3, "paper_fig1_inputs_and_errors.png"),
    (4, "paper_fig2_pruning_example.png"),
    (5, "paper_fig3_command_encoding.png"),
    (7, "paper_fig4_precision_recall.png"),
]


def main(pdf_path):
    doc = pymupdf.open(pdf_path)
    for page_no, name in TARGETS:
        page = doc[page_no - 1]
        imgs = page.get_images(full=True)
        if len(imgs) != 1:
            raise SystemExit(f"{page_no} 쪽 그림 수가 {len(imgs)} 이다(1 을 기대)")
        pix = pymupdf.Pixmap(doc, imgs[0][0])
        if pix.n - pix.alpha > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        raw = HERE / ("_raw_" + name)
        pix.save(raw)
        im = Image.open(raw).convert("RGB")
        im.thumbnail((1000, 1000))
        im.save(HERE / name, optimize=True)
        raw.unlink()
        print(name, im.size)


if __name__ == "__main__":
    main(sys.argv[1])
