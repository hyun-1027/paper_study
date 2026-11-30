"""Pinheiro · Weber · Barroso (FAST 2007) 노트의 책상 확인 셈 1 ~ 9 와 그림 둘.

표준 라이브러리만 쓴다. python make_figures.py 로 셈을 찍고 checks_pinheiro.json 과 그림 둘을 쓴다.
- 그림 값은 read_figures.py 가 원문 PDF 에서 픽셀로 읽어 쓴 figures_pinheiro.json 을 읽는다.
- 본문 숫자(신호를 가진 디스크의 몫, 60 일 비, 생존 몫)는 원문 3.5절 문장에서 옮겼다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_pinheiro.json").read_text(encoding="utf-8"))
BARS = FIG["bars"]
AGES = ["3-Month", "6-Month", "1 Year", "2 Year", "3 Year", "4 Year", "5 Year"]
AGE_KO = {"3-Month": "3 달", "6-Month": "6 달", "1 Year": "1 년", "2 Year": "2 년",
          "3 Year": "3 년", "4 Year": "4 년", "5 Year": "5 년"}

# 원문 3.5절 문장: 전체 디스크 가운데 그 신호가 0 이 아닌 몫(%)
PREVALENCE = {"Scan Errors": 2.0,       # 「fewer than 2%」 -> 2 는 위 끝
              "Realloc Count": 9.0,     # 「About 9%」
              "Off Realloc": 4.0,       # 「About 4%」
              "Prob Count": 2.0,        # 「About 2%」
              "CRC Errors": 2.0,        # 「About 2%」
              "Seek Errors": 72.0}      # 「> 72% of our drives have it」 -> 72 는 아래 끝
# 원문의 「첫 오류 뒤 60 일 안에 고장 날 확률이 0 인 디스크의 몇 배」
SIXTY_DAY = {"fig8": ("스캔 오류", 39), "fig11": ("재할당", 14), "fig12": ("오프라인 재할당", 21), "fig13": ("유예", 16)}
SIG_FIG = {"fig6": "스캔 오류", "fig7": "재할당", "fig9": "오프라인 재할당", "fig10": "유예"}


def r2(x):
    return round(x, 2)


def calc1_ratio():
    """그림 6 · 7 · 9 · 10: 나이 묶음마다 오류 있음 AFR / 오류 없음 AFR."""
    out = {}
    for k, name in SIG_FIG.items():
        v = BARS[k]["values"]
        rows = {}
        for a in AGES:
            if f"{a} Error" in v:
                rows[a] = dict(no=v[f"{a} No Error"], err=v[f"{a} Error"], ratio=r2(v[f"{a} Error"] / v[f"{a} No Error"]))
        rs = [x["ratio"] for x in rows.values()]
        out[name] = dict(rows=rows, min=min(rs), max=max(rs))
    re = out["재할당"]["rows"]
    out["재할당 3~6 배 안에 드는 묶음"] = [a for a, x in re.items() if 3 <= x["ratio"] <= 6]
    return out


def calc2_baseline():
    """그림 2(옛 수리 기록, 약 5 년)의 나이별 AFR 과, 9 달 관찰 창 그림의 같은 나이 묶음 값의 위 끝."""
    f2, f3, f5 = BARS["fig2"]["values"], BARS["fig3"]["values"], BARS["fig5"]["values"]
    out = {}
    for a in AGES:
        t5 = [v for key, v in f5.items() if key.startswith(a + " ")]
        t3 = [v for key, v in f3.items() if key.startswith(a + " ")]
        out[a] = dict(fig2=f2[a], fig5_max=max(t5) if t5 else None, fig3_max=max(t3) if t3 else None,
                      fig2_over_fig5_max=r2(f2[a] / max(t5)) if t5 else None)
    return out


def calc3_bayes(p_fail):
    """그림 14(고장 디스크 가운데 그 신호를 가진 몫)와 본문의 신호 보유 몫으로 센 들어 올림과 위험비."""
    f14 = BARS["fig14"]["values"]
    out = {}
    for s, prev in PREVALENCE.items():
        q = f14[s] / 100          # P(신호 | 고장)
        p = prev / 100            # P(신호)
        lift = q / p              # P(고장 | 신호) / P(고장)
        rr = lift / ((1 - q) / (1 - p))
        fpr = (p - q * p_fail) / (1 - p_fail)
        prec = q * p_fail / p
        out[s] = dict(failed_share=f14[s], prevalence=prev, lift=r2(lift), risk_ratio=r2(rr),
                      alarm_share_of_healthy=round(100 * fpr, 1), precision=round(100 * prec, 1))
    return out


def calc4_union():
    f14 = BARS["fig14"]["values"]
    four = ["Scan Errors", "Realloc Count", "Off Realloc", "Prob Count"]
    s = sum(f14[k] for k in four)
    return dict(sum_of_four=r2(s), union_upper=44.0, realloc_alone=f14["Realloc Count"],
                others_add_at_most=r2(44.0 - f14["Realloc Count"]),
                any_error=f14["Any Error"], none_from_fig14=r2(100 - f14["Any Error"]))


def calc5_control():
    c = FIG["curves"]["fig8"]["control"]
    s8 = c["7.9"]
    afr = 1 - s8 ** (12 / 7.9)
    return dict(S_2=c["2.0"], S_7_9=s8, fail_7_9=round(100 * (1 - s8), 2), annualized=round(100 * afr, 2))


def calc6_sixty(control_s2):
    out = {}
    for k, (name, paper) in SIXTY_DAY.items():
        s2 = FIG["curves"][k]["left_solid"]["2.0"]
        p = 1 - s2
        out[name] = dict(S_2=s2, fail_2mo=round(100 * p, 1), paper_ratio=paper,
                         ratio_vs_control=round(p / (1 - control_s2), 1),
                         implied_baseline=round(100 * p / paper, 2))
    return out


def calc7_start():
    out = {}
    for k, (name, _) in SIXTY_DAY.items():
        cv = FIG["curves"][k]
        out[name] = dict(S_start=cv["left_solid"]["0.0"], drop=round(100 * (1 - cv["left_solid"]["0.0"]), 1),
                         days=round(3 / cv["px_per_month"] * 30.4, 1), S_7_9=cv["left_solid"]["7.9"])
    return out


def calc8_temp():
    pts = FIG["fig4"]["points"]
    lo = min(pts, key=lambda p: p[1])
    f5 = BARS["fig5"]["values"]
    return dict(first=pts[0], min=lo, ratio_first_over_min=r2(pts[0][1] / lo[1]),
                three_year_ge45=f5["3 Year >=45"], three_year_30_35=f5["3 Year [30,35)"],
                three_year_ratio=r2(f5["3 Year >=45"] / f5["3 Year [30,35)"]))


# ---------------------------------------------------------------- 그림

def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def write(name, out):
    out.append("</svg>")
    (HERE / name).write_text("\n".join(out) + "\n", encoding="utf-8")


COLS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # 검사 스크립트로 확인한 순서(흰 바탕)
MARK = ["circle", "square", "diamond", "triangle"]


def marker(kind, x, y, c):
    if kind == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
    if kind == "square":
        return f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
    if kind == "diamond":
        return f'<path d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y:.1f} L{x:.1f},{y + 6:.1f} L{x - 6:.1f},{y:.1f} Z" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
    return f'<path d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y + 5:.1f} L{x - 6:.1f},{y + 5:.1f} Z" fill="{c}" stroke="#ffffff" stroke-width="2"/>'


def fig01(c1):
    W, H = 900, 500
    L, R, T, B = 80, 720, 70, 400
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">신호가 있는 디스크의 AFR 은 없는 디스크의 몇 배인가 — 나이 묶음마다</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 1. 원문 그림 6 · 7 · 9 · 10 의 막대 높이를 픽셀로 읽어 나눴다. 세로축은 로그 눈금. 회색 띠와 선은 본문 문장이다</text>')
    lo, hi = math.log10(1), math.log10(40)

    def Y(v):
        return B - (math.log10(v) - lo) / (hi - lo) * (B - T)

    def X(i):
        return L + 40 + i * (R - L - 80) / 6
    for v in (1, 2, 3, 5, 10, 20, 40):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v}</text>')
    out.append(f'<text x="22" y="{(T + B) / 2:.0f}" transform="rotate(-90 22 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">오류 있음 AFR / 오류 없음 AFR (배)</text>')
    # 본문 문장: 재할당 3 ~ 6 배, 스캔 오류 열 배
    out.append(f'<rect x="{L}" y="{Y(6):.1f}" width="{R - L}" height="{Y(3) - Y(6):.1f}" fill="#d9d9d9" fill-opacity="0.45"/>')
    out.append(f'<text x="{R + 8}" y="{(Y(3) + Y(6)) / 2 + 4:.1f}" fill="#555">본문: 재할당 「3~6배」</text>')
    out.append(f'<line x1="{L}" y1="{Y(10):.1f}" x2="{R}" y2="{Y(10):.1f}" stroke="#8a8a8a" stroke-dasharray="5 4" stroke-width="1.5"/>')
    out.append(f'<text x="{R + 8}" y="{Y(10) + 4:.1f}" fill="#555">본문: 스캔 오류 「열 배」</text>')
    for i, a in enumerate(AGES):
        out.append(f'<text x="{X(i):.1f}" y="{B + 22}" text-anchor="middle" fill="#333">{AGE_KO[a]}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 44}" text-anchor="middle" fill="#555">고장 때의 나이 묶음 (원문 그림 2 와 같은 묶음)</text>')
    names = ["스캔 오류", "재할당", "오프라인 재할당", "유예"]
    label_y = []
    for j, n in enumerate(names):
        rows = c1[n]["rows"]
        pts = [(X(AGES.index(a)), Y(x["ratio"])) for a, x in rows.items()]
        out.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + f'" fill="none" stroke="{COLS[j]}" stroke-width="2"/>')
        for x, y in pts:
            out.append(marker(MARK[j], x, y, COLS[j]))
        label_y.append([pts[-1][1], j, n, pts[-1][0]])
    # 끝 이름표가 겹치지 않게 14 픽셀 간격으로 민다
    label_y.sort()
    for k in range(1, len(label_y)):
        label_y[k][0] = max(label_y[k][0], label_y[k - 1][0] + 15)
    for y, j, n, x in label_y:
        out.append(f'<text x="{x + 12:.1f}" y="{y + 4:.1f}" fill="#222">{n}</text>')
    # 범례(모양 + 이름)
    lx = 80
    for j, n in enumerate(names):
        out.append(marker(MARK[j], lx, 476, COLS[j]))
        out.append(f'<text x="{lx + 12}" y="{480}" fill="#222">{n}</text>')
        lx += 150
    write("fig01_ratio_by_age.svg", out)


def fig02(c2):
    W, H = 900, 450
    L, R, T, B = 80, 860, 70, 380
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">원문 그림 2 의 나이별 AFR 과, 9 달 관찰 창 그림 5 에서 같은 나이 묶음의 가장 높은 값</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 2. 그림 5 의 다섯 온도 묶음은 15 도 위를 모두 덮는다. 섞은 값은 그 가운데 가장 높은 값을 넘을 수 없다. 5 년 묶음은 그림 5 에 없다</text>')
    vmax = 16

    def Y(v):
        return B - v / vmax * (B - T)
    for v in range(0, 17, 2):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v}</text>')
    out.append(f'<text x="22" y="{(T + B) / 2:.0f}" transform="rotate(-90 22 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">AFR (%)</text>')
    ages = AGES[:6]
    gw = (R - L) / len(ages)
    bw = 34
    for i, a in enumerate(ages):
        cx = L + gw * (i + 0.5)
        row = c2[a]
        for j, (key, col) in enumerate((("fig2", COLS[0]), ("fig5_max", COLS[1]))):
            v = row[key]
            x = cx - bw - 1 + j * (bw + 2)
            out.append(f'<path d="M{x:.1f},{B} V{Y(v) + 4:.1f} Q{x:.1f},{Y(v):.1f} {x + 4:.1f},{Y(v):.1f} H{x + bw - 4:.1f} Q{x + bw:.1f},{Y(v):.1f} {x + bw:.1f},{Y(v) + 4:.1f} V{B} Z" fill="{col}"/>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{Y(v) - 6:.1f}" text-anchor="middle" fill="#222" font-size="11">{v:.2f}</text>')
        out.append(f'<text x="{cx:.1f}" y="{B + 22}" text-anchor="middle" fill="#333">{AGE_KO[a]}</text>')
    out.append(f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="#999"/>')
    out.append(f'<rect x="80" y="410" width="14" height="14" rx="3" fill="{COLS[0]}"/>')
    out.append('<text x="100" y="422" fill="#222">그림 2 (옛 수리 기록, 약 5 년)</text>')
    out.append(f'<rect x="330" y="410" width="14" height="14" rx="3" fill="{COLS[1]}"/>')
    out.append('<text x="350" y="422" fill="#222">그림 5 다섯 온도 묶음 가운데 가장 높은 값 (9 달 창)</text>')
    write("fig02_baseline_two_sources.svg", out)


def main():
    c1 = calc1_ratio()
    c2 = calc2_baseline()
    c5 = calc5_control()
    c3 = calc3_bayes(c5["fail_7_9"] / 100)
    c4 = calc4_union()
    c6 = calc6_sixty(c5["S_2"])
    c7 = calc7_start()
    c8 = calc8_temp()
    checks = {"셈 1 나이 묶음별 비": c1, "셈 2 두 출처의 AFR": c2, "셈 3 베이즈": c3, "셈 4 네 신호의 합집합": c4,
              "셈 5 대조군 곡선": c5, "셈 6 60 일 비": c6, "셈 7 곡선의 출발점과 8 달 값": c7, "셈 8 온도": c8}
    (HERE / "checks_pinheiro.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in checks.items():
        print("==", k)
        print(json.dumps(v, ensure_ascii=False))
    fig01(c1)
    fig02(c2)


if __name__ == "__main__":
    main()
