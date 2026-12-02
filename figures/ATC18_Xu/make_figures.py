"""Xu 외 (USENIX ATC 2018) 노트의 책상 확인 셈 1 ~ 13 과 내 그림 넷.

표준 라이브러리만 쓴다. python make_figures.py 로 셈을 찍고 checks_xu.json 과 그림 넷을 쓴다.
- 표 3 · 4 와 본문 숫자는 원문 PDF 의 글자 층에서 옮겼다(아래 상수).
- 그림 2 ~ 7 의 값은 read_figures.py 가 픽셀로 읽어 쓴 figures_xu.json 을 읽는다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_xu.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- 원문 숫자

DS = ("D1", "D2", "D3")
# 표 3: 방법마다 (비용, FPR 0.1% 에서의 TPR %). 비용 = 3 x FP + 1 x FN (4.3.1절)
T3 = {"CDEF": {"D1": (2508, 36.50), "D2": (234, 41.09), "D3": (760, 29.67)},
      "RF":   {"D1": (3157, 30.51), "D2": (1211, 34.11), "D3": (1675, 18.81)},
      "SVM":  {"D1": (2907, 15.51), "D2": (258, 21.71), "D3": (792, 7.20)}}
# 표 4: 같은 꼴. Cost-sensitive ranking 은 표 3 CDEF 와 같은 값
T4 = {"Random": {"D1": (1447986, 0.1), "D2": (1146662, 0.1), "D3": (1446929, 0.1)},
      "Ranking": {"D1": (2508, 36.50), "D2": (234, 41.09), "D3": (760, 29.67)},
      "Weighted": {"D1": (2910, 26.52), "D2": (717, 27.91), "D3": (1234, 17.42)},
      "SMOTE": {"D1": (9442, 24.63), "D2": (7812, 27.94), "D3": (8239, 17.68)}}
COST1, COST2 = 3, 1          # 3.2절 · 4.3.1절: 건강을 고장으로(FP) 3, 고장을 놓침(FN) 1
RATIO_H_PER_F = 10000 / 3    # 4.1절: 「In each dataset, the ratio between healthy disks and faulty disks is around 10,000 : 3」
TEXT_REDUCTION = {"RF": 187.92, "SVM": 10.13}       # 4.3.1절 「cost reduction」 (%)
TEXT_FIG4_AVG = {"S": 27.6, "S+A": 30.3, "S+A+F": 35.8}  # 4.3.2절 평균 TPR (%)
TEXT_CV_D1 = 91.64           # 4.4절: Dataset 1 교차 검증 TPR (%)
LEGEND_AUC = {  # 그림 3 · 6 범례(글자는 이미지 안이라 눈으로 옮겼다)
    "fig3": {"D1": dict(RF=0.8549, SVM=0.5259, CDEF=0.9314),
             "D2": dict(RF=0.843, SVM=0.831, CDEF=0.8875),
             "D3": dict(RF=0.8332, SVM=0.8605, CDEF=0.9572)},
    "fig6": {"D1": dict(Weighted=0.884, SMOTE=0.894, Ranking=0.931),
             "D2": dict(Weighted=0.842, SMOTE=0.836, Ranking=0.888),
             "D3": dict(Weighted=0.915, SMOTE=0.926, Ranking=0.957)},
}
TEXT_AUC_D2 = dict(Ranking=88.75, Weighted=84.22, SMOTE=83.56, Random=0.5)   # 4.3.3절, 원문 단위 그대로(%)
N_FEATURES, THETA = 457, 0.10   # 3.1.2절
DOWNTIME_SAVED_MIN = 63000      # 5절: 한 달에 줄인 VM 정지 시간(분)
PONEMON = (505502, 740357, 38)  # 1절: 2010 · 2016 평균 정지 비용(달러), 원문의 「38 percent net change」


def r(x, n=3):
    return round(x, n)


# ---------------------------------------------------------------- 셈

def calc1_reduction():
    """「187.92% cost reduction」 의 분모를 찾는다."""
    out = {}
    for m in ("RF", "SVM"):
        over_cdef = [100 * (T3[m][d][0] - T3["CDEF"][d][0]) / T3["CDEF"][d][0] for d in DS]
        over_base = [100 * (T3[m][d][0] - T3["CDEF"][d][0]) / T3[m][d][0] for d in DS]
        out[m] = dict(per_dataset_over_cdef=[r(v, 2) for v in over_cdef],
                      mean_over_cdef=r(sum(over_cdef) / 3, 2),
                      per_dataset_over_baseline=[r(v, 2) for v in over_base],
                      mean_over_baseline=r(sum(over_base) / 3, 2),
                      text=TEXT_REDUCTION[m])
    return out


def calc2_test_size_and_null_cost():
    """Random Guess 비용으로 시험 집합 크기를 거꾸로 세고, 「아무것도 고르지 않는다」 의 비용과 맞댄다.
    Random Guess = 디스크마다 1/2 확률로 고장이라 함(4.3.1절). 기대 비용 = 3 x N_h / 2 + 1 x N_f / 2.
    N_h / N_f = 10,000 / 3 이면 비용 = N_h x (1.5 + 0.5 x 3 / 10,000)."""
    out = {}
    for d in DS:
        cost = T4["Random"][d][0]
        nh = cost / (COST1 / 2 + COST2 / 2 / RATIO_H_PER_F)
        nf = nh / RATIO_H_PER_F
        null_cost = COST2 * nf  # r = 0: 거짓 양성 0, 고장 전부 놓침
        row = dict(N_healthy=round(nh), N_faulty=r(nf, 1), cost_flag_nothing=r(null_cost, 1))
        for m in ("CDEF", "RF", "SVM"):
            row[f"{m}_cost"] = T3[m][d][0]
            row[f"{m}_over_flag_nothing"] = r(T3[m][d][0] / null_cost, 2)
        for m in ("Weighted", "SMOTE"):
            row[f"{m}_cost"] = T4[m][d][0]
            row[f"{m}_over_flag_nothing"] = r(T4[m][d][0] / null_cost, 2)
        # CDEF 비용이 「아무것도 안 고름」 아래로 오려면 고장 수가 CDEF 비용보다 커야 한다(FN <= N_f 이므로 필요조건)
        row["CDEF_breakeven_faulty_per_10000"] = r(T3["CDEF"][d][0] / nh * 10000, 1)
        # 같은 TPR 에서 CDEF 비용이 맞으려면 FP 가 얼마인가(N_f 추정을 믿을 때)
        tp = T3["CDEF"][d][1] / 100 * nf
        fn = nf - tp
        fp = (T3["CDEF"][d][0] - COST2 * fn) / COST1
        row["CDEF_implied_FP_if_same_TPR"] = r(fp, 1)
        row["CDEF_implied_FPR_pct_if_same_TPR"] = r(100 * fp / nh, 4)
        row["cost_at_FPR_0.1pct_with_table_TPR"] = r(COST1 * 0.001 * nh + COST2 * (1 - T3["CDEF"][d][1] / 100) * nf, 1)
        out[d] = row
    return out


def calc3_cost_threshold():
    """비용 3 : 1 에서 디스크 하나를 고장이라 부를 값이 있으려면 그 디스크가 고장일 확률이 3 / (3 + 1) 을 넘어야 한다.
    사전 몫 3 / 10,003 에서 그 확률에 이르려면 우도비(ROC 의 기울기)가 얼마여야 하나."""
    pi = 1 / (1 + RATIO_H_PER_F)
    p_star = COST1 / (COST1 + COST2)
    prior_odds = pi / (1 - pi)
    lr_needed = (p_star / (1 - p_star)) / prior_odds
    fpr_per_px = FIG["fig3a"]["fpr_per_px"]
    return dict(prior_faulty=r(pi, 7), posterior_needed=p_star, likelihood_ratio_needed=r(lr_needed, 1),
                roc_fpr_per_pixel=fpr_per_px, pixels_for_fpr_0_1pct=r(0.001 / fpr_per_px, 2))


def precision(tpr, fpr, pi):
    return tpr * pi / (tpr * pi + fpr * (1 - pi))


def calc4_precision_at_fpr():
    pi = 1 / (1 + RATIO_H_PER_F)
    out = {}
    for d in DS:
        tpr = T3["CDEF"][d][1] / 100
        out[d] = dict(TPR=tpr, precision_at_FPR_0_1pct=r(precision(tpr, 0.001, pi), 4),
                      # 정밀도 0.75 (비용 3 : 1 의 손익 문턱)에 이르는 FPR, TPR 을 그대로 둔다고 할 때(TPR 은 FPR 을 낮추면 줄므로 위 끝)
                      fpr_for_precision_0_75=r(tpr * pi * (1 - 0.75) / (0.75 * (1 - pi)), 8))
        # 하루 100 만 대 가운데 고장 300 대(1절)에서 FPR 0.1% 의 경보
        out[d]["per_million_true_alarms"] = r(300 * tpr, 1)
        out[d]["per_million_false_alarms"] = r(0.001 * (1_000_000 - 300), 1)
    return out


def bars(fig):
    return {b["name"]: b["value"] for b in FIG[fig]["bars"]}


def calc5_table_vs_figures():
    f4, f5, f7 = bars("fig4"), bars("fig5"), bars("fig7")
    out = {"per_px": {k: FIG[k]["per_px"] for k in ("fig4", "fig5", "fig7")}}
    for d in DS:
        t = T3["CDEF"][d][1] / 100
        row = dict(table=t, fig4_SAF=f4[f"{d}_S+A+F"], fig5_proposed=f5[f"{d}_Proposed"], fig7_prediction=f7[f"{d}_Prediction"])
        row["fig_minus_table_points"] = [r(100 * (row[k] - t), 2) for k in ("fig4_SAF", "fig5_proposed", "fig7_prediction")]
        row["fig_minus_table_pixels_fig4"] = r((row["fig4_SAF"] - t) / FIG["fig4"]["per_px"], 1)
        out[d] = row
    avg = {}
    for s in ("S", "S+A", "S+A+F"):
        avg[s] = r(100 * sum(f4[f"{d}_{s}"] for d in DS) / 3, 2)
    out["fig4_means_pct"] = avg
    out["table3_CDEF_mean_pct"] = r(sum(T3["CDEF"][d][1] for d in DS) / 3, 2)
    out["text_means_pct"] = TEXT_FIG4_AVG
    return out


def calc6_fig4_S_vs_RF():
    f4 = bars("fig4")
    out = {}
    for d in DS:
        rf = T3["RF"][d][1] / 100
        out[d] = dict(fig4_S=f4[f"{d}_S"], table3_RF=rf, diff_points=r(100 * (f4[f"{d}_S"] - rf), 2),
                      diff_pixels=r((f4[f"{d}_S"] - rf) / FIG["fig4"]["per_px"], 1))
    out["RF_table_mean_pct"] = r(sum(T3["RF"][d][1] for d in DS) / 3, 2)
    return out


def calc7_fig4_steps():
    f4 = bars("fig4")
    out = {}
    for d in DS:
        out[d] = dict(add_A=r(100 * (f4[f"{d}_S+A"] - f4[f"{d}_S"]), 1),
                      add_F_fig=r(100 * (f4[f"{d}_S+A+F"] - f4[f"{d}_S+A"]), 1),
                      add_F_with_table=r(T3["CDEF"][d][1] - 100 * f4[f"{d}_S+A"], 1))
    return out


def calc8_fig5():
    f4, f5 = bars("fig4"), bars("fig5")
    out = {}
    for d in DS:
        out[d] = {k: r(100 * f5[f"{d}_{k}"], 1) for k in ("Proposed", "ChiSquare", "MutualInfo", "RandomForest")}
        out[d]["fig4_S"] = r(100 * f4[f"{d}_S"], 1)
        out[d]["fig4_S+A"] = r(100 * f4[f"{d}_S+A"], 1)
    return out


def calc9_cv_vs_online():
    f7 = bars("fig7")
    out = {}
    for d in DS:
        cv, on = f7[f"{d}_CrossValidation"], f7[f"{d}_Prediction"]
        out[d] = dict(cv=r(cv, 3), online=r(on, 3), ratio=r(cv / on, 2), gap_points=r(100 * (cv - on), 1))
    out["text_D1_cv"] = TEXT_CV_D1
    return out


def calc10_roc_same_curve():
    out = {}
    for i, d in enumerate(DS):
        a, b = FIG[f"fig3{'abc'[i]}"]["reads"], FIG[f"fig6{'abc'[i]}"]["reads"]
        diffs = [abs(a[k]["tpr_top"] - b[k]["tpr_top"]) for k in a if a[k] and b[k] and float(k) >= 0.005]
        out[d] = dict(max_abs_tpr_diff_fpr_ge_0_005=r(max(diffs), 4),
                      fig3_CDEF_auc=LEGEND_AUC["fig3"][d]["CDEF"], fig6_ranking_auc=LEGEND_AUC["fig6"][d]["Ranking"],
                      tpr_at_fpr_0_002_column=[a["0.002"]["tpr_bottom"], a["0.002"]["tpr_top"]],
                      tpr_at_fpr_0_01=a["0.01"]["tpr_top"])
    out["text_auc_d2"] = TEXT_AUC_D2
    return out


def calc11_fig2():
    a = FIG["fig2a"]["series"]
    b = FIG["fig2b"]["series"]
    out = {}
    for s in ("F_train", "F_test"):
        v = a[s]
        out[f"fig2a_{s}_x21_x28"] = [v[21], v[28]]
        out[f"fig2a_{s}_ratio_last7"] = r(v[28] / v[21], 2)
    mean = lambda xs: sum(xs) / len(xs)
    out["fig2b_F_minus_G_train"] = r(mean(b["F_train"]) - mean(b["G_train"]), 3)
    out["fig2b_F_minus_G_test"] = r(mean(b["F_test"]) - mean(b["G_test"]), 3)
    allv = [x for s in b.values() for x in s]
    out["fig2b_span"] = r(max(allv) - min(allv), 3)
    out["fig2b_G_test_first5_last5"] = [r(mean(b["G_test"][:5]), 3), r(mean(b["G_test"][-5:]), 3)]
    out["fig2b_y_per_px"] = FIG["fig2b"]["y_per_px"]
    return out


def calc12_method_counts():
    w = 3
    return dict(sigma_elements=w + 1, sigma_divisor=w, bin_elements=w,
                features=N_FEATURES, stop_at=r(N_FEATURES * THETA, 1),
                max_trainings_algorithm1=2 * N_FEATURES)


def calc13_text_numbers():
    month_min = 30 * 24 * 60
    allowed_min = month_min * (1 - 0.99999)
    p0, p1, txt = PONEMON
    return dict(allowed_downtime_seconds_30d=r(allowed_min * 60, 2),
                allowed_downtime_seconds_31d=r(31 * 24 * 60 * 1e-5 * 60, 2),
                saved_over_allowance_vm_months=round(DOWNTIME_SAVED_MIN / allowed_min),
                ponemon_change_pct=r(100 * (p1 - p0) / p0, 1), ponemon_text_pct=txt)


# ---------------------------------------------------------------- 그림

def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def write(name, out):
    out.append("</svg>")
    (HERE / name).write_text("\n".join(out) + "\n", encoding="utf-8")


COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad"]


def fig01(c2):
    """방법마다 시험 비용 대 「아무것도 고르지 않음」 비용(로그 축)."""
    W, H = 900, 480
    L, R, T, B = 90, 860, 90, 390
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">표 3 · 4 의 비용을 「한 대도 고장이라 하지 않는다」 의 비용과 맞대면</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 2. 비용 = 3 x 거짓 양성 + 1 x 놓친 고장(원문 4.3.1절). 한 대도 고르지 않으면 비용 = 고장 디스크 수</text>')
    out.append('<text x="20" y="64" fill="#555">고장 수는 표 4 Random Guess 비용으로 건강 수를 거꾸로 세고 4.1절의 「10,000 : 3」 으로 나눈 값(가정). 세로축은 로그</text>')
    lo, hi = 100, 20000

    def Y(v):
        return B - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (B - T)
    for v in (100, 200, 500, 1000, 2000, 5000, 10000, 20000):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:,}</text>')
    out.append(f'<text x="24" y="{(T + B) / 2:.0f}" transform="rotate(-90 24 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">시험 비용</text>')
    methods = [("CDEF", "CDEF (비용 순위)"), ("RF", "Random Forest"), ("SVM", "SVM"), ("Weighted", "무게 준 분류"), ("SMOTE", "분류 + SMOTE")]
    gw = (R - L) / 3
    bw = gw / 7.5
    for i, d in enumerate(DS):
        x0 = L + i * gw + gw * 0.1
        row = c2[d]
        for j, (m, _) in enumerate(methods):
            v = row[f"{m}_cost"]
            x = x0 + j * (bw + 4)
            out.append(f'<rect x="{x:.1f}" y="{Y(v):.1f}" width="{bw:.1f}" height="{B - Y(v):.1f}" fill="{COLS[j]}"/>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{Y(v) - 4:.1f}" text-anchor="middle" font-size="10" fill="#222">{v:,}</text>')
        nf = row["cost_flag_nothing"]
        xa, xb = x0 - 6, x0 + 5 * (bw + 4) + 2
        out.append(f'<line x1="{xa:.1f}" y1="{Y(nf):.1f}" x2="{xb:.1f}" y2="{Y(nf):.1f}" stroke="#111" stroke-width="2" stroke-dasharray="6 3"/>')
        out.append(f'<text x="{xb + 4:.1f}" y="{Y(nf) + 4:.1f}" font-size="11" fill="#111">{nf:.0f}</text>')
        out.append(f'<text x="{L + i * gw + gw / 2:.1f}" y="{B + 20}" text-anchor="middle" fill="#333">Dataset {i + 1} (건강 {row["N_healthy"]:,} 대로 셈)</text>')
    lx = 60
    for j, (_, lab) in enumerate(methods):
        out.append(f'<rect x="{lx}" y="{H - 52}" width="12" height="12" fill="{COLS[j]}"/>')
        out.append(f'<text x="{lx + 18}" y="{H - 42}" fill="#222">{lab}</text>')
        lx += 150
    out.append(f'<line x1="60" y1="{H - 20}" x2="90" y2="{H - 20}" stroke="#111" stroke-width="2" stroke-dasharray="6 3"/>')
    out.append(f'<text x="98" y="{H - 16}" fill="#222">점선 = 한 대도 고장이라 하지 않을 때의 비용(고장 디스크 수 추정)</text>')
    write("fig01_cost_vs_flag_nothing.svg", out)


def fig02(c5, c6):
    """표 3 의 TPR 대 그림 4 · 5 · 7 에서 읽은 막대."""
    W, H = 900, 450
    L, R, T, B = 80, 860, 80, 360
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">같은 CDEF 의 FPR 0.1% TPR: 표 3 의 숫자와 그림 4 · 5 · 7 의 막대</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 5 · 6. 막대는 픽셀로 읽은 값(픽셀 하나가 0.0015 ~ 0.0029). 회색 막대 = 그림 4 의 S, 검은 테두리 = 표 3 의 Random Forest</text>')

    def Y(v):
        return B - v / 0.5 * (B - T)
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.1f}</text>')
    out.append(f'<text x="24" y="{(T + B) / 2:.0f}" transform="rotate(-90 24 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">TPR (FPR 0.1%)</text>')
    keys = [("table", "표 3 CDEF", COLS[0]), ("fig4_SAF", "그림 4 S+A+F", COLS[1]),
            ("fig5_proposed", "그림 5 Proposed", COLS[2]), ("fig7_prediction", "그림 7 Prediction", COLS[3])]
    gw = (R - L) / 3
    bw = gw / 8
    for i, d in enumerate(DS):
        x0 = L + i * gw + gw * 0.08
        # 그림 4 의 S 와 표 3 RF
        s = c6[d]["fig4_S"]
        rf = c6[d]["table3_RF"]
        out.append(f'<rect x="{x0:.1f}" y="{Y(s):.1f}" width="{bw:.1f}" height="{B - Y(s):.1f}" fill="#bdbdbd"/>')
        out.append(f'<rect x="{x0 + bw + 2:.1f}" y="{Y(rf):.1f}" width="{bw:.1f}" height="{B - Y(rf):.1f}" fill="#ffffff" stroke="#111" stroke-width="1.5"/>')
        out.append(f'<text x="{x0 + bw + 1:.1f}" y="{Y(max(s, rf)) - 5:.1f}" text-anchor="middle" font-size="10" fill="#222">{s:.3f} / {rf:.3f}</text>')
        for j, (k, _, col) in enumerate(keys):
            v = c5[d][k]
            x = x0 + 2 * (bw + 2) + 14 + j * (bw + 2)
            out.append(f'<rect x="{x:.1f}" y="{Y(v):.1f}" width="{bw:.1f}" height="{B - Y(v):.1f}" fill="{col}"/>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{Y(v) - 4:.1f}" text-anchor="middle" font-size="10" fill="#222">{v:.3f}</text>')
        out.append(f'<text x="{L + i * gw + gw / 2:.1f}" y="{B + 20}" text-anchor="middle" fill="#333">Dataset {i + 1}</text>')
    lx = 40
    for _, lab, col in [("", "그림 4 S", "#bdbdbd")] + [(None, k[1], k[2]) for k in keys]:
        out.append(f'<rect x="{lx}" y="{H - 52}" width="12" height="12" fill="{col}"/>')
        out.append(f'<text x="{lx + 18}" y="{H - 42}" fill="#222">{lab}</text>')
        lx += 150
    out.append(f'<rect x="40" y="{H - 30}" width="12" height="12" fill="#ffffff" stroke="#111"/>')
    out.append(f'<text x="58" y="{H - 20}" fill="#222">표 3 Random Forest (SMART 만)</text>')
    write("fig02_table_vs_figure_tpr.svg", out)


def fig03(c4, c3):
    """사전 몫 0.03% 에서 FPR 에 따른 정밀도(TPR 을 표 3 값에 묶은 위 끝)."""
    W, H = 900, 460
    L, R, T, B = 80, 860, 80, 380
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">고장 몫 0.03% 에서 FPR 을 낮추면 정밀도는 어디까지 오르나</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 3 · 4. TPR 을 표 3 의 값에 묶은 위 끝(실제로는 FPR 을 낮추면 TPR 도 준다). 가로축은 로그</text>')
    lo, hi = 1e-5, 1e-2
    pi = c3["prior_faulty"]

    def X(f):
        return L + (math.log10(f) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (R - L)

    def Y(p):
        return B - p * (B - T)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.2f}</text>')
    for f, lab in ((1e-5, "0.001%"), (1e-4, "0.01%"), (1e-3, "0.1%"), (1e-2, "1%")):
        out.append(f'<line x1="{X(f):.1f}" y1="{T}" x2="{X(f):.1f}" y2="{B}" stroke="#ececec"/>')
        out.append(f'<text x="{X(f):.1f}" y="{B + 18}" text-anchor="middle" fill="#555">{lab}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 38}" text-anchor="middle" fill="#555">FPR (건강한 디스크 가운데 고장이라 한 몫)</text>')
    out.append(f'<text x="24" y="{(T + B) / 2:.0f}" transform="rotate(-90 24 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">정밀도</text>')
    out.append(f'<line x1="{L}" y1="{Y(0.75):.1f}" x2="{R}" y2="{Y(0.75):.1f}" stroke="#111" stroke-dasharray="6 3"/>')
    out.append(f'<text x="{R - 4}" y="{Y(0.75) - 6:.1f}" text-anchor="end" fill="#111">비용 3 : 1 의 손익 문턱 0.75</text>')
    out.append(f'<line x1="{X(1e-3):.1f}" y1="{T}" x2="{X(1e-3):.1f}" y2="{B}" stroke="#888" stroke-dasharray="3 3"/>')
    for j, d in enumerate(DS):
        tpr = c4[d]["TPR"]
        pts = []
        n = 120
        for i in range(n + 1):
            f = 10 ** (math.log10(lo) + i / n * (math.log10(hi) - math.log10(lo)))
            pts.append(f"{X(f):.1f},{Y(precision(tpr, f, pi)):.1f}")
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{COLS[j]}" stroke-width="2"/>')
        p = c4[d]["precision_at_FPR_0_1pct"]
        out.append(f'<circle cx="{X(1e-3):.1f}" cy="{Y(p):.1f}" r="4.5" fill="{COLS[j]}" stroke="#fff" stroke-width="2"/>')
        f75 = c4[d]["fpr_for_precision_0_75"]
        out.append(f'<circle cx="{X(f75):.1f}" cy="{Y(0.75):.1f}" r="4.5" fill="{COLS[j]}" stroke="#fff" stroke-width="2"/>')
        out.append(f'<text x="{L + 12:.1f}" y="{Y(0.16) + 16 * j:.1f}" fill="{COLS[j]}" font-size="11">D{j + 1}: FPR 0.1% 에서 정밀도 {p:.3f}, 정밀도 0.75 는 FPR {100 * f75:.4f}% 에서</text>')
    lx = 100
    for j, d in enumerate(DS):
        out.append(f'<rect x="{lx}" y="{H - 30}" width="12" height="12" fill="{COLS[j]}"/>')
        out.append(f'<text x="{lx + 18}" y="{H - 20}" fill="#222">Dataset {j + 1} (TPR {c4[d]["TPR"]:.4f})</text>')
        lx += 230
    write("fig03_precision_vs_fpr.svg", out)


def fig04(c9):
    W, H = 760, 420
    L, R, T, B = 80, 720, 80, 340
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">그림 7: 무작위로 나눈 시험(교차 검증)과 시간으로 나눈 시험</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 9. 막대는 픽셀로 읽은 값(픽셀 하나가 0.0029), 괄호 안 숫자는 교차 검증 / 시간 분할 배수</text>')

    def Y(v):
        return B - v * (B - T)
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.1f}</text>')
    out.append(f'<text x="24" y="{(T + B) / 2:.0f}" transform="rotate(-90 24 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">TPR (FPR 0.1%)</text>')
    gw = (R - L) / 3
    bw = gw / 4
    for i, d in enumerate(DS):
        x0 = L + i * gw + gw * 0.2
        for j, k in enumerate(("cv", "online")):
            v = c9[d][k]
            x = x0 + j * (bw + 8)
            out.append(f'<rect x="{x:.1f}" y="{Y(v):.1f}" width="{bw:.1f}" height="{B - Y(v):.1f}" fill="{COLS[j]}"/>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{Y(v) - 4:.1f}" text-anchor="middle" font-size="11" fill="#222">{v:.3f}</text>')
        out.append(f'<text x="{L + i * gw + gw / 2:.1f}" y="{B + 20}" text-anchor="middle" fill="#333">Dataset {i + 1} ({c9[d]["ratio"]:.2f} 배)</text>')
    lx = 120
    for j, lab in enumerate(("교차 검증 (무작위 분할)", "시간 분할 (원문 「Prediction」)")):
        out.append(f'<rect x="{lx}" y="{H - 30}" width="12" height="12" fill="{COLS[j]}"/>')
        out.append(f'<text x="{lx + 18}" y="{H - 20}" fill="#222">{lab}</text>')
        lx += 260
    write("fig04_cv_vs_online.svg", out)


def main():
    checks = {
        "calc1_reduction": calc1_reduction(),
        "calc2_test_size_and_null_cost": calc2_test_size_and_null_cost(),
        "calc3_cost_threshold": calc3_cost_threshold(),
        "calc4_precision_at_fpr": calc4_precision_at_fpr(),
        "calc5_table_vs_figures": calc5_table_vs_figures(),
        "calc6_fig4_S_vs_RF": calc6_fig4_S_vs_RF(),
        "calc7_fig4_steps": calc7_fig4_steps(),
        "calc8_fig5": calc8_fig5(),
        "calc9_cv_vs_online": calc9_cv_vs_online(),
        "calc10_roc_same_curve": calc10_roc_same_curve(),
        "calc11_fig2": calc11_fig2(),
        "calc12_method_counts": calc12_method_counts(),
        "calc13_text_numbers": calc13_text_numbers(),
    }
    (HERE / "checks_xu.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    fig01(checks["calc2_test_size_and_null_cost"])
    fig02(checks["calc5_table_vs_figures"], checks["calc6_fig4_S_vs_RF"])
    fig03(checks["calc4_precision_at_fpr"], checks["calc3_cost_threshold"])
    fig04(checks["calc9_cv_vs_online"])
    print(json.dumps(checks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
