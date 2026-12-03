"""Lu 외 (FAST 2020) 노트의 책상 확인 셈 1 ~ 14 와 내 그림 넷.

표준 라이브러리만 쓴다. python make_figures.py 로 셈을 찍고 checks_lu.json 과 그림 넷을 쓴다.
- 그림 8 · 13 과 표 5 · 6 · 8 은 원문 PDF 의 글자 층에서 옮겼다(아래 상수).
- 그림 9 · 11 의 숫자는 그림 이미지 안 글자를 300 dpi 로 띄워 눈으로 옮겼다.
- 그림 7(b) · 10 · 12 의 값은 read_figures.py 가 쓴 figures_lu.json 을 읽는다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_lu.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- 원문 숫자

MODELS = ("Bayes", "RF", "GBDT", "LSTM", "CNN-LSTM")
GROUPS = ("S", "SL", "P", "PL", "SP", "SPL")
# 그림 8: 무리마다 {모형: (정밀도, 재현율, F, MCC)}, 마지막 열 Mean 은 따로
F8 = {
    "SPL": {"Bayes": (.38, .39, .36, .32), "RF": (.66, .94, .77, .77), "GBDT": (.67, .89, .76, .76),
            "LSTM": (.65, .89, .74, .74), "CNN-LSTM": (.95, .95, .95, .95)},
    "SL": {"Bayes": (.53, .16, .25, .20), "RF": (.61, .61, .61, .58), "GBDT": (.57, .64, .61, .57),
           "LSTM": (.58, .43, .49, .42), "CNN-LSTM": (.72, .57, .63, .60)},
    "SP": {"Bayes": (.41, .39, .40, .35), "RF": (.72, .99, .82, .83), "GBDT": (.60, .92, .71, .72),
           "LSTM": (.66, .91, .74, .75), "CNN-LSTM": (.82, .90, .85, .85)},
    "PL": {"Bayes": (.26, .29, .26, .22), "RF": (.77, .99, .86, .86), "GBDT": (.93, .96, .94, .94),
           "LSTM": (.77, .63, .67, .66), "CNN-LSTM": (.93, .94, .93, .93)},
    "S": {"Bayes": (.38, .12, .19, .11), "RF": (.61, .48, .54, .50), "GBDT": (.52, .58, .55, .51),
          "LSTM": (.54, .40, .46, .39), "CNN-LSTM": (.57, .58, .58, .54)},
    "P": {"Bayes": (.26, .30, .26, .22), "RF": (.76, .99, .86, .86), "GBDT": (.94, .96, .95, .94),
          "LSTM": (.68, .74, .69, .67), "CNN-LSTM": (.87, .89, .87, .87)},
}
F8_MEAN = {"SPL": (.66, .81, .72, .71), "SL": (.60, .48, .52, .48), "SP": (.64, .82, .71, .70),
           "PL": (.73, .76, .74, .72), "S": (.52, .43, .46, .41), "P": (.70, .78, .73, .71)}
# 그림 9: 무리마다 {모형: (FPR %, FNR %)}. S · SL · SPL 셋만 있다
F9 = {
    "S": {"CNN-LSTM": (3.9, 41.7), "LSTM": (6.0, 60.0), "GBDT": (4.6, 41.7), "RF": (3.3, 52.2), "Bayes": (5.6, 87.6)},
    "SL": {"CNN-LSTM": (2.4, 43.5), "LSTM": (5.5, 57.1), "GBDT": (4.1, 36.1), "RF": (3.4, 38.9), "Bayes": (3.8, 84.0)},
    "SPL": {"CNN-LSTM": (0.5, 5.1), "LSTM": (2.9, 11.9), "GBDT": (2.7, 10.0), "RF": (2.9, 5.3), "Bayes": (5.5, 62.1)},
}
# 표 8: 보지 않은 Site A (정밀도, 재현율, F, MCC)
T8 = {"Bayes": (.35, .37, .36, .31), "RF": (.66, .94, .78, .78), "GBDT": (.65, .89, .75, .74),
      "LSTM": (.66, .88, .75, .74), "CNN-LSTM": (.93, .94, .94, .93)}
# 그림 13: CNN-LSTM, SPL 무리. (정밀도, 재현율, F, MCC)
F13 = {"with_JIC": (.95, .95, .95, .95), "without_JIC": (.90, .98, .94, .93)}
# 그림 11: 창(일)마다 몫(%). (a) 거짓 양성, (b) 놓친 고장
F11 = {"FP": {"1-20": 8, "21-40": 29, "41-60": 39, "61-67": 24},
       "FN": {"1-20": 69, "21-40": 19, "41-60": 11, "61-67": 1}}
WIN_DAYS = {"1-20": 20, "21-40": 20, "41-60": 20, "61-67": 7}
# 표 5 (SMART) · 표 6 (성능): ID -> (문턱, J, 고장 아래 %, 고장 위 %, 건강 아래 %, 건강 위 %)
T5 = {"9R": (.58, .21, 42, 58, 21, 79), "9N": (.54, .19, 52, 48, 72, 28), "3R": (.72, .18, 80, 20, 98, 2),
      "5R": (.49, .18, 18, 82, 0, 100), "194N": (.50, .18, 45, 55, 27, 73), "194R": (.50, .15, 96, 4, 81, 19),
      "1R": (.38, .14, 28, 72, 14, 86), "12N": (.04, .14, 65, 35, 79, 21), "4N": (.01, .13, 64, 36, 77, 23),
      "5N": (.01, .13, 87, 13, 100, 0), "3N": (.59, .13, 77, 23, 90, 10)}
T6 = {"2": (.13, .45, 100, 0, 55, 45), "3": (.11, .44, 2, 98, 46, 54), "7": (.10, .40, 8, 92, 48, 52),
      "11": (.16, .40, 8, 92, 49, 51), "6": (.15, .38, 12, 88, 50, 50), "9": (.12, .31, 25, 75, 56, 44),
      "8": (.10, .30, 27, 73, 56, 44)}
T1_IDS = (1, 3, 4, 5, 7, 9, 10, 12, 192, 193, 194, 197, 198, 199)   # 표 1 의 SMART 14 개
FIG4 = dict(TP=42.11, FN=57.89, FP=21.30, TN=78.70, t=0.58)
T7_COUNTS = dict(smart=28, disk_perf=12, server_perf=18, location=1)
TEXT = dict(disks=380000, days=70, device_hours_text=2.6e6, sites=64, racks_text=10000, racks_t4=10440,
            rooms=199, servers=120000, afr=0.0136, all_disks=2000000, server_metrics=154, server_categories=54,
            mcc_15day=0.89, loc_gain_text_pct=10, port_drop_text_pct=15, horizon=10)


def r(x, n=3):
    return round(x, n)


def f1(p, rc):
    return 2 * p * rc / (p + rc) if p + rc else 0.0


def mcc_from(p, rc, k):
    """양성 1, 음성 k 로 놓고 정밀도 p · 재현율 rc 에서 MCC."""
    tp, fn = rc, 1 - rc
    fp = rc * (1 - p) / p
    tn = k - fp
    if tn <= 0:
        return float("nan")
    return (tp * tn - fp * fn) / math.sqrt((tp + fn) * (tp + fp) * (tn + fp) * (tn + fn))


# ---------------------------------------------------------------- 셈

def calc1_f_and_mean():
    """F = 2PR/(P+R) 을 다시 세고, Mean 열이 다섯 모형의 평균인지 본다."""
    rows, off = [], []
    for g in GROUPS:
        for m in MODELS:
            p, rc, f, mc = F8[g][m]
            fr = f1(p, rc)
            # 정밀도 · 재현율 반올림 폭(±0.005) 안에서 F 가 갈 수 있는 범위, 거기에 F 자신의 반올림 폭 ±0.005
            fs = [f1(p + a, rc + b) for a in (-0.005, 0.005) for b in (-0.005, 0.005)]
            fmin, fmax = min(fs) - 0.005, max(fs) + 0.005
            rows.append((g, m, f, r(fr, 4)))
            if not (fmin <= f <= fmax):
                off.append(dict(group=g, model=m, F_fig=f, F_from_PR=r(fr, 4), gap=r(fr - f, 4),
                                side="F_fig 가 작다" if f < fmin else "F_fig 가 크다"))
    mean_off = []
    for g in GROUPS:
        for k, name in enumerate(("P", "R", "F", "MCC")):
            mv = sum(F8[g][m][k] for m in MODELS) / 5
            if abs(mv - F8_MEAN[g][k]) > 0.0051:
                mean_off.append(dict(group=g, metric=name, mean_of_five=r(mv, 3), fig=F8_MEAN[g][k]))
    t8 = {m: dict(F_table=v[2], F_from_PR=r(f1(v[0], v[1]), 4)) for m, v in T8.items()}
    f13 = {k: dict(F_fig=v[2], F_from_PR=r(f1(v[0], v[1]), 4)) for k, v in F13.items()}
    return dict(cells=len(rows), F_mismatch_over_rounding=off, n_mismatch=len(off),
                n_fig_smaller=sum(1 for o in off if o["gap"] > 0), mean_mismatch=mean_off, table8=t8, fig13=f13)


def calc2_best_group():
    """모형마다 MCC 가 가장 큰 무리. 관찰 1 「SPL 이 모든 모형에서 가장 낫다」 를 맞댄다."""
    out = {}
    for m in MODELS:
        mccs = {g: F8[g][m][3] for g in GROUPS}
        best = max(mccs.values())
        out[m] = dict(mcc_by_group=mccs, best_groups=[g for g, v in mccs.items() if v == best],
                      SPL=mccs["SPL"], SPL_minus_best=r(mccs["SPL"] - best, 2),
                      SPL_rank=1 + sum(v > mccs["SPL"] for v in mccs.values()))
    out["Mean"] = dict(mcc_by_group={g: F8_MEAN[g][3] for g in GROUPS})
    return out


def calc3_location_effect():
    """자리 표지를 더한 몫: S -> SL, P -> PL, SP -> SPL. 절대 차(MCC 점)와 상대 몫(%)."""
    pairs = (("S", "SL"), ("P", "PL"), ("SP", "SPL"))
    out = {}
    for m in MODELS + ("Mean",):
        row = {}
        for a, b in pairs:
            va = F8_MEAN[a][3] if m == "Mean" else F8[a][m][3]
            vb = F8_MEAN[b][3] if m == "Mean" else F8[b][m][3]
            row[f"{a}->{b}"] = dict(abs=r(vb - va, 2), rel_pct=r(100 * (vb - va) / va, 1))
        out[m] = row
    return out


def calc4_fnr_vs_recall():
    """그림 9 의 FNR 과 그림 8 의 재현율: 1 - FNR 을 소수 둘째 자리로 반올림하면 같아야 한다."""
    out, off = {}, []
    for g in F9:
        for m in MODELS:
            fnr = F9[g][m][1] / 100
            rec = F8[g][m][1]
            ok = abs((1 - fnr) - rec) <= 0.005 + 1e-9
            out[f"{g}/{m}"] = dict(one_minus_FNR=r(1 - fnr, 3), recall_fig8=rec, same_after_rounding=ok)
            if not ok:
                off.append(f"{g}/{m}")
    return dict(cells=out, mismatched=off)


def ratio_k(p, rc, fpr):
    """시험 집합의 건강 : 고장 = FP / (FPR x 양성) = 재현율 (1 - 정밀도) / (정밀도 x FPR)."""
    return rc * (1 - p) / (p * fpr)


def calc5_test_ratio():
    """그림 8 의 정밀도 · 재현율과 그림 9 의 FPR 로 시험 집합의 건강 / 고장 비를 거꾸로 센다.
    반올림 폭: 정밀도 ±0.005, 재현율은 그림 9 의 FNR(소수 첫째 자리 %)에서, FPR ±0.05%점."""
    out = {}
    for g in F9:
        for m in MODELS:
            p = F8[g][m][0]
            fpr, fnr = F9[g][m][0] / 100, F9[g][m][1] / 100
            rc = 1 - fnr
            mid = ratio_k(p, rc, fpr)
            lo = ratio_k(p + 0.005, rc - 0.0005, fpr + 0.0005)
            hi = ratio_k(p - 0.005, rc + 0.0005, max(fpr - 0.0005, 1e-9))
            out[f"{g}/{m}"] = dict(k_mid=r(mid, 2), k_lo=r(lo, 2), k_hi=r(hi, 2))
    mids = [v["k_mid"] for v in out.values()]
    los = [v["k_lo"] for v in out.values()]
    his = [v["k_hi"] for v in out.values()]
    srt = sorted(mids)
    return dict(cells=out, median_k_mid=srt[len(srt) // 2], min_k_mid=min(mids), max_k_mid=max(mids),
                max_k_lo=max(los), min_k_hi=min(his))


def solve_k_from_mcc(p, rc, target):
    """MCC(p, rc, k) = target 인 k 를 이분법으로 찾는다. MCC 는 k 를 따라 오르다 sqrt(p rc) 로 다가간다."""
    lo = rc * (1 - p) / p + 1e-6
    hi = 1e7
    if mcc_from(p, rc, hi) < target:
        return None
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if mcc_from(p, rc, mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def calc6_k_from_mcc():
    """FPR 없이 그림 8 의 정밀도 · 재현율 · MCC 만으로 건강 / 고장 비를 센다(그림 8 의 여섯 무리 모두).
    MCC 가 sqrt(정밀도 x 재현율) 보다 작을수록 비가 작다. 반올림 폭 안에서 가장 작은 비와 가장 큰 비를 함께 적는다."""
    out = {}
    for g in GROUPS:
        for m in MODELS:
            p, rc, _, mc = F8[g][m]
            mid = solve_k_from_mcc(p, rc, mc)
            lo = solve_k_from_mcc(p - 0.005, rc - 0.005, mc - 0.005)
            hi = solve_k_from_mcc(p + 0.005, rc + 0.005, mc + 0.005)
            out[f"{g}/{m}"] = dict(sqrt_PR=r(math.sqrt(p * rc), 3), MCC=mc,
                                   k_mid=None if mid is None else r(mid, 2),
                                   k_lo=None if lo is None else r(lo, 2),
                                   k_hi=None if hi is None else r(hi, 1))
    return out


def calc7_population():
    """자료의 실제 건강 / 고장 비를 원문 숫자로 어림한다(원문은 고장 디스크 수를 적지 않는다)."""
    p_fail = TEXT["afr"] * TEXT["days"] / 365
    n_fail = TEXT["disks"] * p_fail
    k_disk = (1 - p_fail) / p_fail
    # 디스크 하루를 표본 하나로 볼 때: 고장 디스크마다 지평 10 일이 양성
    pos_days = n_fail * TEXT["horizon"]
    all_days = TEXT["disks"] * TEXT["days"]
    k_day = (all_days - pos_days) / pos_days
    return dict(p_fail_in_window=r(p_fail, 5), expected_failed_disks=round(n_fail), k_disk=r(k_disk, 1),
                failed_per_site=r(n_fail / TEXT["sites"], 1), failed_per_rack=r(n_fail / TEXT["racks_t4"], 3),
                k_disk_day=r(k_day, 1))


def calc8_precision_at_population(c7):
    """그림 9 의 FPR 과 재현율을 그대로 두고 건강 / 고장 비만 어림한 실제 비로 바꾼 정밀도와 MCC."""
    k = c7["k_disk"]
    out = {}
    for g in F9:
        for m in MODELS:
            fpr, fnr = F9[g][m][0] / 100, F9[g][m][1] / 100
            rc = 1 - fnr
            prec = rc / (rc + fpr * k)
            prec_hi = rc / (rc + max(fpr - 0.0005, 0) * k)
            p_at = prec
            out[f"{g}/{m}"] = dict(precision_fig8=F8[g][m][0], precision_at_k=r(prec, 3),
                                   precision_at_k_fpr_low_end=r(prec_hi, 3),
                                   mcc_fig8=F8[g][m][3], mcc_at_k=r(mcc_from(p_at, rc, k), 3))
    return dict(k=k, cells=out)


def calc9_jindex():
    """표 5 · 6 의 J 를 네 몫으로 다시 세고, 고장이 문턱 아래 · 위 어느 쪽인지 가린다. 그림 4 도."""
    def one(t, j, fa, fb, ha, hb):
        j_below = (fa + hb) / 100 - 1   # 고장을 문턱 아래로 부를 때
        j_above = (fb + ha) / 100 - 1   # 고장을 문턱 위로 부를 때
        side = "below" if abs(j_below - j) <= abs(j_above - j) else "above"
        jj = j_below if side == "below" else j_above
        return dict(J_table=j, J_recomputed=r(jj, 2), failed_side=side, gap=r(jj - j, 2))
    t5 = {k: one(*v) for k, v in T5.items()}
    t6 = {k: one(*v) for k, v in T6.items()}
    ids_in_t5 = sorted({int(k[:-1]) for k in T5})
    missing = [i for i in T1_IDS if i not in ids_in_t5]
    fig4 = r((FIG4["TP"] + FIG4["TN"]) / 100 - 1, 4)
    smart_perf = dict(smart_TPR=[(v[2] if one(*v)["failed_side"] == "below" else v[3]) for v in T5.values()],
                      smart_TNR=[(v[5] if one(*v)["failed_side"] == "below" else v[4]) for v in T5.values()],
                      perf_TPR=[(v[2] if one(*v)["failed_side"] == "below" else v[3]) for v in T6.values()],
                      perf_TNR=[(v[5] if one(*v)["failed_side"] == "below" else v[4]) for v in T6.values()])
    return dict(table5=t5, table6=t6, smart_ids_with_row=ids_in_t5, smart_ids_without_row=missing,
                table7=T7_COUNTS, smart_28_equals_14x2=T7_COUNTS["smart"] == 2 * len(T1_IDS),
                total_inputs=sum(T7_COUNTS.values()), fig4_J=fig4,
                tpr_tnr_ranges={k: [min(v), max(v)] for k, v in smart_perf.items()})


def calc10_fig12():
    """그림 12 를 벡터로 읽은 값: 10 일 자리를 그림 8 의 SPL MCC 와 맞대고, 지평을 따라 떨어진 폭을 센다."""
    lines = FIG["fig12"]["lines"]
    out = {}
    for m in MODELS:
        pts = {round(p["day"]): p["mcc"] for p in lines[m]}
        out[m] = dict(read=pts, fig8_SPL=F8["SPL"][m][3], gap_at_10=r(pts[10] - F8["SPL"][m][3], 3),
                      drop_10_to_15=r(pts[15] - pts[10], 3), rel_10_to_15_pct=r(100 * (pts[15] - pts[10]) / pts[10], 1),
                      drop_2_to_15=r(pts[15] - pts[2], 3), rel_2_to_15_pct=r(100 * (pts[15] - pts[2]) / pts[2], 1))
    return dict(mcc_per_pt=r(0.1 / FIG["fig12"]["axis"]["pt_per_0_1_mcc"], 4), models=out,
                text_15day=TEXT["mcc_15day"])


def calc11_site_a():
    """표 8(보지 않은 Site A) 과 그림 8 SPL(5 겹 교차 검증) 의 차."""
    out = {}
    for m in MODELS:
        out[m] = {name: r(T8[m][k] - F8["SPL"][m][k], 2) for k, name in enumerate(("P", "R", "F", "MCC"))}
        out[m]["MCC_rel_pct"] = r(100 * (T8[m][3] - F8["SPL"][m][3]) / F8["SPL"][m][3], 1)
    worst = min(v["MCC_rel_pct"] for v in out.values())
    return dict(deltas=out, worst_MCC_rel_pct=worst, text_claim_pct=TEXT["port_drop_text_pct"])


def calc12_fig11():
    """그림 11 의 창 몫을 하루 몫으로 바꾼다(마지막 창은 7 일)."""
    out = {}
    for kind, d in F11.items():
        out[kind] = {w: dict(share=v, per_day=r(v / WIN_DAYS[w], 2)) for w, v in d.items()}
        out[kind]["sum"] = sum(d.values())
    return out


def calc13_fig10():
    """그림 10 격자: 칸 수, 파란 칸 넷의 이웃(8 칸)과 방(행)의 고장 칸 수를 주황 칸 전체와 맞댄다."""
    g = FIG["fig10"]["grid_rows"]
    nr, nc = len(g), len(g[0])

    def nb(i, j):
        c = 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if (di or dj) and 0 <= i + di < nr and 0 <= j + dj < nc and g[i + di][j + dj] in "oB":
                    c += 1
        return c
    warm = [(i, j) for i in range(nr) for j in range(nc) if g[i][j] == "o"]
    blue = [(i, j) for i in range(nr) for j in range(nc) if g[i][j] == "B"]
    warm_nb = [nb(i, j) for i, j in warm]
    room_warm = [row.count("o") for row in g]
    blue_info = [dict(room=i + 1, rack=j + 1, colored_neighbors=nb(i, j), warm_cells_in_room=room_warm[i]) for i, j in blue]
    return dict(rows=nr, cols=nc, cells=nr * nc, counts=FIG["fig10"]["counts"],
                warm_with_zero_colored_neighbors=sum(1 for v in warm_nb if v == 0), warm_total=len(warm),
                warm_mean_colored_neighbors=r(sum(warm_nb) / len(warm_nb), 2),
                room_warm_mean=r(sum(room_warm) / nr, 2), room_warm_min_max=[min(room_warm), max(room_warm)],
                blue=blue_info, share_of_racks_shown=r(nr * nc / TEXT["racks_t4"], 3),
                share_of_rooms_shown=r(nr / TEXT["rooms"], 3))


def calc14_text_numbers():
    """본문 숫자끼리 맞대기."""
    dh = TEXT["disks"] * TEXT["days"] * 24
    return dict(device_hours=dh, device_days=TEXT["disks"] * TEXT["days"],
                device_hours_over_text=r(dh / TEXT["device_hours_text"], 1),
                disks_per_server=r(TEXT["disks"] / TEXT["servers"], 2), racks_per_room=r(TEXT["racks_t4"] / TEXT["rooms"], 1),
                servers_per_rack=r(TEXT["servers"] / TEXT["racks_t4"], 1), share_of_all_disks=r(TEXT["disks"] / TEXT["all_disks"], 2),
                fig7b=FIG["fig7b"]["series"])


# ---------------------------------------------------------------- 그림

def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def write(name, out):
    out.append("</svg>")
    (HERE / name).write_text("\n".join(out) + "\n", encoding="utf-8")


GCOL = {"S": "#9aa5b1", "SL": "#5b6b7a", "P": "#f2a600", "PL": "#c46a00", "SP": "#57a5e5", "SPL": "#d62d2d"}
MCOL = {"Bayes": "#8e44ad", "RF": "#00b894", "GBDT": "#7f8c8d", "LSTM": "#1f3a93", "CNN-LSTM": "#d62d2d"}


def fig01(c2):
    """모형마다 여섯 무리의 MCC(그림 8). SPL 이 가장 높은 모형은 CNN-LSTM 하나다."""
    W, H = 900, 470
    L, R, T, B = 130, 860, 90, 400
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">그림 8 의 MCC 를 모형마다 여섯 무리로 늘어놓으면</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 2. 빨간 점 = SPL(SMART + 성능 + 자리). 원문 관찰 1 은 「SPL 이 모든 모형에서 가장 낫다」 고 적는다</text>')
    out.append('<text x="20" y="64" fill="#555">RF 와 GBDT 는 P · PL 이 SPL 보다 0.09 · 0.18 높고, Bayes 와 LSTM 은 SP 가 SPL 보다 0.03 · 0.01 높다</text>')

    def X(v):
        return L + v * (R - L)
    for v in (0, .2, .4, .6, .8, 1.0):
        out.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="#ececec"/>')
        out.append(f'<text x="{X(v):.1f}" y="{B + 18}" text-anchor="middle" fill="#555">{v:.1f}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 38}" text-anchor="middle" fill="#555">MCC (그림 8 의 표 값)</text>')
    rows = MODELS + ("Mean",)
    rh = (B - T) / len(rows)
    for i, m in enumerate(rows):
        y = T + (i + 0.5) * rh
        out.append(f'<text x="{L - 12}" y="{y + 4:.1f}" text-anchor="end" fill="#222">{m}</text>')
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{R}" y2="{y:.1f}" stroke="#f4f4f4"/>')
        vals = c2[m]["mcc_by_group"]
        lo, hi = min(vals.values()), max(vals.values())
        out.append(f'<line x1="{X(lo):.1f}" y1="{y:.1f}" x2="{X(hi):.1f}" y2="{y:.1f}" stroke="#bbb" stroke-width="2"/>')
        seen = {}
        for g in GROUPS:
            v = vals[g]
            k = seen.get(v, 0)
            seen[v] = k + 1
            dy = (k - 0.5) * 9 if k else 0
            rad = 7 if g == "SPL" else 5
            out.append(f'<circle cx="{X(v):.1f}" cy="{y + dy:.1f}" r="{rad}" fill="{GCOL[g]}" stroke="#fff" stroke-width="1"/>')
        out.append(f'<text x="{X(vals["SPL"]):.1f}" y="{y - 10:.1f}" text-anchor="middle" font-size="10" fill="{GCOL["SPL"]}">{vals["SPL"]:.2f}</text>')
        best = max(vals.values())
        if best > vals["SPL"]:
            bg = "/".join(g for g in GROUPS if vals[g] == best)
            out.append(f'<text x="{X(best):.1f}" y="{y + 20:.1f}" text-anchor="middle" font-size="10" fill="#333">{bg} {best:.2f}</text>')
    lx = 130
    for g in GROUPS:
        out.append(f'<circle cx="{lx}" cy="{H - 16}" r="5" fill="{GCOL[g]}"/>')
        out.append(f'<text x="{lx + 9}" y="{H - 12}" fill="#222">{g}</text>')
        lx += 70
    write("fig01_mcc_by_group.svg", out)


def fig02(c5, c7):
    """정밀도 · 재현율 · FPR 로 거꾸로 센 시험 집합의 건강 / 고장 비(로그 축)와 자료 전체에서 어림한 비."""
    W, H = 900, 470
    L, R, T, B = 150, 860, 90, 400
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">그림 8 · 9 의 숫자로 거꾸로 센 시험 집합의 「건강 : 고장」</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 5 · 7. 건강 / 고장 = 재현율 x (1 - 정밀도) / (정밀도 x FPR). 막대는 반올림 폭 안의 범위, 점은 가운데 값. 가로축은 로그</text>')
    out.append(f'<text x="20" y="64" fill="#555">점선 = 연간 고장률 1.36% 와 70 일로 어림한 디스크 단위 비 {c7["k_disk"]:.0f} (원문은 고장 디스크 수를 적지 않는다)</text>')
    out.append('<text x="20" y="82" fill="#555">같은 무리 안(같은 시험 집합이어야 할 자리)에서도 모형마다 비가 다르다: S 무리 3.6 ~ 11.7</text>')
    T = 104
    lo, hi = 1, 1000

    def X(v):
        v = min(max(v, lo), hi)
        return L + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (R - L)
    for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        out.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="#ececec"/>')
        out.append(f'<text x="{X(v):.1f}" y="{B + 18}" text-anchor="middle" fill="#555">{v}</text>')
    keys = [f"{g}/{m}" for g in F9 for m in MODELS]
    rh = (B - T) / len(keys)
    for i, k in enumerate(keys):
        y = T + (i + 0.5) * rh
        g, m = k.split("/")
        v = c5["cells"][k]
        out.append(f'<text x="{L - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#222">{g} · {m}</text>')
        out.append(f'<line x1="{X(v["k_lo"]):.1f}" y1="{y:.1f}" x2="{X(v["k_hi"]):.1f}" y2="{y:.1f}" stroke="{MCOL[m]}" stroke-width="3" opacity="0.45"/>')
        out.append(f'<circle cx="{X(v["k_mid"]):.1f}" cy="{y:.1f}" r="4" fill="{MCOL[m]}"/>')
        out.append(f'<text x="{X(v["k_hi"]) + 6:.1f}" y="{y + 4:.1f}" font-size="10" fill="#333">{v["k_mid"]:.1f}</text>')
    xk = X(c7["k_disk"])
    out.append(f'<line x1="{xk:.1f}" y1="{T - 6}" x2="{xk:.1f}" y2="{B}" stroke="#111" stroke-width="2" stroke-dasharray="6 3"/>')
    out.append(f'<text x="{xk - 4:.1f}" y="{T - 10}" text-anchor="end" font-size="11" fill="#111">자료 전체 어림 {c7["k_disk"]:.0f}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 38}" text-anchor="middle" fill="#555">시험 집합의 건강 디스크 수 / 고장 디스크 수</text>')
    write("fig02_test_ratio.svg", out)


def fig03(c8):
    """그림 8 의 정밀도와, FPR · 재현율을 그대로 두고 건강 / 고장 비만 자료 전체 어림으로 바꾼 정밀도."""
    W, H = 900, 470
    L, R, T, B = 150, 860, 90, 400
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">그림 9 의 FPR 을 그대로 두고 건강 : 고장 을 자료 전체 어림으로 바꾸면</text>')
    out.append(f'<text x="20" y="46" fill="#555">내 셈 8. 정밀도 = 재현율 / (재현율 + FPR x {c8["k"]:.0f}). 회색 = 그림 8 의 정밀도, 색 = 바꾼 뒤, 옅은 막대 끝 = FPR 을 반올림 아래 끝으로 둔 값</text>')
    out.append('<text x="20" y="64" fill="#555">SPL 의 CNN-LSTM 도 0.95 에서 0.33 (FPR 0.45% 로 두면 0.36) 이 된다</text>')

    def X(v):
        return L + v * (R - L)
    for v in (0, .2, .4, .6, .8, 1.0):
        out.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="#ececec"/>')
        out.append(f'<text x="{X(v):.1f}" y="{B + 18}" text-anchor="middle" fill="#555">{v:.1f}</text>')
    keys = [f"{g}/{m}" for g in F9 for m in MODELS]
    rh = (B - T) / len(keys)
    for i, k in enumerate(keys):
        y = T + (i + 0.5) * rh
        g, m = k.split("/")
        v = c8["cells"][k]
        out.append(f'<text x="{L - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#222">{g} · {m}</text>')
        out.append(f'<rect x="{L}" y="{y - 6:.1f}" width="{X(v["precision_fig8"]) - L:.1f}" height="5" fill="#c8c8c8"/>')
        out.append(f'<rect x="{L}" y="{y:.1f}" width="{X(v["precision_at_k_fpr_low_end"]) - L:.1f}" height="5" fill="{MCOL[m]}" opacity="0.3"/>')
        out.append(f'<rect x="{L}" y="{y:.1f}" width="{X(v["precision_at_k"]) - L:.1f}" height="5" fill="{MCOL[m]}"/>')
        out.append(f'<text x="{X(v["precision_fig8"]) + 5:.1f}" y="{y + 1:.1f}" font-size="10" fill="#555">{v["precision_fig8"]:.2f} -> {v["precision_at_k"]:.3f}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 38}" text-anchor="middle" fill="#555">정밀도</text>')
    write("fig03_precision_at_population.svg", out)


def fig04(c10, c11):
    """그림 12 를 벡터로 읽은 값과 표 8(Site A) 을 10 일 자리에 함께."""
    W, H = 900, 470
    L, R, T, B = 90, 620, 90, 400
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">예측 지평별 MCC (그림 12, SPL) 와 보지 않은 Site A (표 8)</text>')
    out.append(f'<text x="20" y="46" fill="#555">내 셈 10 · 11. 선 = 그림 12 의 표지를 PDF 벡터 좌표로 읽은 값(0.01 MCC = {1 / (c10["mcc_per_pt"] * 100):.2f} pt). 네모 = 표 8, 10 일 자리</text>')
    out.append('<text x="20" y="64" fill="#555">10 일 자리는 다섯 모형 모두 그림 8 SPL 과 0.005 안. 표 8 은 SPL 교차 검증보다 -0.02 ~ +0.01</text>')
    lo, hi = 0.2, 1.0

    def X(d):
        return L + (d - 2) / 13 * (R - L)

    def Y(v):
        return B - (v - lo) / (hi - lo) * (B - T)
    for v in (.2, .4, .6, .8, 1.0):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.1f}</text>')
    for d in (2, 5, 10, 15):
        out.append(f'<text x="{X(d):.1f}" y="{B + 18}" text-anchor="middle" fill="#555">{d}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 38}" text-anchor="middle" fill="#555">예측 지평(일)</text>')
    for m in MODELS:
        pts = c10["models"][m]["read"]
        ds = sorted(pts)
        path = " ".join(f"{X(d):.1f},{Y(pts[d]):.1f}" for d in ds)
        out.append(f'<polyline points="{path}" fill="none" stroke="{MCOL[m]}" stroke-width="2"/>')
        for d in ds:
            out.append(f'<circle cx="{X(d):.1f}" cy="{Y(pts[d]):.1f}" r="3.5" fill="{MCOL[m]}"/>')
        out.append(f'<text x="{X(15) + 8:.1f}" y="{Y(pts[15]) + 4:.1f}" font-size="11" fill="{MCOL[m]}">{m} {pts[15]:.3f}</text>')
        v8 = T8[m][3]
        out.append(f'<rect x="{X(10) + 8:.1f}" y="{Y(v8) - 4:.1f}" width="8" height="8" fill="none" stroke="{MCOL[m]}" stroke-width="2"/>')
    yy = T + 10
    for m in MODELS:
        d = c10["models"][m]
        out.append(f'<text x="{R + 125}" y="{yy}" font-size="11" fill="{MCOL[m]}">{m}: 10 -> 15 일 {d["rel_10_to_15_pct"]:+.1f}%</text>')
        yy += 18
    write("fig04_horizon_and_site.svg", out)


def main():
    c7 = calc7_population()
    checks = {
        "calc1_f_and_mean": calc1_f_and_mean(),
        "calc2_best_group": calc2_best_group(),
        "calc3_location_effect": calc3_location_effect(),
        "calc4_fnr_vs_recall": calc4_fnr_vs_recall(),
        "calc5_test_ratio": calc5_test_ratio(),
        "calc6_k_from_mcc": calc6_k_from_mcc(),
        "calc7_population": c7,
        "calc8_precision_at_population": calc8_precision_at_population(c7),
        "calc9_jindex": calc9_jindex(),
        "calc10_fig12": calc10_fig12(),
        "calc11_site_a": calc11_site_a(),
        "calc12_fig11": calc12_fig11(),
        "calc13_fig10": calc13_fig10(),
        "calc14_text_numbers": calc14_text_numbers(),
    }
    (HERE / "checks_lu.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    fig01(checks["calc2_best_group"])
    fig02(checks["calc5_test_ratio"], c7)
    fig03(checks["calc8_precision_at_population"])
    fig04(checks["calc10_fig12"], checks["calc11_site_a"])
    print(json.dumps(checks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
