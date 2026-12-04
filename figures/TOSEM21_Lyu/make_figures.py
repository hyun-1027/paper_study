"""Lyu 외 (ACM TOSEM 2021) 노트의 책상 셈 1 ~ 13 과 내 그림 넷.

python make_figures.py
- 입력: read_figures.py 가 쓴 figures_lyu.json (그림 4 · 5 · 7 · 8 · 9 · 12 · 16 · 17 을 벡터로 읽은 값)
  과 아래 상수(그림 10 · 11 의 혼동 행렬 칸, 본문 숫자).
- 출력: checks_lyu.json, fig01 ~ fig04 SVG. 표준 라이브러리만 쓴다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_lyu.json").read_text(encoding="utf-8"))
MODELS = ("RF", "NN", "CART", "RGF", "SVM")
SPLITS = ("R50", "R60", "R70", "R80", "R90", "T50", "T60", "T70", "T80", "T90")
DATASETS = ("Google", "Backblaze")

# 그림 10 · 11: RF, 70 % / 30 %, 검증 집합. 칸은 모든 표본에 대한 몫(%). (TN, FP, FN, TP)
CM = {
    "Google/random": (97.83, 0.84, 0.35, 0.98),
    "Google/time": (98.14, 0.70, 0.52, 0.64),
    "Backblaze/random": (99.63, 0.27, 0.01, 0.09),
    "Backblaze/time": (99.77, 0.16, 0.01, 0.05),
}
# 본문 5.4 절이 「참 양성률 · 거짓 양성률」 이라고 적은 값(%)
TEXT_RATES = {"Google/random": (0.98, 0.94), "Google/time": (0.64, 0.70),
              "Backblaze/random": (0.09, 0.27), "Backblaze/time": (0.05, 0.16)}
TEXT = dict(
    google_pos_share_3_2_2=1.5, google_pos_share_5_4=1.30, backblaze_pos_share=0.07,
    backblaze_records=18e6, backblaze_disks_fig2=41e3, backblaze_samples=7e6, days=365,
    backblaze_first_month=0.19, backblaze_last_month=0.02, backblaze_decrease_text=0.90,
    rq3_google_text=dict(RF=19, NN=19, CART=19, SVM=17, of=27, note="본문은 「RF, NN, CART 가 19 / 27」 와 「CART, SVM 이 18 · 17」 을 함께 적는다"),
    rq3_backblaze_text=dict(RF=5, NN=4, CART=11, RGF=6, SVM=4, of=11),
    rq3_max_text=dict(Google=dict(RF=2.2, NN=1.8, CART=1.2, RGF=3.0, SVM=2.6),
                      Backblaze=dict(RF=0.7, NN=0.7, CART=1.8, RGF=0.5, SVM=0.3)),
    rq4_cart_bb=dict(n4=0.85, n24=0.88, pct=3.5, stationary=0.84),
    rq4_nn_auc_pct=dict(Google=1.99, Backblaze=0.78), rq4_nn_cost=dict(Google=6.0, Backblaze=5.6),
    rq4_rf_cost_bb=1.8,
    rq4_train_test_ratio_bb=dict(RF=0.59, RGF=0.48, SVM=0.49, NN=32.90, CART=3.15),
    rq2_cart_google_t70_default=(0.87, 0.45, 0.41),
    rq1_auc_70=dict(Google=(0.98, 0.94), Backblaze=(0.99, 0.91)),
    rq2_nn_google_70=(0.045, 0.004), rq2_rf_bb_70_from_baseline=(0.08, 0.02),
)


def r(x, n=3):
    return None if x is None else round(x, n)


def rates(tn, fp, fn, tp):
    pos, neg = tp + fn, tn + fp
    tpr, fpr = tp / pos, fp / neg
    prec = tp / (tp + fp)
    f1 = 2 * tp / (2 * tp + fp + fn)
    mcc = (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(pos_share=pos, tpr=tpr, fpr=fpr, precision=prec, f1=f1, mcc=mcc)


def f1_at(tpr, fpr, prev):
    tp, fp, fn = tpr * prev, fpr * (1 - prev), (1 - tpr) * prev
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp)


def mean(xs):
    return sum(xs) / len(xs)


# ---------------------------------------------------------------- 셈

def calc1_confusion():
    """그림 10 · 11 의 혼동 행렬: 칸 합, 참 비율, 반올림 폭, 그림 7 · 8 가운데 값과 맞대기."""
    out = {}
    for k, cells in CM.items():
        tn, fp, fn, tp = cells
        v = rates(*cells)
        # 칸마다 ±0.005 (% 점) 반올림 폭 안에서 TPR 범위
        lo = (tp - 0.005) / ((tp - 0.005) + (fn + 0.005))
        hi = (tp + 0.005) / ((tp + 0.005) + (fn - 0.005))
        ds, how = k.split("/")
        med = FIG["fig7_8"][ds]["medians"]["RF/F1"]["validation"]["R70" if how == "random" else "T70"]
        out[k] = dict(cell_sum=r(sum(cells), 2), pos_share_pct=r(v["pos_share"], 2), tpr=r(v["tpr"]), tpr_range=[r(lo), r(hi)],
                      fpr_pct=r(100 * v["fpr"], 3), precision=r(v["precision"]), f1=r(v["f1"]), mcc=r(v["mcc"]),
                      f1_fig7_8_validation_median=med, text_says_tpr_fpr_pct=TEXT_RATES[k])
    # 본문의 0.94 를 그림의 FP 칸에 넣으면
    tn, fp, fn, tp = CM["Google/random"]
    out["Google/random"]["cell_sum_with_text_0.94"] = r(tn + 0.94 + fn + tp, 2)
    return out


def calc2_prevalence(c1):
    """고장 몫: 본문 셋 · 검증 집합 · 그림 5."""
    g = FIG["fig5"]["Google_daily_pct"]
    b = FIG["fig5"]["Backblaze_monthly_pct"]
    # 시간 분할 70 / 30 의 검증 = 앞 반(1 ~ 6 월)의 뒤 30 % = 4 월의 뒤 0.2 와 5 · 6 월
    t70 = (0.2 * b[3] + b[4] + b[5]) / 2.2
    return dict(
        text=dict(google_3_2_2=TEXT["google_pos_share_3_2_2"], google_5_4=TEXT["google_pos_share_5_4"],
                  backblaze=TEXT["backblaze_pos_share"]),
        validation_from_cm={k: v["pos_share_pct"] for k, v in c1.items()},
        google_daily=dict(n=len(g), mean=r(mean(g)), first14=r(mean(g[:14])), last14=r(mean(g[14:])), min=min(g), max=max(g)),
        backblaze_monthly=dict(values=b, mean=r(mean(b), 4), first_half=r(mean(b[:6]), 4), second_half=r(mean(b[6:]), 4),
                               ratio_halves=r(mean(b[:6]) / mean(b[6:]), 2), t70_validation_window=r(t70, 4),
                               first=b[0], last=b[-1], decrease=r(1 - b[-1] / b[0], 3)),
        note="월 · 일 값의 단순 평균(달마다 표본 수가 같다고 둠)")


def calc3_base_rate(c2):
    """검증 집합의 TPR · FPR 을 그대로 두고 양성 몫만 시험 반(뒤 반)의 값으로 바꾸면 F1 이 얼마인가."""
    out = {}
    test_prev = {"Google": c2["google_daily"]["last14"] / 100, "Backblaze": c2["backblaze_monthly"]["second_half"] / 100}
    for k, cells in CM.items():
        ds, how = k.split("/")
        v = rates(*cells)
        f1_val, p_val = f1_at(v["tpr"], v["fpr"], v["pos_share"] / 100)
        f1_test, p_test = f1_at(v["tpr"], v["fpr"], test_prev[ds])
        sp = "R70" if how == "random" else "T70"
        md = FIG["fig7_8"][ds]["medians"]["RF/F1"]
        out[k] = dict(prev_val_pct=r(v["pos_share"], 2), prev_test_pct=r(100 * test_prev[ds], 4),
                      precision_val=r(p_val), precision_test=r(p_test), f1_val=r(f1_val), f1_test_base_rate_only=r(f1_test),
                      fig_median_val=md["validation"][sp], fig_median_test=md["testing"][sp])
    return out


def calc4_counts():
    rec, disks, smp = TEXT["backblaze_records"], TEXT["backblaze_disks_fig2"], TEXT["backblaze_samples"]
    per_day = rec / TEXT["days"]
    max_nonoverlap = rec / 7
    # 디스크 d 대가 한 해 내내 있을 때 보폭 s 일의 창 수 = d x (365 - 13) / s
    stride = (rec - 13 * per_day) / smp
    return dict(records_per_day=round(per_day), upper_records_with_41k_disks=disks * TEXT["days"],
                max_samples_if_weeks_do_not_overlap=round(max_nonoverlap), samples=smp,
                implied_mean_stride_days=r(stride, 2), positive_samples=round(smp * TEXT["backblaze_pos_share"] / 100),
                samples_per_month=round(smp / 12))


def calc5_effect_letters():
    out = {}
    for ds in DATASETS:
        E = FIG["fig7_8"][ds]["effect"]
        cnt = {"R": {}, "T": {}}
        non_l_time = {}
        for key, d in E.items():
            for sp, c in d.items():
                cnt[sp[0]][c] = cnt[sp[0]].get(c, 0) + 1
                if sp[0] == "T" and c != "L":
                    non_l_time.setdefault(key.split("/")[0], []).append(f"{key.split('/')[1]} {sp} {c}")
        out[ds] = dict(random=cnt["R"], time=cnt["T"], models_with_non_l_time=non_l_time)
    # 같은 L 인데 크기가 다른 예: AUC 의 검증 - 시험 가운데 값 차
    ex = {}
    for ds in DATASETS:
        M = FIG["fig7_8"][ds]["medians"]
        for m in MODELS:
            for sp in SPLITS:
                if FIG["fig7_8"][ds]["effect"][f"{m}/AUC"][sp] == "L":
                    ex[f"{ds}/{m}/{sp}"] = r(M[f"{m}/AUC"]["validation"][sp] - M[f"{m}/AUC"]["testing"][sp])
    small = sorted((v, k) for k, v in ex.items() if k.split("/")[2][0] == "T")[:6]
    out["smallest_auc_gap_with_L_time"] = [dict(cell=k, gap=v) for v, k in small]
    out["google_rf_time_gaps"] = {sp: ex.get(f"Google/RF/{sp}") for sp in SPLITS[5:]}
    out["google_rgf_random_gaps"] = {sp: ex.get(f"Google/RGF/{sp}") for sp in SPLITS[:5]}
    return out


def calc6_fig9_ranks():
    out = {}
    for ds in DATASETS:
        B = FIG["fig9"][ds]
        nr = max(v["rank"] for v in B.values())
        by_rank = {}
        for k, v in B.items():
            by_rank.setdefault(v["rank"], []).append(k)
        first10 = [k for rk in range(1, 11) for k in by_rank.get(rk, [])]
        last5 = [k for rk in range(nr - 4, nr + 1) for k in by_rank.get(rk, [])]
        neg = sorted((v["median"], k) for k, v in B.items() if v["median"] < 0)
        min_random = min(v["median"] for k, v in B.items() if "/R" in k)
        time_abs_over = sorted((round(abs(v["median"]), 4), k) for k, v in B.items()
                               if "/T" in k and abs(v["median"]) > min_random)
        out[ds] = dict(n_ranks=nr, first10_all_time=all("/T" in k for k in first10),
                       last5_all_random=all("/R" in k for k in last5),
                       time_in_last5=[(k, B[k]["rank"], B[k]["median"]) for k in last5 if "/T" in k],
                       rank1=by_rank[1], negative_medians=[dict(box=k, median=m, rank=B[k]["rank"]) for m, k in neg],
                       smallest_random_median=min_random, time_with_abs_median_above_smallest_random=time_abs_over,
                       cart_random_ranks=sorted(B[f"CART/R{p}"]["rank"] for p in (50, 60, 70, 80, 90)),
                       nn_time_ranks={sp: B[f"NN/{sp}"]["rank"] for sp in SPLITS[5:]},
                       svm_time_ranks={sp: B[f"SVM/{sp}"]["rank"] for sp in SPLITS[5:]})
    return out


def calc7_fig9_vs_fig78():
    out = {}
    for ds in DATASETS:
        M = FIG["fig7_8"][ds]["medians"]
        rows = []
        for m in MODELS:
            for sp in SPLITS:
                gap = M[f"{m}/AUC"]["validation"][sp] - M[f"{m}/AUC"]["testing"][sp]
                f9 = FIG["fig9"][ds][f"{m}/{sp}"]["median"]
                rows.append((abs(f9 - gap), f"{m}/{sp}", r(f9, 4), r(gap, 3)))
        rows.sort(reverse=True)
        out[ds] = dict(max_abs_diff=r(rows[0][0], 4), median_abs_diff=r(sorted(x[0] for x in rows)[25], 4),
                       n_over_0_01=sum(x[0] > 0.01 for x in rows),
                       sign_flips=[dict(box=k, fig9=a, fig78_gap=b) for _, k, a, b in rows if a * b < 0 and abs(a - b) > 0.01],
                       worst=[dict(box=k, fig9=a, fig78_gap=b) for _, k, a, b in rows[:8]])
    return out


def calc8_fig4():
    out = {}
    for ds in DATASETS:
        for m in ("RF", "CART"):
            for met in ("AUC", "F1", "MCC"):
                d = FIG["fig4"][f"{ds}/{m}/{met}"]
                b, md = d["base"], d["median"]
                out[f"{ds}/{m}/{met}"] = dict(base=b, random_above=[s for s in SPLITS[:5] if md[s] > b],
                                              time_not_below=[s for s in SPLITS[5:] if md[s] >= b],
                                              r70=md["R70"], t70=md["T70"])
    return out


def calc9_fig12():
    out = {}
    for ds in DATASETS:
        for m in MODELS:
            P = FIG["fig12"][f"{ds}/{m}"]
            out[f"{ds}/{m}"] = dict(points=len(P), periods=[P[0]["period"], P[-1]["period"]],
                                    drift_true=sum(p["drift"] for p in P), max_rel=max(p["rel_diff"] for p in P),
                                    min_rel=min(p["rel_diff"] for p in P),
                                    largest_false=max([p["rel_diff"] for p in P if not p["drift"]] or [None]),
                                    smallest_true=min([p["rel_diff"] for p in P if p["drift"]] or [None]))
    allv = [p["rel_diff"] for v in FIG["fig12"].values() for p in v]
    out["all"] = dict(n=len(allv), negative=sum(v < 0 for v in allv))
    out["text"] = dict(google=TEXT["rq3_google_text"], backblaze=TEXT["rq3_backblaze_text"], max=TEXT["rq3_max_text"])
    return out


def calc10_ztest(c4, c9):
    """두 비율 Z 검정이 유의하지 않으려면: n1 = n2 = n, p2 = p1 (1 + r) 일 때 Z^2 ~ n p1 r^2 / (2 (1 + r / 2))."""
    def max_errors(rr):
        return 2 * 1.96 ** 2 * (1 + rr / 2) / rr ** 2   # n p1 의 위 끝(p 가 작을 때)

    def min_errors(rr):
        return max_errors(rr)
    out = {}
    for ds in DATASETS:
        lf = max((c9[f"{ds}/{m}"]["largest_false"] or 0, m) for m in MODELS)
        st = min((c9[f"{ds}/{m}"]["smallest_true"] or 9, m) for m in MODELS)
        out[ds] = dict(largest_false=dict(model=lf[1], r=lf[0], errors_upper=r(max_errors(lf[0]), 1)),
                       smallest_true=dict(model=st[1], r=st[0], errors_lower=r(min_errors(st[0]), 1)))
    out["backblaze_month_samples"] = c4["samples_per_month"]
    out["fp_in_month_at_fig11_share"] = round(c4["samples_per_month"] * CM["Backblaze/random"][1] / 100)
    return out


def calc11_fig16():
    out = {}
    for ds in DATASETS:
        for m in MODELS:
            a = FIG["fig16_17"][f"fig16_auc/{ds}/{m}"]
            st = a["2"]
            ns = [str(n) for n in range(4, 25, 2)]
            out[f"{ds}/{m}"] = dict(stationary=st, n4=a["4"], n24=a["24"], pct_4_to_24=r(100 * (a["24"] / a["4"] - 1), 2),
                                    updated_not_above_stationary=[int(n) for n in ns if a[n] <= st])
    out["text_cart_bb_pct_from_rounded"] = r(100 * (0.88 / 0.85 - 1), 2)
    return out


def calc12_fig17():
    out = {}
    for ds in DATASETS:
        for m in MODELS:
            c = FIG["fig16_17"][f"fig17_cost/{ds}/{m}"]
            slope = (c["24"] - c["2"]) / 22
            # R(N) = (N / 2 * a + 1) / (a + 1) 이면 기울기 = a / (2 (a + 1))
            a = 2 * slope / (1 - 2 * slope) if slope < 0.5 else None
            out[f"{ds}/{m}"] = dict(n4=c["4"], n24=c["24"], ratio_24_over_4=r(c["24"] / c["4"], 2),
                                    implied_train_over_test=r(a, 3))
    out["text_ratio_backblaze"] = TEXT["rq4_train_test_ratio_bb"]
    out["text_over_implied"] = {m: r(TEXT["rq4_train_test_ratio_bb"][m] / out[f"Backblaze/{m}"]["implied_train_over_test"], 1)
                                for m in MODELS}
    return out


def calc13_text_misc():
    m7 = FIG["fig7_8"]["Google"]["medians"]
    return dict(
        cart_google_t70_text=TEXT["rq2_cart_google_t70_default"],
        fig7_cart_t70_validation=[m7[f"CART/{x}"]["validation"]["T70"] for x in ("AUC", "F1", "MCC")],
        fig7_cart_t70_testing=[m7[f"CART/{x}"]["testing"]["T70"] for x in ("AUC", "F1", "MCC")],
        fig7_cart_r70_validation=[m7[f"CART/{x}"]["validation"]["R70"] for x in ("AUC", "F1", "MCC")],
        fig4_cart_t70=[FIG["fig4"][f"Google/CART/{x}"]["median"]["T70"] for x in ("AUC", "F1", "MCC")],
        nn_google_70_gaps=[r(m7["NN/AUC"]["validation"][s] - m7["NN/AUC"]["testing"][s]) for s in ("R70", "T70")],
        rf_bb_70_from_baseline=[r(FIG["fig7_8"]["Backblaze"]["medians"]["RF/AUC"]["validation"][s]
                                  - FIG["fig7_8"]["Backblaze"]["medians"]["RF/AUC"]["baseline"]) for s in ("R70", "T70")])


# ---------------------------------------------------------------- 그림

def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def write(name, out):
    out.append("</svg>")
    (HERE / name).write_text("\n".join(out) + "\n", encoding="utf-8")


RED, TEAL = "#e8574f", "#1aa3a8"
MCOL = {"RF": "#00b894", "NN": "#1f3a93", "CART": "#d62d2d", "RGF": "#f2a600", "SVM": "#8e44ad"}


def fig01():
    """그림 9 의 상자 가운데 값을 순위대로: 부호 있는 낙관으로 매긴 순위와 크기."""
    W, H = 920, 600
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">그림 9 의 상자 가운데 값(AUC 낙관 = 검증 - 시험)을 원문 순위대로 늘어놓으면</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 6. 막대 = 가운데 값, 아래 숫자 = Scott-Knott 무리 번호(작을수록 「덜 치우침」). 빨강 = 무작위 분할, 청록 = 시간 분할</text>')
    out.append('<text x="20" y="64" fill="#555">순위는 부호가 있는 값으로 매겨져, 검증이 시험보다 낮은(음수) 칸이 가장 앞에 온다. 점선 = 무작위 칸 가운데 가장 작은 값의 크기(+ 와 - 둘 다)</text>')
    for pi, ds in enumerate(DATASETS):
        B = FIG["fig9"][ds]
        items = sorted(B.items(), key=lambda kv: (kv[1]["rank"], kv[1]["median"]))
        L, R = 70, 900
        T = 100 + pi * 250
        Hh = 190
        lo, hi = -0.085, 0.11
        Y = lambda v: T + (hi - v) / (hi - lo) * Hh
        out.append(f'<text x="{L}" y="{T - 10}" font-weight="bold">{ds}</text>')
        for v in (-0.05, 0.0, 0.05, 0.10):
            out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="{"#999" if v == 0 else "#ececec"}"/>')
            out.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555" font-size="11">{v:+.2f}</text>')
        mr = min(v["median"] for k, v in B.items() if "/R" in k)
        for v in (mr, -mr):
            out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#555" stroke-dasharray="4 3"/>')
        bw = (R - L) / len(items)
        prev = None
        for i, (k, v) in enumerate(items):
            x = L + i * bw
            col = RED if "/R" in k else TEAL
            y0, y1 = Y(0), Y(v["median"])
            out.append(f'<rect x="{x + 1:.1f}" y="{min(y0, y1):.1f}" width="{bw - 2:.1f}" height="{abs(y1 - y0):.1f}" fill="{col}"/>')
            if v["rank"] != prev:
                out.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T + Hh}" stroke="#ddd"/>')
                out.append(f'<text x="{x + 2:.1f}" y="{T + Hh + 14}" font-size="10" fill="#333">{v["rank"]}</text>')
                prev = v["rank"]
            if v["median"] < 0 or ("/T" in k and v["rank"] >= 11):
                ty = y1 + 4 if v["median"] < 0 else y1 - 4
                anchor = "start" if v["median"] < 0 else "end"
                cx = x + bw / 2 + 3
                out.append(f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-size="9" fill="#333" '
                           f'transform="rotate(-90 {cx:.1f} {ty:.1f})">{k.replace("/", " ")}</text>')
    out.append(f'<rect x="70" y="{H - 24}" width="12" height="10" fill="{RED}"/><text x="88" y="{H - 15}">무작위 분할</text>')
    out.append(f'<rect x="190" y="{H - 24}" width="12" height="10" fill="{TEAL}"/><text x="208" y="{H - 15}">시간 분할</text>')
    write("fig01_fig9_signed_optimism.svg", out)


def fig02(c7):
    """그림 9 의 가운데 값 대 그림 7 · 8 에서 센 검증 - 시험 가운데 값 차."""
    W, H = 920, 500
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">그림 9 의 낙관과, 그림 7 · 8 의 검증 · 시험 가운데 선으로 다시 센 차</text>')
    out.append(f'<text x="20" y="46" fill="#555">내 셈 7. 대각선 위면 두 그림이 맞는다. Google 은 50 칸이 모두 {c7["Google"]["max_abs_diff"]:.3f} 안, Backblaze 는 {c7["Backblaze"]["n_over_0_01"]} 칸이 0.01 넘게 어긋난다(가장 큰 것 {c7["Backblaze"]["max_abs_diff"]:.3f})</text>')
    out.append('<text x="20" y="64" fill="#555">동그라미 = 무작위 분할, 네모 = 시간 분할. 색 = 모형</text>')
    for pi, ds in enumerate(DATASETS):
        L = 80 + pi * 430
        R = L + 340
        T, B = 100, 420
        lo, hi = -0.05, 0.13
        X = lambda v: L + (v - lo) / (hi - lo) * (R - L)
        Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
        out.append(f'<text x="{L}" y="{T - 12}" font-weight="bold">{ds}</text>')
        for v in (-0.05, 0.0, 0.05, 0.10):
            out.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="#ececec"/>')
            out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
            out.append(f'<text x="{X(v):.1f}" y="{B + 16}" text-anchor="middle" font-size="11" fill="#555">{v:.2f}</text>')
            out.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#555">{v:.2f}</text>')
        out.append(f'<line x1="{X(lo):.1f}" y1="{Y(lo):.1f}" x2="{X(hi):.1f}" y2="{Y(hi):.1f}" stroke="#888" stroke-dasharray="4 3"/>')
        M = FIG["fig7_8"][ds]["medians"]
        for m in MODELS:
            for sp in SPLITS:
                gx = M[f"{m}/AUC"]["validation"][sp] - M[f"{m}/AUC"]["testing"][sp]
                gy = FIG["fig9"][ds][f"{m}/{sp}"]["median"]
                if sp[0] == "R":
                    out.append(f'<circle cx="{X(gx):.1f}" cy="{Y(gy):.1f}" r="4" fill="{MCOL[m]}" opacity="0.85"/>')
                else:
                    out.append(f'<rect x="{X(gx) - 3.5:.1f}" y="{Y(gy) - 3.5:.1f}" width="7" height="7" fill="none" stroke="{MCOL[m]}" stroke-width="1.6"/>')
        out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 34}" text-anchor="middle" fill="#555">그림 {"7" if ds == "Google" else "8"} 의 검증 - 시험 (AUC 가운데 값 차)</text>')
        out.append(f'<text x="{L - 46}" y="{(T + B) / 2:.0f}" fill="#555" transform="rotate(-90 {L - 46} {(T + B) / 2:.0f})" text-anchor="middle">그림 9 의 가운데 값</text>')
    lx = 300
    for m in MODELS:
        out.append(f'<circle cx="{lx}" cy="{H - 14}" r="5" fill="{MCOL[m]}"/><text x="{lx + 9}" y="{H - 10}">{m}</text>')
        lx += 70
    write("fig02_fig9_vs_fig7_8.svg", out)


def fig03(c2, c3):
    """Backblaze 달별 고장률(그림 5b)과 양성 몫만 바꾼 F1."""
    W, H = 920, 470
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">Backblaze: 달마다 양성 몫이 내려가고(그림 5b), 시험 반의 몫으로 F1 을 다시 세면</text>')
    bm = c2["backblaze_monthly"]
    out.append(f'<text x="20" y="46" fill="#555">내 셈 2 · 3. 앞 반(1 ~ 6 월) 평균 {bm["first_half"]:.3f}% · 뒤 반 {bm["second_half"]:.3f}% ({bm["ratio_halves"]:.1f} 배). 무작위 분할의 검증은 앞 반 전체, 시간 분할 70 / 30 의 검증은 4 월 끝 ~ 6 월이다</text>')
    out.append('<text x="20" y="64" fill="#555">오른쪽: 그림 11 의 TPR · FPR 을 그대로 두고 양성 몫만 뒤 반 값으로 바꾼 F1(내 셈) 과 그림 8 의 RF 시험 F1 가운데 값</text>')
    L, R, T, B = 70, 430, 100, 400
    b = bm["values"]
    X = lambda i: L + (i + 0.5) / 12 * (R - L)
    Y = lambda v: B - v / 0.2 * (B - T)
    for v in (0, 0.05, 0.10, 0.15, 0.20):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#555">{v:.2f}%</text>')
    out.append(f'<rect x="{X(3.8) :.1f}" y="{T}" width="{X(5.5) - X(3.8):.1f}" height="{B - T}" fill="{TEAL}" opacity="0.12"/>')
    out.append(f'<text x="{X(4.6):.1f}" y="{T + 14}" text-anchor="middle" font-size="10" fill="{TEAL}">T70 검증</text>')
    for i, v in enumerate(b):
        out.append(f'<rect x="{X(i) - 11:.1f}" y="{Y(v):.1f}" width="22" height="{B - Y(v):.1f}" fill="{"#7f8c8d" if i < 6 else "#2d3436"}"/>')
        out.append(f'<text x="{X(i):.1f}" y="{B + 15}" text-anchor="middle" font-size="11" fill="#555">{i + 1}</text>')
    for lo_i, hi_i, v in ((0, 5, bm["first_half"]), (6, 11, bm["second_half"])):
        out.append(f'<line x1="{X(lo_i) - 12:.1f}" y1="{Y(v):.1f}" x2="{X(hi_i) + 12:.1f}" y2="{Y(v):.1f}" stroke="{RED}" stroke-width="2" stroke-dasharray="5 3"/>')
        out.append(f'<text x="{X(hi_i) + 12:.1f}" y="{Y(v) - 4:.1f}" text-anchor="end" font-size="10" fill="{RED}">{v:.3f}%</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 34}" text-anchor="middle" fill="#555">2015 년의 달 (앞 6 달 = 학습 · 검증, 뒤 6 달 = 시험)</text>')
    # 오른쪽 막대
    L2, R2 = 500, 900
    Y2 = lambda v: B - v / 0.5 * (B - T)
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        out.append(f'<line x1="{L2}" y1="{Y2(v):.1f}" x2="{R2}" y2="{Y2(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L2 - 6}" y="{Y2(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#555">{v:.1f}</text>')
    groups = [("Backblaze/random", "무작위 R70"), ("Backblaze/time", "시간 T70")]
    bars = [("f1_val", "검증 F1 (그림 11 셈)", "#b2bec3"), ("fig_median_val", "검증 F1 (그림 8)", "#636e72"),
            ("f1_test_base_rate_only", "몫만 바꾼 F1 (내 셈)", RED), ("fig_median_test", "시험 F1 (그림 8)", "#2d3436")]
    gw = (R2 - L2) / 2
    for gi, (k, lab) in enumerate(groups):
        for bi, (field, _, col) in enumerate(bars):
            v = c3[k][field]
            x = L2 + gi * gw + 30 + bi * 36
            out.append(f'<rect x="{x:.1f}" y="{Y2(v):.1f}" width="30" height="{B - Y2(v):.1f}" fill="{col}"/>')
            out.append(f'<text x="{x + 15:.1f}" y="{Y2(v) - 4:.1f}" text-anchor="middle" font-size="10">{v:.3f}</text>')
        out.append(f'<text x="{L2 + gi * gw + 30 + 72:.1f}" y="{B + 16}" text-anchor="middle" fill="#333">{lab}</text>')
    for bi, (_, lab, col) in enumerate(bars):
        lx = 500 + (bi % 2) * 200
        ly = H - 34 + (bi // 2) * 18
        out.append(f'<rect x="{lx}" y="{ly - 9}" width="10" height="10" fill="{col}"/><text x="{lx + 14}" y="{ly}" font-size="11">{lab}</text>')
    write("fig03_backblaze_base_rate.svg", out)


def fig04(c11):
    """그림 16: 갱신 횟수 N 별 AUC 에서 정지 모형(N = 2) 을 뺀 값."""
    W, H = 920, 470
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">주기 갱신 모형의 AUC 에서 정지 모형의 AUC 를 빼면 (그림 16)</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 11. 0 아래면 갱신한 모형이 정지 모형보다 낮다. 원문 RQ4 요약은 「주기적으로 갱신한 모형이 정지 모형을 앞선다」 고 적는다</text>')
    out.append('<text x="20" y="64" fill="#555">Backblaze SVM 은 갱신 11 설정 가운데 9 개가 정지 모형 이하, RGF 는 4 개가 아래다</text>')
    for pi, ds in enumerate(DATASETS):
        L = 80 + pi * 430
        R = L + 360
        T, B = 100, 400
        lo, hi = -0.01, 0.035
        X = lambda n: L + (n - 2) / 22 * (R - L)
        Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
        out.append(f'<text x="{L}" y="{T - 12}" font-weight="bold">{ds}</text>')
        for v in (-0.01, 0, 0.01, 0.02, 0.03):
            out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="{"#888" if v == 0 else "#ececec"}"/>')
            out.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#555">{v:+.2f}</text>')
        for n in range(2, 25, 4):
            out.append(f'<text x="{X(n):.1f}" y="{B + 16}" text-anchor="middle" font-size="11" fill="#555">{n}</text>')
        for m in MODELS:
            a = FIG["fig16_17"][f"fig16_auc/{ds}/{m}"]
            pts = [(X(int(n)), Y(v - a["2"])) for n, v in sorted(a.items(), key=lambda kv: int(kv[0]))]
            out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{MCOL[m]}" stroke-width="2"/>')
            for x, y in pts:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{MCOL[m]}"/>')
        out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 34}" text-anchor="middle" fill="#555">기간 수 N (2 = 정지 모형)</text>')
    lx = 300
    for m in MODELS:
        out.append(f'<line x1="{lx - 6}" y1="{H - 14}" x2="{lx + 6}" y2="{H - 14}" stroke="{MCOL[m]}" stroke-width="3"/><text x="{lx + 10}" y="{H - 10}">{m}</text>')
        lx += 70
    write("fig04_update_minus_stationary.svg", out)


def main():
    c1 = calc1_confusion()
    c2 = calc2_prevalence(c1)
    c3 = calc3_base_rate(c2)
    c4 = calc4_counts()
    c5 = calc5_effect_letters()
    c6 = calc6_fig9_ranks()
    c7 = calc7_fig9_vs_fig78()
    c8 = calc8_fig4()
    c9 = calc9_fig12()
    c10 = calc10_ztest(c4, c9)
    c11 = calc11_fig16()
    c12 = calc12_fig17()
    c13 = calc13_text_misc()
    checks = dict(calc1_confusion=c1, calc2_prevalence=c2, calc3_base_rate=c3, calc4_counts=c4, calc5_effect_letters=c5,
                  calc6_fig9_ranks=c6, calc7_fig9_vs_fig78=c7, calc8_fig4=c8, calc9_fig12=c9, calc10_ztest=c10,
                  calc11_fig16=c11, calc12_fig17=c12, calc13_text_misc=c13)
    (HERE / "checks_lyu.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    fig01()
    fig02(c7)
    fig03(c2, c3)
    fig04(c11)
    print(json.dumps(checks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
