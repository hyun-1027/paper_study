"""Chen · Guestrin XGBoost(KDD 2016) 노트의 책상 셈과 내 그림 둘.

사용: python make_figures.py   (먼저 read_figures.py 를 돌려 figures_xgb.json 을 만든다)
결과: checks_xgb.json, fig01_speedup_by_threads.svg, fig02_fig13_machine_scaling.svg
표준 라이브러리만 쓴다. 표 숫자는 원문 게재판(KDD 2016 누리집 PDF)에서 옮겼다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_xgb.json").read_text(encoding="utf-8"))
C = {}

BLUE, RED, CYAN, MAG = "(0.0, 0.0, 1.0)", "(1.0, 0.0, 0.0)", "(0.0, 0.75, 0.75)", "(0.75, 0.0, 0.75)"


def mk(panel, color):
    """칸 하나에서 한 색의 표지 좌표 [(x, y)]."""
    for k, v in FIG[panel]["markers"].items():
        if k.startswith("mark" + color):
            return [tuple(p) for p in v]
    raise KeyError((panel, color))


def r4(x):
    return round(x, 4)


# ---------------------------------------------------------------- 셈 1. 식 (4) -> (5) · (6) · (7)
# 잎 셋에 g, h 를 주고, 식 (5) 의 무게가 잎마다 2 차식의 최솟값 자리인지, 식 (6) 이 그 최솟값인지,
# 식 (7) 이 「가르기 전 - 가른 뒤」 인지 본다.
g = [0.4, -0.3, 0.9, -1.2, 0.5, 0.1]
h = [0.24, 0.21, 0.09, 0.16, 0.25, 0.19]
lam, gam = 1.0, 0.2
leaves = {"L": [0, 1, 2], "R": [3, 4, 5]}


def leaf_obj(idx, w):
    return sum(g[i] * w + 0.5 * h[i] * w * w for i in idx) + 0.5 * lam * w * w


def w_star(idx):
    return -sum(g[i] for i in idx) / (sum(h[i] for i in idx) + lam)


def score(idx):  # 식 (6) 의 잎 하나 몫 (γ 빼고)
    G, H = sum(g[i] for i in idx), sum(h[i] for i in idx)
    return -0.5 * G * G / (H + lam)


grid_ok = True
for name, idx in leaves.items():
    ws = w_star(idx)
    best = min((leaf_obj(idx, ws + d / 1000), d) for d in range(-500, 501))
    grid_ok &= best[1] == 0 and abs(best[0] - score(idx)) < 1e-12
parent = list(range(6))
obj_parent = score(parent) + gam * 1
obj_child = score(leaves["L"]) + score(leaves["R"]) + gam * 2
GL, HL = sum(g[i] for i in leaves["L"]), sum(h[i] for i in leaves["L"])
GR, HR = sum(g[i] for i in leaves["R"]), sum(h[i] for i in leaves["R"])
G, H = GL + GR, HL + HR
eq7 = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)) - gam
alg1 = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)
C["c1_eq5_eq6_eq7"] = {
    "w_star_is_grid_argmin_and_eq6_is_min": grid_ok,
    "obj_parent_minus_obj_children": r4(obj_parent - obj_child),
    "eq7": r4(eq7),
    "alg1_score": r4(alg1),
    "alg1_score_equals_2x(eq7+gamma)": abs(alg1 - 2 * (eq7 + gam)) < 1e-12,
}

# ---------------------------------------------------------------- 셈 2. 로지스틱 손실: 식 (5) 와 Friedman L2 TreeBoost
# Friedman 노트 셈 1 의 같은 표본 다섯 (y, F). Friedman 은 F 가 로그 오즈의 절반이고 y 는 ±1.
S = [(1, 0.3), (1, -0.2), (-1, 0.1), (1, 0.8), (-1, -0.5)]
yt = [2 * y / (1 + math.exp(2 * y * F)) for y, F in S]  # Friedman 유사 응답
friedman = sum(yt) / sum(abs(t) * (2 - abs(t)) for t in yt)  # 알고리즘 5 의 잎 갱신
# XGBoost: 점수 m = 2F (로그 오즈), y01 = (y+1)/2, l = 로지스틱 교차 엔트로피
sig = lambda z: 1 / (1 + math.exp(-z))
gx = [sig(2 * F) - (y + 1) / 2 for y, F in S]
hx = [sig(2 * F) * (1 - sig(2 * F)) for y, F in S]
w0 = -sum(gx) / sum(hx)
w1 = -sum(gx) / (sum(hx) + 1.0)
# 무게가 같은 꼴인가: Friedman 영향 다듬기 무게 |ỹ|(2-|ỹ|) = 4 h
same_weight = all(abs(abs(t) * (2 - abs(t)) - 4 * hh) < 1e-12 for t, hh in zip(yt, hx))
C["c2_logistic_vs_friedman_L2"] = {
    "friedman_alg5_leaf_on_F": round(friedman, 6),
    "xgb_eq5_lambda0_on_margin": round(w0, 6),
    "xgb_lambda0_divided_by_2": round(w0 / 2, 6),
    "xgb_eq5_lambda1_on_margin": round(w1, 6),
    "lambda1_shrink_ratio": r4(w1 / w0),
    "friedman_influence_weight_equals_4h": same_weight,
    "sum_h_of_leaf": r4(sum(hx)),
}

# 가름 기준: 식 (7)(λ = 0) 과 「응답 -g/h, 무게 h 의 가중 최소 제곱 개선량」(LogitBoost) 과 「무게 없는 최소 제곱」(Friedman LK)
X = [0.1, 0.4, 0.5, 0.9, 1.3, 1.7]
Y = [1, -1, 1, 1, -1, 1]
Fv = [0.2, -0.1, 0.6, 1.5, 0.3, -0.4]
gg = [sig(2 * F) - (y + 1) / 2 for y, F in zip(Y, Fv)]
hh = [sig(2 * F) * (1 - sig(2 * F)) for F in Fv]


def xgb_gain(cut):
    L = [i for i in range(6) if X[i] < cut]
    R = [i for i in range(6) if X[i] >= cut]
    s = lambda I: sum(gg[i] for i in I) ** 2 / sum(hh[i] for i in I)
    return s(L) + s(R) - s(L + R)


def wls_gain(cut, weighted=True):
    w = hh if weighted else [1.0] * 6
    z = [-a / b for a, b in zip(gg, hh)] if weighted else [-a for a in gg]
    def sse(I):
        m = sum(w[i] * z[i] for i in I) / sum(w[i] for i in I)
        return sum(w[i] * (z[i] - m) ** 2 for i in I)
    L = [i for i in range(6) if X[i] < cut]
    R = [i for i in range(6) if X[i] >= cut]
    return sse(L + R) - sse(L) - sse(R)


cuts = [0.25, 0.45, 0.7, 1.1, 1.5]
C["c2b_split_criterion"] = {
    "cuts": cuts,
    "xgb_eq7_lambda0": [r4(xgb_gain(c)) for c in cuts],
    "weighted_ls_on_-g/h": [r4(wls_gain(c)) for c in cuts],
    "unweighted_ls_on_-g": [r4(wls_gain(c, False)) for c in cuts],
    "best_cut_xgb": cuts[max(range(5), key=lambda k: xgb_gain(cuts[k]))],
    "best_cut_unweighted": cuts[max(range(5), key=lambda k: wls_gain(cuts[k], False))],
}

# ---------------------------------------------------------------- 셈 3. 2 차 도함수가 0 인 손실
# 제곱 손실: h = 1 -> w = Σr / (n + λ). 절댓값 손실: h = 0 -> w = -Σg / λ (λ = 0 이면 정해지지 않는다)
res = [0.1, 0.2, 0.3, -5.0]
ls_w = {lam_: r4(sum(res) / (len(res) + lam_)) for lam_ in (0, 1, 4)}
gl1 = [-1 if r > 0 else 1 for r in res]  # d|y - yhat| / d yhat
lad_w = {lam_: r4(-sum(gl1) / lam_) for lam_ in (1, 4)}
srt = sorted(res)
C["c3_zero_hessian"] = {
    "residuals": res,
    "LS_eq5_by_lambda": ls_w,
    "LS_mean": r4(sum(res) / len(res)),
    "LAD_eq5_by_lambda": lad_w,
    "LAD_friedman_leaf_median": r4((srt[1] + srt[2]) / 2),
    "LS_shrink_factor_n5_lambda1": r4(5 / 6),
}

# ---------------------------------------------------------------- 셈 4. 3.3 절의 「가중 제곱 손실」 꼴의 부호
gi_, hi_ = 0.3, 0.2
f_grid = [k / 100 for k in range(-300, 301)]
eq3 = lambda f: gi_ * f + 0.5 * hi_ * f * f
paper = lambda f: 0.5 * hi_ * (f - gi_ / hi_) ** 2
fixed = lambda f: 0.5 * hi_ * (f + gi_ / hi_) ** 2
argmin = lambda fn: min(f_grid, key=fn)
const_gap = lambda fn: [r4(fn(f) - eq3(f)) for f in (-1.0, 0.0, 1.0)]
C["c4_weighted_ls_sign"] = {
    "argmin_eq3": argmin(eq3),
    "argmin_paper_form_(f-g/h)^2": argmin(paper),
    "argmin_(f+g/h)^2": argmin(fixed),
    "paper_form_minus_eq3_at_f=-1,0,1": const_gap(paper),
    "fixed_form_minus_eq3_at_f=-1,0,1": const_gap(fixed),
}

# ---------------------------------------------------------------- 셈 5. 무게 h 의 크기와 ε
pw = {p: r4(p * (1 - p)) for p in (0.5, 0.9, 0.99, 0.999)}
C["c5_weights_and_eps"] = {
    "logistic_h_by_p": pw,
    "h(0.5)/h(0.99)": round(0.25 / (0.99 * 0.01), 2),
    "buckets_1/eps": {e: round(1 / e, 2) for e in (0.3, 0.05)},
    "min_points_for_eq9": {e: math.ceil(1 / e) + 1 for e in (0.3, 0.05)},
    "prune_budget_b_for_eps0.05_from_exact": 20,
    "q_32_100_as_eps": [round(1 / 100, 4), round(1 / 32, 4)],
}

# ---------------------------------------------------------------- 셈 6. 1 절의 Kaggle · 데이터 숫자
C["c6_intro_and_data"] = {
    "xgb_share_17/29": r4(17 / 29),
    "solely_8/29": r4(8 / 29),
    "solely_8/17": r4(8 / 17),
    "dnn_11/29": r4(11 / 29),
    "others_17-8": 9,
    "29/3_competitions": r4(29 / 3),
    "criteo_features_13+26+26": 13 + 26 + 26,
    "criteo_table2_m": 67,
    "higgs_21+7": 28,
    "criteo_dense_float32_GB": round(1.7e9 * 67 * 4 / 1e9, 1),
    "criteo_dense_vs_RAM60GB": round(1.7e9 * 67 * 4 / 60e9, 2),
    "uint16_values": 2 ** 16,
    "log2_10M": round(math.log2(1e7), 2),
    "log2_q_32_100": [5.0, round(math.log2(100), 2)],
}

# ---------------------------------------------------------------- 셈 7. 표 3 · 4
T3 = {"XGBoost": (0.6841, 0.8304), "XGBoost (colsample=0.5)": (0.6401, 0.8245),
      "scikit-learn": (28.51, 0.8302), "R.gbm": (1.032, 0.6224)}
T4 = {"XGBoost": (0.826, 0.7892), "XGBoost (colsample=0.5)": (0.506, 0.7913), "pGBRT": (2.576, 0.7915)}
C["c7_tables"] = {
    "t3_sklearn/xgb_time": round(28.51 / 0.6841, 2),
    "t3_rgbm/xgb_time": round(1.032 / 0.6841, 2),
    "t3_colsample/xgb_time": r4(0.6401 / 0.6841),
    "t3_auc_xgb-sklearn": r4(0.8304 - 0.8302),
    "t3_auc_colsample-xgb": r4(0.8245 - 0.8304),
    "t3_total_sec_500_trees": {k: round(v[0] * 500) for k, v in T3.items()},
    "t3_sklearn_hours": round(28.51 * 500 / 3600, 2),
    "t4_pgbrt/xgb_time": round(2.576 / 0.826, 2),
    "t4_pgbrt/colsample_time": round(2.576 / 0.506, 2),
    "t4_colsample/xgb_time": r4(0.506 / 0.826),
    "t4_ndcg_order": sorted(T4, key=lambda k: -T4[k][1]),
    "t4_ndcg_pgbrt-xgb": r4(0.7915 - 0.7892),
    "t4_ndcg_pgbrt-colsample": r4(0.7915 - 0.7913),
}

# ---------------------------------------------------------------- 셈 8. 그림 3 (Higgs 10M, 시험 AUC)
names3 = {"exact greedy": BLUE, "global eps=0.3": RED, "local eps=0.3": CYAN, "global eps=0.05": MAG}
f3 = {n: mk("fig3", c) for n, c in names3.items()}
last = {n: r4(v[-1][1]) for n, v in f3.items()}
C["c8_fig3"] = {
    "x_points": [round(x) for x, _ in f3["exact greedy"]],
    "auc_at_x90": last,
    "minus_exact_at_x90": {n: r4(v - last["exact greedy"]) for n, v in last.items()},
    "auc_at_x0": {n: r4(v[0][1]) for n, v in f3.items()},
    "global0.3_gap_by_x": [r4(a[1] - b[1]) for a, b in zip(f3["global eps=0.3"], f3["exact greedy"])],
    "y_resolution_per_pt": round((0.83 - 0.75) / (FIG["fig3"]["axes_pt"][3] - FIG["fig3"]["axes_pt"][1]), 6),
}

# ---------------------------------------------------------------- 셈 9. 그림 5 (Allstate-10K, 성긴 입력)
sp, ba = mk("fig5", BLUE), mk("fig5", RED)
C["c9_fig5"] = {
    "threads": [round(x) for x, _ in sp],
    "sparsity_aware_sec": [r4(y) for _, y in sp],
    "basic_sec": [r4(y) for _, y in ba],
    "basic/sparsity_aware": [round(b[1] / s[1], 1) for s, b in zip(sp, ba)],
    "parallel_speedup_1to16_sparse": round(sp[0][1] / sp[-1][1], 2),
    "parallel_speedup_1to16_basic": round(ba[0][1] / ba[-1][1], 2),
}

# ---------------------------------------------------------------- 셈 10. 그림 7 (캐시 고려 미리 읽기)
f7 = {}
for p in ("fig7a", "fig7b", "fig7c", "fig7d"):
    b_, c_ = mk(p, RED), mk(p, BLUE)
    f7[p] = {"basic": [r4(y) for _, y in b_], "cache": [r4(y) for _, y in c_],
             "basic/cache": [round(x[1] / y[1], 2) for x, y in zip(b_, c_)]}
C["c10_fig7"] = {
    **f7,
    # 두 칸의 표지 좌표를 소수 넷째 자리에서 맞댄다(축 맞춤의 남은 차는 여섯째 자리)
    "fig7c_equals_fig7d": all(
        [[round(v, 4) for v in p] for p in FIG["fig7c"]["markers"][k]]
        == [[round(v, 4) for v in p] for p in FIG["fig7d"]["markers"][k]]
        for k in FIG["fig7c"]["markers"]),
    "table3_xgb_sec_vs_fig7d_16threads": [0.6841, f7["fig7d"]["cache"][-1], round(0.6841 / f7["fig7d"]["cache"][-1], 2)],
}

# ---------------------------------------------------------------- 셈 11. 그림 9 (근사 알고리즘의 블록 크기)
bs = {"2^12": RED, "2^16": BLUE, "2^20": CYAN, "2^24": MAG}
f9 = {}
for p in ("fig9a", "fig9b"):
    d = {k: [r4(y) for _, y in mk(p, c)] for k, c in bs.items()}
    best = [min(d, key=lambda k: d[k][t]) for t in range(5)]
    f9[p] = {"sec": d, "best_by_thread": best,
             "2^20/2^16": [round(a / b, 2) for a, b in zip(d["2^20"], d["2^16"])],
             "2^24/2^16": [round(a / b, 2) for a, b in zip(d["2^24"], d["2^16"])],
             "2^12/2^16": [round(a / b, 2) for a, b in zip(d["2^12"], d["2^16"])]}
C["c11_fig9"] = f9
C["c11_fig9"]["approx_2^16_vs_exact_cache_16threads_allstate10M"] = [f9["fig9a"]["sec"]["2^16"][-1], f7["fig7a"]["cache"][-1]]

# ---------------------------------------------------------------- 셈 12. 그림 10 과 표 4 (Yahoo LTRC)
xg, pg = mk("fig10", BLUE), mk("fig10", CYAN)
C["c12_fig10"] = {
    "xgb_sec": [r4(y) for _, y in xg],
    "pgbrt_sec": [r4(y) for _, y in pg],
    "pgbrt/xgb": [round(b[1] / a[1], 2) for a, b in zip(xg, pg)],
    "table4_vs_fig10_16threads": {"xgb": [0.826, r4(xg[-1][1])], "pgbrt": [2.576, r4(pg[-1][1])]},
    "table4_over_fig10": {"xgb": r4(0.826 / xg[-1][1]), "pgbrt": r4(2.576 / pg[-1][1])},
}

# ---------------------------------------------------------------- 셈 13. 그림 11 (한 대, 디스크 밖 계산)
basic11, comp11, shard11 = mk("fig11", CYAN), mk("fig11", RED), mk("fig11", BLUE)
C["c13_fig11"] = {
    "x_million": [round(x, 1) for x, _ in shard11],
    "basic": [r4(y) for _, y in basic11],
    "compression": [r4(y) for _, y in comp11],
    "compression+shard": [r4(y) for _, y in shard11],
    "basic/compression": [round(basic11[0][1] / comp11[0][1], 2)],
    "compression/shard": [round(a[1] / b[1], 2) for a, b in zip(comp11, shard11)],
    "sec_per_tree_full_1724M": round(shard11[-1][1], 1),
    "days_for_500_trees_full": round(shard11[-1][1] * 500 / 86400, 1),
    "sec_per_tree_per_million": [round(y / x, 3) for x, y in shard11],
}

# ---------------------------------------------------------------- 셈 14. 그림 12 · 13 (분산)
sa, ha, xa = mk("fig12a", RED), mk("fig12a", CYAN), mk("fig12a", BLUE)
sb, hb, xb = mk("fig12b", RED), mk("fig12b", CYAN), mk("fig12b", BLUE)
m13 = mk("fig13", BLUE)
mach = [round(x) for x, _ in m13]
t13 = [y for _, y in m13]
slope = -(math.log(t13[-1]) - math.log(t13[0])) / (math.log(mach[-1]) - math.log(mach[0]))
C["c14_fig12_fig13"] = {
    "x_million": [round(x, 1) for x, _ in xb],
    "per_iter_spark/xgb": [round(a[1] / b[1], 2) for a, b in zip(sb, xb)],
    "per_iter_h2o/xgb": [round(a[1] / b[1], 2) for a, b in zip(hb, xb)],
    "total_spark/xgb": [round(a[1] / b[1], 2) for a, b in zip(sa, xa)],
    "total_h2o/xgb": [round(a[1] / b[1], 2) for a, b in zip(ha, xa)],
    "xgb_total_minus_10x_iter(loading)": [round(a[1] - 10 * b[1], 1) for a, b in zip(xa, xb)],
    "h2o_total_minus_10x_iter(loading)": [round(a[1] - 10 * b[1], 1) for a, b in zip(ha, hb)],
    "h2o_loading_share": [r4(1 - 10 * b[1] / a[1]) for a, b in zip(ha, hb)],
    "fig13_machines": mach,
    "fig13_sec_per_iter": [round(t, 1) for t in t13],
    "fig13_step_speedups": [round(t13[i] / t13[i + 1], 2) for i in range(3)],
    "fig13_speedup_4to32": round(t13[0] / t13[-1], 2),
    "fig13_loglog_slope": round(slope, 3),
    "fig12b_32machines_1724M_vs_fig13_32": [round(xb[-1][1], 1), round(t13[-1], 1)],
    "fig11_one_machine_1724M_vs_fig13_4": [round(shard11[-1][1], 1), round(t13[0], 1)],
}

# ---------------------------------------------------------------- 셈 15. 1 절 · 6 절의 「열 배」
C["c15_ten_times"] = {
    "vs_sklearn_table3": C["c7_tables"]["t3_sklearn/xgb_time"],
    "vs_rgbm_table3": C["c7_tables"]["t3_rgbm/xgb_time"],
    "vs_pgbrt_table4": C["c7_tables"]["t4_pgbrt/xgb_time"],
    "vs_pgbrt_fig10_range": [min(C["c12_fig10"]["pgbrt/xgb"]), max(C["c12_fig10"]["pgbrt/xgb"])],
}

# ---------------------------------------------------------------- 셈 16. 부록 A 의 가지치기(정리 A.2)를 작은 자료로
# 점 1,000 개, 무게 h = p(1 - p), p = 시그모이드(8x - 4). 처음 요약은 정확(0-근사)하고,
# 알고리즘 4 의 질의로 b + 1 개를 남기면 식 (23) 의 틈이 ω(D)/b 안에 드는지 본다.
import random

rnd = random.Random(20261207)
xs = sorted(rnd.random() for _ in range(1000))
ws = [sig(8 * x - 4) * (1 - sig(8 * x - 4)) for x in xs]
W_all = sum(ws)
rminus, rplus, om = [], [], []
acc = 0.0
for w in ws:
    rminus.append(acc)
    acc += w
    rplus.append(acc)
    om.append(w)


def query(d):  # 알고리즘 4
    k = len(xs)
    if d < 0.5 * (rminus[0] + rplus[0]):
        return 0
    if d >= 0.5 * (rminus[-1] + rplus[-1]):
        return k - 1
    lo = max(i for i in range(k - 1) if 0.5 * (rminus[i] + rplus[i]) <= d)
    i = lo
    if 2 * d < rminus[i] + om[i] + rplus[i + 1] - om[i + 1]:
        return i
    return i + 1


def max_gap(idx):  # 식 (23) 의 왼쪽을 이웃 후보마다, ω(D) 로 나눠서
    idx = sorted(set(idx))
    return max((rplus[b_] - om[b_] - rminus[a_] - om[a_]) / W_all for a_, b_ in zip(idx, idx[1:]))


prune = {}
for b in (10, 20, 50):
    kept = [query((i / b) * W_all) for i in range(b + 1)]
    unweighted = [round(i / b * (len(xs) - 1)) for i in range(b + 1)]  # 무게 없이 개수로 고른 후보
    prune[b] = {"bound_1/b": r4(1 / b), "max_gap_weighted_pick": r4(max_gap(kept)),
                "max_gap_unweighted_pick": r4(max_gap(unweighted)), "distinct_kept": len(set(kept))}
C["c16_prune_theorem_A2"] = {"n": 1000, "h_max_over_min": round(max(ws) / min(ws), 1), "by_b": prune}

(HERE / "checks_xgb.json").write_text(json.dumps(C, ensure_ascii=False, indent=1), encoding="utf-8")


# ================================================================ 내 그림 (SVG)
def svg(path, w, h, body):
    Path(path).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Malgun Gothic, sans-serif" font-size="12">\n<rect width="{w}" height="{h}" fill="white"/>\n'
        + "\n".join(body) + "\n</svg>\n", encoding="utf-8")


# 그림 1: 스레드 수마다 「느린 쪽 / 빠른 쪽」 (로그 축), 원문 문장의 배수를 점선으로
W, H, L, R, T, B = 700, 440, 70, 230, 50, 60
threads = [1, 2, 4, 8, 16]
sx = lambda t: L + math.log2(t) / 4 * (W - L - R)
ymin, ymax = 1, 100
sy = lambda v: H - B - (math.log10(v) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)) * (H - T - B)
series = [
    ("그림 5 성긴 입력 (Allstate-10K)", "#1f4e79", C["c9_fig5"]["basic/sparsity_aware"], 50),
    ("그림 7a 캐시 (Allstate 10M)", "#c55a11", f7["fig7a"]["basic/cache"], 2),
    ("그림 7b 캐시 (Higgs 10M)", "#548235", f7["fig7b"]["basic/cache"], 2),
    ("그림 7c = 7d 캐시 (1M)", "#7f6000", f7["fig7c"]["basic/cache"], None),
    ("그림 10 pGBRT / XGBoost", "#7030a0", C["c12_fig10"]["pgbrt/xgb"], None),
]
body = [f'<text x="{L}" y="22" font-size="14">원문 그림에서 읽은 「느린 쪽 / 빠른 쪽」 시간 비 (스레드 수마다, 로그 축)</text>',
        f'<text x="{L}" y="40" fill="#555">점선: 원문 문장의 배수(그림 5 「50 배 넘게」, 그림 7 「두 배」). 값은 벡터 좌표로 읽었다</text>',
        f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="black"/>',
        f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="black"/>']
for t in threads:
    body.append(f'<line x1="{sx(t):.1f}" y1="{H-B}" x2="{sx(t):.1f}" y2="{H-B+5}" stroke="black"/>'
                f'<text x="{sx(t):.1f}" y="{H-B+20}" text-anchor="middle">{t}</text>')
for v in (1, 2, 5, 10, 20, 50, 100):
    body.append(f'<line x1="{L-5}" y1="{sy(v):.1f}" x2="{L}" y2="{sy(v):.1f}" stroke="black"/>'
                f'<text x="{L-8}" y="{sy(v)+4:.1f}" text-anchor="end">{v}</text>')
for i, (name, col, vals, claim) in enumerate(series):
    pts = [(sx(t), sy(v)) for t, v in zip(threads, vals)]
    body.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
    for (x, y), v in zip(pts, vals):
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/>')
    body.append(f'<text x="{pts[-1][0]+6:.1f}" y="{pts[-1][1]+4:.1f}" font-size="10" fill="{col}">{vals[-1]}</text>'
                f'<text x="{pts[0][0]+6:.1f}" y="{pts[0][1]-7:.1f}" font-size="10" fill="{col}">{vals[0]}</text>')
    if claim:
        body.append(f'<line x1="{L}" y1="{sy(claim):.1f}" x2="{W-R}" y2="{sy(claim):.1f}" stroke="{col}" stroke-dasharray="4 4"/>')
    body.append(f'<rect x="{W-R+15}" y="{T+20+i*22}" width="14" height="4" fill="{col}"/>'
                f'<text x="{W-R+35}" y="{T+26+i*22}" font-size="11">{name}</text>')
body.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-15}" text-anchor="middle">스레드 수</text>')
body.append(f'<text x="18" y="{(T+H-B)/2:.0f}" transform="rotate(-90 18 {(T+H-B)/2:.0f})" text-anchor="middle">시간 비 (배)</text>')
svg(HERE / "fig01_speedup_by_threads.svg", W, H, body)

# 그림 2: 그림 13 의 기계 수 대 반복 시간 (로그 - 로그), 선형 확장 기준선과 그림 12b 의 32 대 점
W, H, L, R, T, B = 620, 420, 80, 40, 50, 60
sx = lambda m: L + (math.log2(m) - 2) / 3 * (W - L - R)
sy = lambda v: H - B - (math.log2(v) - 7) / 4 * (H - T - B)
body = [f'<text x="{L}" y="22" font-size="14">그림 13: Criteo 1.7B, 기계 수 대 반복 한 번 시간 (로그 2 축)</text>',
        f'<text x="{L}" y="40" fill="#555">점선: 4 대 값에서 기계 수에 반비례하는 「선형」 기준. 읽은 기울기 {C["c14_fig12_fig13"]["fig13_loglog_slope"]}</text>',
        f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="black"/>',
        f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="black"/>']
for m in (4, 8, 16, 32):
    body.append(f'<line x1="{sx(m):.1f}" y1="{H-B}" x2="{sx(m):.1f}" y2="{H-B+5}" stroke="black"/>'
                f'<text x="{sx(m):.1f}" y="{H-B+20}" text-anchor="middle">{m}</text>')
for v in (128, 256, 512, 1024, 2048):
    body.append(f'<line x1="{L-5}" y1="{sy(v):.1f}" x2="{L}" y2="{sy(v):.1f}" stroke="black"/>'
                f'<text x="{L-8}" y="{sy(v)+4:.1f}" text-anchor="end">{v}</text>')
lin = [(sx(m), sy(t13[0] * 4 / m)) for m in (4, 32)]
body.append(f'<line x1="{lin[0][0]:.1f}" y1="{lin[0][1]:.1f}" x2="{lin[1][0]:.1f}" y2="{lin[1][1]:.1f}" stroke="#999" stroke-dasharray="4 4"/>'
            f'<text x="{lin[1][0]-4:.1f}" y="{lin[1][1]-8:.1f}" text-anchor="end" fill="#777">선형이면 {t13[0]*4/32:.0f} 초</text>')
pts = [(sx(m), sy(t)) for m, t in zip(mach, t13)]
body.append('<polyline fill="none" stroke="#1f4e79" stroke-width="2" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
for (x, y), t in zip(pts, t13):
    body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#1f4e79"/><text x="{x+6:.1f}" y="{y-6:.1f}" font-size="10">{t:.0f}</text>')
x12, y12 = sx(32), sy(xb[-1][1])
body.append(f'<rect x="{x12-4:.1f}" y="{y12+6:.1f}" width="8" height="8" fill="#c55a11"/>'
            f'<text x="{x12-8:.1f}" y="{y12+20:.1f}" text-anchor="end" font-size="10" fill="#c55a11">그림 12b 의 32 대 · 1,724M: {xb[-1][1]:.0f} 초</text>')
body.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-15}" text-anchor="middle">기계 수 (m3.2xlarge)</text>')
body.append(f'<text x="18" y="{(T+H-B)/2:.0f}" transform="rotate(-90 18 {(T+H-B)/2:.0f})" text-anchor="middle">반복 한 번 (초)</text>')
svg(HERE / "fig02_fig13_machine_scaling.svg", W, H, body)

print(json.dumps(C, ensure_ascii=False, indent=1))
