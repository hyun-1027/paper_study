"""Friedman (2001) 노트의 책상 셈과 내 그림 셋.

사용: python make_figures.py   (먼저 read_figures.py 를 돌려 figures_gbm.json 을 만든다)
결과: checks_gbm.json, fig01_table1_nu_vs_best_M.svg, fig02_fig1_overfit_after_best.svg,
      fig03_table2_linear_importance.svg
표준 라이브러리만 쓴다. 표 숫자는 원문 게재판(Annals of Statistics 29(5))에서 옮겼다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_gbm.json").read_text(encoding="utf-8"))
C = {}

# ---------------------------------------------------------------- 셈 1. 유사 응답과 뉴턴 걸음 (식 22 · 23 · 31 · 32)
def logistic_loss(y, F):
    return math.log(1 + math.exp(-2 * y * F))


def num_d(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def num_d2(f, x, h=1e-4):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


rows = []
for y in (1, -1):
    for F in (-1.5, -0.3, 0.0, 0.4, 2.0):
        yt = 2 * y / (1 + math.exp(2 * y * F))                      # 식 (22)
        g = -num_d(lambda u: logistic_loss(y, u), F)
        h_formula = abs(yt) * (2 - abs(yt))                          # 알고리즘 5 의 분모
        h_num = num_d2(lambda u: logistic_loss(y, u), F)
        rows.append(dict(y=y, F=F, pseudo=round(yt, 6), minus_grad_numeric=round(g, 6),
                         hess_formula=round(h_formula, 6), hess_numeric=round(h_num, 6)))
C["c1_two_class_pseudo_and_hessian"] = dict(
    rows=rows,
    max_abs_diff_pseudo=max(abs(r["pseudo"] - r["minus_grad_numeric"]) for r in rows),
    max_abs_diff_hess=max(abs(r["hess_formula"] - r["hess_numeric"]) for r in rows),
)

# 알고리즘 5 의 초기값이 손실을 최소로 하는가
n_pos, n_neg = 60, 40
ybar = (n_pos - n_neg) / (n_pos + n_neg)
F0 = 0.5 * math.log((1 + ybar) / (1 - ybar))
tot = lambda F: n_pos * logistic_loss(1, F) + n_neg * logistic_loss(-1, F)
grid = [i / 10000 for i in range(-10000, 10001)]
F0_grid = min(grid, key=tot)
C["c1_alg5_initial_value"] = dict(n_pos=n_pos, n_neg=n_neg, ybar=ybar, F0_formula=round(F0, 5), F0_grid=F0_grid)

# K = 2 에서 알고리즘 6 의 마디 갱신이 알고리즘 5 와 같은가: 한 마디의 표본 다섯
node = [(1, 0.3), (1, -0.2), (-1, 0.1), (1, 0.8), (-1, -0.5)]   # (y in {-1,1}, F = F_1 = F 의 2 부류 판)
# 알고리즘 5
yt5 = [2 * y / (1 + math.exp(2 * y * F)) for y, F in node]
g5 = sum(yt5) / sum(abs(t) * (2 - abs(t)) for t in yt5)
# 알고리즘 6, K = 2: F_1 = F, F_2 = -F (식 29 의 대칭 꼴), p_1 = e^{F1}/(e^{F1}+e^{F2})
K = 2
yt6 = []
for y, F in node:
    p1 = math.exp(F) / (math.exp(F) + math.exp(-F))
    yt6.append((1 if y == 1 else 0) - p1)
g6 = (K - 1) / K * sum(yt6) / sum(abs(t) * (1 - abs(t)) for t in yt6)
# LogitBoost(식 33 · 34)의 가중 평균
num, den = 0.0, 0.0
for (y, F), t in zip(node, yt6):
    p1 = math.exp(F) / (math.exp(F) + math.exp(-F))
    w = p1 * (1 - p1)
    z = (K - 1) / K * t / w
    num += w * z
    den += w
C["c1_K2_equivalence"] = dict(
    node=node, gamma_alg5=round(g5, 6), gamma_alg6_K2=round(g6, 6), gamma_logitboost=round(num / den, 6),
    pseudo_ratio_alg5_over_alg6=[round(a / b, 6) for a, b in zip(yt5, yt6)],
    note="갱신 값은 셋이 같다. 다른 것은 초기값이다: 알고리즘 5 는 F0 = 0.5 log((1+ybar)/(1-ybar)), 알고리즘 6 은 0",
    F0_alg5_if_ybar_0_2=round(0.5 * math.log(1.2 / 0.8), 5),
)

# ---------------------------------------------------------------- 셈 2. LAD 줄 찾기 (식 14) 의 가중 가운데 값
res = [1.2, -0.4, 0.7, 2.5, -1.1, 0.3]
h = [0.5, -1.0, 0.8, 1.5, -0.6, 0.2]
ratios = sorted(((r / hh, abs(hh)) for r, hh in zip(res, h)))
half = sum(w for _, w in ratios) / 2
acc = 0
for v, w in ratios:
    acc += w
    if acc >= half:
        wmed = v
        break
obj = lambda rho: sum(abs(r - rho * hh) for r, hh in zip(res, h))
rho_grid = min((i / 1000 for i in range(-5000, 5001)), key=obj)
C["c2_lad_weighted_median"] = dict(residuals=res, h=h, weighted_median=round(wmed, 4), grid_argmin=rho_grid,
                                   obj_at_wmed=round(obj(wmed), 4), obj_at_grid=round(obj(rho_grid), 4))

# ---------------------------------------------------------------- 셈 3. M TreeBoost 의 한 걸음 근사
r_node = [0.1, -0.3, 0.2, 0.05, 4.0, -0.15, 0.4, -2.5]
delta = 0.5
med = sorted(r_node)[len(r_node) // 2 - 1: len(r_node) // 2 + 1]
med = sum(med) / 2
sgn = lambda x: (x > 0) - (x < 0)
g_approx = med + sum(sgn(r - med) * min(delta, abs(r - med)) for r in r_node) / len(r_node)
huber = lambda r: 0.5 * r * r if abs(r) <= delta else delta * (abs(r) - delta / 2)
g_exact = min((i / 10000 for i in range(-20000, 20001)), key=lambda g: sum(huber(r - g) for r in r_node))
mean_r = sum(r_node) / len(r_node)
C["c3_huber_one_step"] = dict(residuals=r_node, delta=delta, median=med, one_step=round(g_approx, 4),
                              exact=g_exact, mean=round(mean_r, 4),
                              loss_one_step=round(sum(huber(r - g_approx) for r in r_node), 5),
                              loss_exact=round(sum(huber(r - g_exact) for r in r_node), 5))

# ---------------------------------------------------------------- 셈 4. 무작위 목표 함수의 n_l 기댓값 (6.1 절)
lam = 2.0
n = 10
# n_l = floor(1.5 + r), r ~ Exp(평균 2). n 개를 넘을 수 없으니 n 에서 자른다.
def p_ge(k):  # P(floor(1.5 + r) >= k)
    return 1.0 if k <= 1 else math.exp(-(k - 1.5) / lam)
E_floor_uncapped = sum(p_ge(k) for k in range(1, 400))
E_floor_capped = sum(p_ge(k) for k in range(1, n + 1))
pmf = {k: p_ge(k) - (p_ge(k + 1) if k < n else 0.0) for k in range(1, n + 1)}
C["c4_random_target_nl"] = dict(
    E_floor_1p5_plus_r=round(E_floor_uncapped, 4), E_capped_at_10=round(E_floor_capped, 4),
    E_without_floor=1.5 + lam,
    pmf={k: round(v, 4) for k, v in pmf.items()},
    P_le_2=round(pmf[1] + pmf[2], 4), P_le_3=round(pmf[1] + pmf[2] + pmf[3], 4), P_ge_5=round(p_ge(5), 4),
    P_nl_1=round(pmf[1], 4),
)

# ---------------------------------------------------------------- 셈 5. 표 1 의 nu-M
T1 = {  # nu: (LS M, LS, LAD M, LAD, dev M, dev, err M, err)
    1.0: (15, .48, 19, .57, 20, .60, 436, .111),
    0.5: (43, .40, 19, .44, 80, .50, 371, .106),
    0.25: (77, .34, 84, .38, 310, .46, 967, .099),
    0.125: (146, .32, 307, .35, 570, .45, 580, .098),
    0.06: (326, .32, 509, .35, 1000, .44, 994, .094),
    0.03: (855, .32, 937, .35, 1000, .45, 979, .097),
}
cols = ["LS", "LAD", "dev", "err"]
prod = {c: {nu: round(nu * v[2 * i], 2) for nu, v in T1.items()} for i, c in enumerate(cols)}
best = {c: min(v[2 * i + 1] for v in T1.values()) for i, c in enumerate(cols)}
gain = {c: round(1 - best[c] / T1[1.0][2 * i + 1], 4) for i, c in enumerate(cols)}
C["c5_table1"] = dict(nu_times_bestM=prod, best_value=best, reduction_from_nu1_to_best=gain,
                      boundary_M1000=[(nu, c) for nu, v in T1.items() for i, c in enumerate(cols) if v[2 * i] >= 994])

# ---------------------------------------------------------------- 셈 6. 그림 1 을 읽은 값
F1 = FIG["fig1"]
nus = [1.0, 0.25, 0.125, 0.06]
panel_col = {"LS_abs_error": 1, "LAD_abs_error": 3, "L2_deviance": 5, "L2_error_rate": 7}
end = {}
for p, ci in panel_col.items():
    vals = F1[p]["values_at_M"]["990"]
    if len(vals) >= 4:
        top4 = sorted(vals, reverse=True)
        # 원 4 개를 위에서부터 nu = 1.0, 0.25, 0.125, 0.06 으로 둔다(그림 1 설명). 덩어리가 5 개면 아래 둘을 한 곡선의 두 조각으로 본다
        if len(top4) == 5:
            top4 = top4[:3] + [round((top4[3] + top4[4]) / 2, 4)]
        end[p] = {nu: dict(read_at_990=v, table_best=T1[nu][ci], rise_after_best=round(v - T1[nu][ci], 4))
                  for nu, v in zip(nus, top4)}
    else:
        end[p] = dict(read_at_990=vals, note="곡선 둘이 겹쳐 덩어리가 넷보다 적다")
sec10 = {}
for p, ci in panel_col.items():
    best_all = min(T1[nu][ci] for nu in nus)
    low20 = min(F1[p]["values_at_M"]["20"])
    sec10[p] = dict(lowest_curve_at_M20=low20, best_in_table_for_fig1_nus=best_all,
                    ratio=round(low20 / best_all, 3), within_10pct=low20 <= 1.1 * best_all)
# 그림 1 LS 칸에서 가장 낮은 곡선이 처음 1.1 x 최적값 아래로 드는 M
first_M = {}
for p, ci in panel_col.items():
    best_all = min(T1[nu][ci] for nu in nus)
    hit = [M for M, v in F1[p]["lower_envelope"] if v <= 1.1 * best_all]
    first_M[p] = dict(threshold=round(1.1 * best_all, 4), first_M=min(hit) if hit else None)
C["c6_fig1"] = dict(right_end=end, section10_claim_M20=sec10, first_listed_M_within_10pct=first_M,
                    lower_envelope_min=FIG["fig1"][p]["lower_envelope_min"] if False else
                    {p: F1[p]["lower_envelope_min"] for p in panel_col},
                    read_error_y={p: round(2 * F1[p]["y_unit_per_px"], 5) for p in panel_col})

# ---------------------------------------------------------------- 셈 7. 6.2 절의 세기와 그림 2
f2 = FIG["fig2"]
def rng(b):
    lo, hi = min(b["lines"] + [b["q1"]]), max(b["lines"] + [b["q3"]])
    return round(lo, 3), round(hi, 3), round(hi / lo, 3)
C["c7_section62"] = dict(
    normal_best_counts=dict(LS=73, M=27, LAD=100 - 73 - 27),
    slash_best_counts=dict(LAD=32, M=68, LS=100 - 32 - 68),
    LS_mean_excess_on_its_27_losses_at_least=round(0.2 * 100 / 27, 3),
    M_mean_excess_on_its_73_losses=round(0.9 * 100 / 73, 3),
    LS_slash_mean_ratio=4.646, ln_of_mean_ratio=round(math.log(4.646), 3),
    LS_slash_median_log_ratio_read=f2["slash_log_ratio"]["boxes"]["LS"]["median"],
    exp_of_median=round(math.exp(f2["slash_log_ratio"]["boxes"]["LS"]["median"]), 3),
    normal_range={k: rng(b) for k, b in f2["normal_error"]["boxes"].items()},
    slash_LS_median_read=f2["slash_error"]["boxes"]["LS"]["median"],
)

# ---------------------------------------------------------------- 셈 8. 그림 3 (MARS)
f3 = FIG["fig3"]
C["c8_fig3"] = dict(
    abs_range={k: rng(b) for k, b in f3["abs_error"]["boxes"].items()},
    rms_over_abs_median={k: round(f3["rms_error"]["boxes"][k]["median"] / f3["abs_error"]["boxes"][k]["median"], 3)
                         for k in ("LS_TreeBoost", "MARS")},
    rms_ratio_LS=f3["rms_ratio"]["boxes"]["LS_TreeBoost"],
    rms_ratio_MARS_min=min(f3["rms_ratio"]["boxes"]["MARS"]["lines"] + [f3["rms_ratio"]["boxes"]["MARS"]["q1"]]),
)

# ---------------------------------------------------------------- 셈 9. 그림 4 · 5 (다섯 부류)
f4, f5 = FIG["fig4"], FIG["fig5"]
C["c9_fig4_5"] = dict(
    fig4_error_median={k: b["median"] for k, b in f4["error_rate"]["boxes"].items()},
    fig5_error_median={k: b["median"] for k, b in f5["error_rate"]["boxes"].items()},
    LK_same_in_both=dict(fig4=f4["error_rate"]["boxes"]["LK_TreeBoost"], fig5=f5["error_rate"]["boxes"]["LK_TreeBoost"]),
    fig4_ratio_median={k: b["median"] for k, b in f4["ratio"]["boxes"].items()},
    fig4_ada_min_ratio=min(f4["ratio"]["boxes"]["AdaBoost"]["lines"] + [f4["ratio"]["boxes"]["AdaBoost"]["q1"]]),
    fig5_ratio_median={k: b["median"] for k, b in f5["ratio"]["boxes"].items()},
    text_means_fig4=dict(LK=0.6, LogitBoost=3.5, AdaBoost=15),
    text_means_fig5=dict(LK=2.3, LogitBoost=0.5, AdaBoost=3.9),
    best_counts_fig4=dict(LK=78, LogitBoost=21, tie=1, AdaBoost=0),
)

# ---------------------------------------------------------------- 셈 10. 그림 6 (나무 크기 J)
f6 = FIG["fig6"]
C["c10_fig6"] = dict(
    abs={k: dict(min=min(b["lines"]), q1=b["q1"], median=b["median"], q3=b["q3"], max=max(b["lines"]))
         for k, b in f6["abs_error"]["boxes"].items()},
    ratio_median={k: b["median"] for k, b in f6["ratio"]["boxes"].items()},
    text_mean_excess=dict(J2=23.2, J3=16.4, J6=2.4, J11=2.2, J21=3.7),
    best_counts=dict(J2=8, J3=2, J6=30, J11=31, J21=29),
    best_counts_sum=8 + 2 + 30 + 31 + 29,
)

# ---------------------------------------------------------------- 셈 11. 표 2 (선형 목표의 중요도)
T2 = {10: (100.0, 0.0), 9: (90.3, 4.3), 8: (80.0, 4.1), 7: (69.8, 3.9), 6: (62.1, 2.3),
      5: (51.7, 2.0), 4: (40.3, 4.2), 3: (31.3, 2.9), 2: (22.2, 2.8), 1: (13.0, 3.2)}
t2 = {}
for j, (m, sd) in T2.items():
    truth = 10.0 * j
    se = sd / math.sqrt(10)
    t2[j] = dict(truth=truth, mean=m, diff=round(m - truth, 2), se=round(se, 3),
                 diff_over_se=(round((m - truth) / se, 2) if se > 0 else None))
C["c11_table2"] = dict(rows=t2, note="참값은 식 (47) |a_j| 를 가장 큰 것 100 에 맞춘 10j. 식 (43) 을 그대로 쓰면 |a_j| sqrt(c) 라 상수 배만 다르다")

# ---------------------------------------------------------------- 셈 12. 그림 7 · 10 · 12 의 중요도를 제곱 몫으로
def shares(vals):
    s2 = sum(v * v for v in vals.values())
    out = {k: round(v * v / s2, 4) for k, v in vals.items()}
    cum, acc = [], 0
    for k, v in sorted(out.items(), key=lambda t: -t[1]):
        acc += v
        cum.append((k, round(acc, 4)))
    return out, cum
C["c12_importance_shares"] = {}
for key in ("fig7", "fig10", "fig12"):
    sh, cum = shares(FIG[key]["values"])
    C["c12_importance_shares"][key] = dict(values=FIG[key]["values"], squared_share=sh, cumulative=cum,
                                           read_error=round(100 * 3 / FIG[key]["px_per_100"], 3))

# ---------------------------------------------------------------- 셈 13. 표 3 · 5
T3 = {2: (.58, .57, .57), 3: (.48, .47, .46), 4: (.49, .45, .45), 6: (.48, .44, .43), 11: (.47, .44, .43), 21: (.46, .43, .43)}
T5 = {2: (.60, .63, .61), 3: (.60, .62, .59), 4: (.59, .59, .59), 6: (.59, .58, .59), 11: (.59, .57, .58), 21: (.59, .58, .58)}
def tab(T):
    best_all = min(min(v) for v in T.values())
    return dict(best_all=best_all,
                per_J_over_best={J: [round(x / best_all - 1, 4) for x in v] for J, v in T.items()},
                per_method_best={m: min(v[i] for v in T.values()) for i, m in enumerate(("LS", "LAD", "M"))},
                range_all=(best_all, max(max(v) for v in T.values())))
C["c13_tables3_5"] = dict(
    garnet=tab(T3), demographic=tab(T5),
    test_sizes=dict(garnet=round(13317 / 3), demographic=round(9409 / 3)),
    garnet_J3_M_over_best_M=round(.46 / .43 - 1, 4), garnet_J3_LS_over_best_LS=round(.48 / .46 - 1, 4),
    garnet_J3_LS_over_best_all=round(.48 / .43 - 1, 4),
)

# ---------------------------------------------------------------- 셈 14. 계산 시간과 신호 대 잡음
C["c14_misc"] = dict(
    garnet_seconds=20, M=500, sec_per_tree=20 / 500,
    sec_per_tree_per_1000_obs=round(20 / 500 / (13317 * 2 / 3 / 1000), 5),
    snr_section5="E|eps| = 0.5 E|F* - median F*|  -> 2/1",
    snr_section62="E|eps| = E|F* - median F*|  -> 1/1",
)

(HERE / "checks_gbm.json").write_text(json.dumps(C, ensure_ascii=False, indent=1), encoding="utf-8")


# ================================================================ 내 그림 (SVG)
def svg(path, w, h, body):
    Path(path).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Malgun Gothic, sans-serif" font-size="12">\n<rect width="{w}" height="{h}" fill="white"/>\n'
        + "\n".join(body) + "\n</svg>\n", encoding="utf-8")


COL = {"LS": "#1f4e79", "LAD": "#c55a11", "dev": "#548235", "err": "#7f6000"}
NAME = {"LS": "LS 절댓값 오차", "LAD": "LAD 절댓값 오차", "dev": "L2 −2 로그 우도", "err": "L2 오분류율"}

# 그림 1: nu 대 가장 좋은 M (로그 - 로그), nu x M = 15 · 30 기준선
W, H, L, R, T, B = 640, 420, 70, 170, 40, 60
def lx(nu): return L + (math.log10(nu) - math.log10(0.02)) / (math.log10(1.5) - math.log10(0.02)) * (W - L - R)
def ly(M): return H - B - (math.log10(M) - 1) / (math.log10(1500) - 1) * (H - T - B)
body = [f'<text x="{L}" y="22" font-size="14">표 1: 수축 ν 마다 가장 좋은 반복 수 M (로그 축, 원문 표 1 의 숫자)</text>',
        f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="black"/>',
        f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="black"/>']
for nu in (0.03, 0.06, 0.125, 0.25, 0.5, 1.0):
    body.append(f'<line x1="{lx(nu):.1f}" y1="{H-B}" x2="{lx(nu):.1f}" y2="{H-B+5}" stroke="black"/>'
                f'<text x="{lx(nu):.1f}" y="{H-B+20}" text-anchor="middle">{nu}</text>')
for M in (10, 30, 100, 300, 1000):
    body.append(f'<line x1="{L-5}" y1="{ly(M):.1f}" x2="{L}" y2="{ly(M):.1f}" stroke="black"/>'
                f'<text x="{L-8}" y="{ly(M)+4:.1f}" text-anchor="end">{M}</text>')
for k in (15, 30):
    pts = [(nu, k / nu) for nu in (0.02, 1.5) if 10 <= k / nu <= 1500]
    a, b = (0.02 if k / 0.02 <= 1500 else k / 1500), 1.5
    body.append(f'<line x1="{lx(a):.1f}" y1="{ly(k/a):.1f}" x2="{lx(b):.1f}" y2="{ly(k/b):.1f}" stroke="#999" stroke-dasharray="4 4"/>'
                f'<text x="{lx(1.0)+4:.1f}" y="{ly(k/1.0)-4:.1f}" fill="#777">ν·M = {k}</text>')
body.append(f'<line x1="{L}" y1="{ly(1000):.1f}" x2="{W-R}" y2="{ly(1000):.1f}" stroke="#bbb"/>'
            f'<text x="{W-R-4}" y="{ly(1000)-5:.1f}" text-anchor="end" fill="#777">M = 1000 (실험 끝)</text>')
for i, c in enumerate(cols):
    pts = [(lx(nu), ly(v[2 * i])) for nu, v in sorted(T1.items())]
    body.append(f'<polyline fill="none" stroke="{COL[c]}" stroke-width="2" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
    for x, y in pts:
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{COL[c]}"/>')
    body.append(f'<rect x="{W-R+15}" y="{T+20+i*22}" width="14" height="4" fill="{COL[c]}"/>'
                f'<text x="{W-R+35}" y="{T+26+i*22}">{NAME[c]}</text>')
body.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-12}" text-anchor="middle">수축 ν</text>')
body.append(f'<text x="18" y="{(T+H-B)/2:.0f}" transform="rotate(-90 18 {(T+H-B)/2:.0f})" text-anchor="middle">가장 좋은 M</text>')
svg(HERE / "fig01_table1_nu_vs_best_M.svg", W, H, body)

# 그림 2: 그림 1 오른쪽 끝(M = 990)에서 읽은 값 − 표 1 의 가장 좋은 값
W, H = 640, 360
L, R, T, B = 80, 30, 50, 70
panels = [p for p in panel_col if isinstance(end[p], dict) and 1.0 in end[p]]
maxv = max(end[p][nu]["rise_after_best"] / min(T1[n][panel_col[p]] for n in nus) for p in panels for nu in nus)
body = [f'<text x="{L}" y="22" font-size="14">그림 1 의 과적합 폭: M = 990 의 값이 표 1 의 가장 좋은 값보다 몇 % 높은가</text>',
        f'<text x="{L}" y="40" fill="#555">(내가 픽셀로 읽은 값. 분모는 같은 칸 네 ν 의 가장 좋은 값이 아니라 그 ν 자신의 가장 좋은 값)</text>']
gw = (W - L - R) / len(panels)
bw = gw / 6
ymax = 0.0
vals = {}
for p in panels:
    for nu in nus:
        v = end[p][nu]["rise_after_best"] / T1[nu][panel_col[p]] * 100
        vals[(p, nu)] = v
        ymax = max(ymax, v)
ymax = math.ceil(ymax / 10) * 10
sy = lambda v: H - B - v / ymax * (H - T - B)
body.append(f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="black"/><line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="black"/>')
for t in range(0, int(ymax) + 1, 10):
    body.append(f'<line x1="{L-5}" y1="{sy(t):.1f}" x2="{L}" y2="{sy(t):.1f}" stroke="black"/><text x="{L-8}" y="{sy(t)+4:.1f}" text-anchor="end">{t}%</text>')
shade = {1.0: "#222", 0.25: "#666", 0.125: "#999", 0.06: "#ccc"}
pname = {"LS_abs_error": "LS", "LAD_abs_error": "LAD", "L2_deviance": "L2 −2 로그 우도"}
for gi, p in enumerate(panels):
    x0 = L + gi * gw + bw
    for k, nu in enumerate(nus):
        v = vals[(p, nu)]
        body.append(f'<rect x="{x0+k*bw:.1f}" y="{sy(max(v,0)):.1f}" width="{bw*0.85:.1f}" height="{abs(sy(0)-sy(abs(v))):.1f}" fill="{shade[nu]}"/>'
                    f'<text x="{x0+k*bw+bw*0.42:.1f}" y="{sy(max(v,0))-4:.1f}" text-anchor="middle" font-size="10">{v:.0f}</text>')
    body.append(f'<text x="{x0+2*bw:.1f}" y="{H-B+18}" text-anchor="middle">{pname.get(p,p)}</text>')
for k, nu in enumerate(nus):
    body.append(f'<rect x="{L+10+k*110}" y="{H-28}" width="12" height="12" fill="{shade[nu]}"/><text x="{L+28+k*110}" y="{H-18}">ν = {nu}</text>')
svg(HERE / "fig02_fig1_overfit_after_best.svg", W, H, body)

# 그림 3: 표 2 의 평균 ± 2 표준 오차 대 참값 10j
W, H, L, R, T, B = 560, 420, 70, 30, 50, 60
sx = lambda j: L + (j - 0.5) / 10 * (W - L - R)
sy = lambda v: H - B - v / 105 * (H - T - B)
body = [f'<text x="{L}" y="22" font-size="14">표 2: 선형 목표에서 추정한 중요도 (평균 ± 2 표준 오차, 10 번) 와 참값 10j</text>',
        f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="black"/><line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="black"/>']
for v in range(0, 101, 20):
    body.append(f'<line x1="{L-5}" y1="{sy(v):.1f}" x2="{L}" y2="{sy(v):.1f}" stroke="black"/><text x="{L-8}" y="{sy(v)+4:.1f}" text-anchor="end">{v}</text>')
for j in range(1, 11):
    m, sd = T2[j]
    se = sd / math.sqrt(10)
    x = sx(j)
    body.append(f'<line x1="{x-12:.1f}" y1="{sy(10*j):.1f}" x2="{x+12:.1f}" y2="{sy(10*j):.1f}" stroke="#c00" stroke-width="2"/>')
    body.append(f'<line x1="{x:.1f}" y1="{sy(m-2*se):.1f}" x2="{x:.1f}" y2="{sy(m+2*se):.1f}" stroke="#1f4e79"/>'
                f'<circle cx="{x:.1f}" cy="{sy(m):.1f}" r="3.5" fill="#1f4e79"/>'
                f'<text x="{x:.1f}" y="{H-B+18}" text-anchor="middle">{j}</text>')
    body.append(f'<text x="{x+6:.1f}" y="{sy(m)-6:.1f}" font-size="10" fill="#1f4e79">{m-10*j:+.1f}</text>')
body.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-15}" text-anchor="middle">변수 j (참 계수 |a_j| = j)</text>')
LY = H - B - 70
body.append(f'<line x1="{W-250}" y1="{LY}" x2="{W-230}" y2="{LY}" stroke="#c00" stroke-width="2"/><text x="{W-225}" y="{LY+4}">참값 10j</text>'
            f'<circle cx="{W-240}" cy="{LY+20}" r="3.5" fill="#1f4e79"/><text x="{W-225}" y="{LY+24}">원문 평균 (숫자는 평균 − 참값)</text>')
svg(HERE / "fig03_table2_linear_importance.svg", W, H, body)

print(json.dumps(C, ensure_ascii=False, indent=1))
