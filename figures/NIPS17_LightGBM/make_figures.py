"""LightGBM(NIPS 2017) 노트의 책상 셈과 내 그림 셋.

사용: python make_figures.py   (먼저 read_figures.py 를 돌려 figures_lgb.json 을 만든다)
결과: checks_lgb.json, fig01_speedup_by_baseline.svg, fig02_letor_first_iterations.svg, fig03_selection_weights.svg
numpy 와 표준 라이브러리만 쓴다. 표 숫자는 원문(본문 표 2 ~ 4, 보충 표 1 ~ 6)에서 옮겼다.
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_lgb.json").read_text(encoding="utf-8"))
C = {}


def r(x, k=4):
    return round(float(x), k)


DS = ["Allstate", "Flight", "LETOR", "KDD10", "KDD12"]
T2 = {  # 표 2: xgb_exa, xgb_his, lgb_baseline, EFB_only, LightGBM
    "Allstate": (10.85, 2.63, 6.07, 0.71, 0.28),
    "Flight": (5.94, 1.05, 1.39, 0.27, 0.22),
    "LETOR": (5.55, 0.63, 0.49, 0.46, 0.31),
    "KDD10": (108.27, None, 39.85, 6.33, 2.85),
    "KDD12": (191.99, None, 168.26, 20.23, 12.67),
}
NDATA = {"Allstate": 12e6, "Flight": 10e6, "LETOR": 2e6, "KDD10": 19e6, "KDD12": 119e6}
NFEAT = {"Allstate": 4228, "Flight": 700, "LETOR": 136, "KDD10": 29e6, "KDD12": 54e6}
AB = {"Allstate": (.05, .05), "Flight": (.1, .1), "LETOR": (.1, .1), "KDD10": (.05, .05), "KDD12": (.05, .05)}
LR = {"Allstate": .02, "Flight": .1, "LETOR": .05, "KDD10": .1, "KDD12": .1}
ROUND = {"Allstate": 500, "Flight": 1000, "LETOR": 1000, "KDD10": 100, "KDD12": 100}

# ------------------------------------------------ 셈 1. 표 2 의 배수를 분모 셋으로
c1 = {}
for d in DS:
    e, h, b, f, l = T2[d]
    c1[d] = {"xgb_exa/lgbm": r(e / l, 2), "xgb_his/lgbm": r(h / l, 2) if h else None, "baseline/lgbm": r(b / l, 2),
             "baseline/xgb_his": r(b / h, 2) if h else None, "EFB: baseline/EFB_only": r(b / f, 2), "GOSS: EFB_only/lgbm": r(f / l, 2)}
for key in ("baseline/lgbm", "EFB: baseline/EFB_only", "GOSS: EFB_only/lgbm"):
    v = [c1[d][key] for d in DS]
    c1["geo_mean " + key] = r(math.exp(sum(map(math.log, v)) / 5), 2)
c1["GOSS mean"] = r(sum(c1[d]["GOSS: EFB_only/lgbm"] for d in DS) / 5, 2)
C["c1_table2"] = c1

# ------------------------------------------------ 셈 2. 처음 1 / learning_rate 번을 GOSS 없이 돈다면
c2 = {}
for d in DS:
    f, l = T2[d][3], T2[d][4]
    a, b = AB[d]
    w = int(1 / LR[d] + 1e-9)
    n = ROUND[d]
    rest = (l * n - f * w) / (n - w)
    c2[d] = {"warmup_iters": w, "rounds": n, "warmup_share": r(w / n, 3),
             "goss_iter_sec": r(rest, 3), "GOSS_speedup_after_warmup": r(f / rest, 2),
             "data_share_nominal": a + b, "data_share_with_warmup": r(w / n + (1 - w / n) * (a + b), 3),
             "time_not_reduced_share": r((rest / f - (a + b)) / (1 - a - b), 3)}
C["c2_warmup"] = c2

# ------------------------------------------------ 셈 3. 그림에서 처음 몇 번이 겹치는가
CUR = {"Allstate": "supp_fig1_allstate", "Flight": "main_fig1_flight", "LETOR": "main_fig2_letor",
       "KDD10": "supp_fig4_kdd10", "KDD12": "supp_fig5_kdd12"}


def curve(d, m):
    return [tuple(p) for p in FIG[CUR[d]]["curves"][m]]


def at_time(cv, t):
    prev = None
    for x, y in cv:
        if x >= t:
            if prev is None:
                return None
            return prev[1] + (y - prev[1]) * (t - prev[0]) / (x - prev[0])
        prev = (x, y)
    return None


def time_to(cv, v):
    prev = None
    for x, y in cv:
        if y >= v:
            if prev is None or y == prev[1]:
                return x
            return prev[0] + (x - prev[0]) * (v - prev[1]) / (y - prev[1])
        prev = (x, y)
    return None


c3 = {}
for d in DS:
    L, B = curve(d, "LightGBM"), curve(d, "lgb_baseline")
    same = 0
    last = None
    for x, y in L:
        m = [bx for bx, by in B if abs(by - y) <= 1.5e-5]
        if not m:
            break
        same += 1
        last = (x, m[0], y)
    c3[d] = {"same_first_points": same, "last_same (t_lgbm, t_base, y)": last}
# KDD10: LightGBM 의 걸음(초). 한 번에 6 초 안팎에서 2.8 초 안팎으로 바뀌는 자리
k = curve("KDD10", "LightGBM")
c3["KDD10_steps"] = [r(q[0] - p[0], 2) for p, q in zip(k, k[1:])][:14]
c3["KDD10_times"] = [p[0] for p in k][:15]
c3["allstate_lgbm_sec_per_iter_after_50"] = r((149.52 - 43.77) / 450, 3)
c3["KDD10_lgbm_at_100x2.85s"] = r(at_time(k, 285), 5)
c3["KDD12_lgbm_at_100x12.67s"] = r(at_time(curve("KDD12", "LightGBM"), 1267), 5)
C["c3_warmup_in_figures"] = c3

# ------------------------------------------------ 셈 4. 곡선: 같은 값에 닿는 시간, 수렴
TARGET = {"Allstate": (.600, .605, .609), "Flight": (.75, .76, .77, .78), "LETOR": (.48, .50, .52, .525), "KDD10": (.77, .78, .785), "KDD12": (.69, .695, .70, .7045)}
c4 = {}
for d in DS:
    cs = FIG[CUR[d]]["curves"]
    row = {}
    for v in TARGET[d]:
        t = {m: time_to([tuple(p) for p in cs[m]], v) for m in cs}
        row[str(v)] = {m: (r(x, 1) if x else None) for m, x in t.items()}
        row[str(v)]["baseline/lgbm"] = r(t["lgb_baseline"] / t["LightGBM"], 2) if t["lgb_baseline"] else None
    c4[d] = row
    c4[d]["end"] = {m: cs[m][-1] for m in cs}
    c4[d]["monotone"] = all(b[1] >= a[1] for m in cs for a, b in zip(cs[m], cs[m][1:]))
c4["flight_xgb_exa_flat_iters"] = r(1077.46 / 5.94, 1)
c4["flight_xgb_his_flat_iters"] = r(1048.92 / 1.05, 1)
c4["kdd10_lgbm_end_iters"] = r(3999 / 2.85, 0)
c4["kdd12_lgbm_flat_iters"] = r(12607 / 12.67, 0)
c4["kdd10_after100_gain"] = r(FIG[CUR["KDD10"]]["curves"]["LightGBM"][-1][1] - .78732, 5)
c4["kdd12_after100_gain"] = r(FIG[CUR["KDD12"]]["curves"]["LightGBM"][-1][1] - .7051, 5)
# 곡선이 마지막으로 오른 시각 / 반복 수 = 번당 시간의 아래 끝. 표 2 와 견준다
c4["sec_per_iter figure / table"] = {
    nm: [r(t / n, 3), tb, r(t / n / tb, 2)] for nm, t, n, tb in (
        ("Allstate LightGBM", 149.52, 500, .28), ("Allstate baseline", 3367.0, 500, 6.07), ("Allstate xgb_his", 1601.39, 500, 2.63),
        ("Flight LightGBM", 233.13, 1000, .22), ("Flight xgb_his", 1048.92, 1000, 1.05),
        ("KDD12 baseline", 16377.02, 100, 168.26), ("KDD12 xgb_exa", 19007.73, 100, 191.99))}
c4["allstate same AUC 0.59849: iteration"] = {"LightGBM": r(50 + (51.47 - 43.77) / .235, 0), "lgb_baseline": r(1029.09 / 6.8, 0)}
# 본문 그림 1 · 2 와 보충 그림 2 · 3 이 같은 곡선인가
for a, b in (("main_fig1_flight", "supp_fig2_flight"), ("main_fig2_letor", "supp_fig3_letor")):
    diff = 0
    for m in FIG[a]["curves"]:
        p, q = FIG[a]["curves"][m], FIG[b]["curves"][m]
        assert len(p) == len(q)
        diff = max(diff, max(abs(u[0] - v[0]) + abs(u[1] - v[1]) for u, v in zip(p, q)))
    c4[f"{a} = {b} max diff"] = r(diff, 5)
C["c4_curves"] = c4

# ------------------------------------------------ 셈 5. 묶음 수: 복잡도 식대로라면
c5 = {}
for d in DS:
    s = T2[d][2] / T2[d][3]
    c5[d] = {"EFB speedup": r(s, 2), "implied #bundle if time ~ #data x #feature": r(NFEAT[d] / s, 0)}
c5["pairs_KDD12 (#feature^2)"] = NFEAT["KDD12"] ** 2
C["c5_bundles"] = c5

# ------------------------------------------------ 셈 6. 표 3: 차와 흩어짐
T3 = {  # xgb_exa, xgb_his, baseline, SGB, SGB sd, LGBM, LGBM sd
    "Allstate": (.6070, .6089, .6093, .6064, 7e-4, .6093, 9e-5),
    "Flight": (.7601, .7840, .7847, .7780, 8e-4, .7846, 4e-5),
    "LETOR": (.4977, .4982, .5277, .5239, 6e-4, .5275, 5e-4),
    "KDD10": (.7796, None, .78735, .7759, 3e-4, .78732, 1e-4),
    "KDD12": (.7029, None, .7049, .6989, 8e-4, .7051, 5e-5),
}
c6 = {}
for d in DS:
    e, h, b, s, ss, l, ls = T3[d]
    c6[d] = {"lgbm-baseline": r(l - b, 5), "in_lgbm_sd": r((l - b) / ls, 2), "sgb-baseline": r(s - b, 4), "sgb_in_sd": r((s - b) / ss, 1),
             "xgb_exa-baseline": r(e - b, 4), "xgb_his-baseline": r(h - b, 4) if h else None, "sd ratio SGB/LGBM": r(ss / ls, 1)}
C["c6_table3"] = c6

# ------------------------------------------------ 셈 7. 표 4: 전체 자료(0.5277)와 견주기
RATE = [.1, .15, .2, .25, .3, .35, .4]
SGB = [.5182, .5216, .5239, .5249, .5252, .5263, .5267]
GOSS = [.5224, .5256, .5275, .5284, .5289, .5293, .5296]
AB4 = [(.05, .05), (.05, .1), (.1, .1), (.15, .1), (.2, .1), (.25, .1), (.15, .25)]
C["c7_table4"] = {
    "GOSS-SGB": [r(g - s) for g, s in zip(GOSS, SGB)], "GOSS-full(0.5277)": [r(g - .5277) for g in GOSS],
    "SGB-full": [r(s - .5277) for s in SGB], "a/(a+b)": [r(a / (a + b), 3) for a, b in AB4], "weight (1-a)/b": [r((1 - a) / b, 2) for a, b in AB4]}

# ------------------------------------------------ 셈 8. GOSS 의 무게와 |B|
n = 1000
c8 = {}
for a, b in ((.05, .05), (.1, .1)):
    c8[f"a={a},b={b}"] = {
        "Ac": r(n * (1 - a), 1), "|B| = b n (알고리즘 2)": b * n, "그때 무게 x |B|": r((1 - a) / b * b * n, 1),
        "|B| = b|Ac| (3.2절)": r(b * (1 - a) * n, 2), "그때 무게 x |B| ": r((1 - a) / b * b * (1 - a) * n, 2), "빠지는 몫": r(a, 3)}
C["c8_weight"] = c8

# ------------------------------------------------ 셈 9. 정리 3.2 의 증명 걸음과 위 끝
rng = np.random.default_rng(20261211)


def goss_draws(g, left, a, b, draws, seed=0):
    rg = np.random.default_rng(seed)
    n = len(g)
    o = np.argsort(-np.abs(g))
    ka, kb = int(a * n), int(b * n)
    A, Ac = o[:ka], o[ka:]
    fac = (1 - a) / b
    nl, nr = left.sum(), (~left).sum()
    GAl, GAr = g[A][left[A]].sum(), g[A][~left[A]].sum()
    GCl, GCr = g[Ac][left[Ac]].sum(), g[Ac][~left[Ac]].sum()
    V = (GAl + GCl) ** 2 / nl + (GAr + GCr) ** 2 / nr
    out = []
    for _ in range(draws):
        B = rg.choice(Ac, kb, replace=False)
        Bl, Br = g[B][left[B]].sum(), g[B][~left[B]].sum()
        xl, xr = fac * Bl - GCl, fac * Br - GCr
        Cl, Cr = (fac * Bl + GCl + 2 * GAl) / nl, (fac * Br + GCr + 2 * GAr) / nr
        Vt = (GAl + fac * Bl) ** 2 / nl + (GAr + fac * Br) ** 2 / nr
        out.append((Vt - V, xl, xr, Cl, Cr, left[B].sum()))
    out = np.array(out)
    dac = np.abs(g[Ac]).max()
    gl, gr = np.abs(g[left]).mean(), np.abs(g[~left]).mean()
    return V, out, dac, max(gl, gr), nl, nr, left[Ac].sum()


def logistic_case(n, strength, seed, base=0.0, learned=0.5):
    """참 로그 오즈 = base + strength z + 1.0 [x > 0], 모형은 z 쪽을 learned 만큼 배웠고 x 는 아직 못 배웠다."""
    rg = np.random.default_rng(seed)
    z, x = rg.standard_normal(n), rg.standard_normal(n)
    eta = base + strength * z + 1.0 * (x > 0) - 0.5
    y = rg.random(n) < 1 / (1 + np.exp(-eta))
    p = 1 / (1 + np.exp(-(base + learned * strength * z)))
    return y - p, x <= 0, p, y


c9 = {}
for n, draws in ((2000, 4000), (200000, 300)):
    g, left, p, y = logistic_case(n, 2.0, 1)
    a = b = .1
    V, o, dac, D, nl, nr, acl = goss_draws(g, left, a, b, draws)
    dV, xl, xr, Cl, Cr, bl = o.T
    step2 = np.maximum(np.abs(Cl), np.abs(Cr)) * np.abs(xl + xr)
    viol2 = np.mean(np.abs(dV) > step2 * (1 + 1e-9))
    fixed = np.maximum(np.abs(Cl), np.abs(Cr)) * (np.abs(xl) + np.abs(xr))
    rhs4 = dac * np.abs((1 - a) / b * bl - acl) / nl + 2 * D
    viol4 = np.mean(Cl > rhs4)
    Cab = (1 - a) / math.sqrt(b) * dac
    ln = math.log(1 / .05)
    bound = Cab ** 2 * ln * max(1 / nl, 1 / nr) + 2 * D * Cab * math.sqrt(ln / n)
    E = np.abs(dV) / n
    c9[f"n={n}"] = {"V(d)": r(V / n, 6), "E 95%": r(np.quantile(E, .95), 6), "bound(delta=.05)": r(bound, 6),
                    "bound/E95": r(bound / np.quantile(E, .95), 1), "bound/V": r(bound / (V / n), 2), "bound>=E share": r(np.mean(E <= bound), 4),
                    "step(2) violated share": r(viol2, 4), "fixed step violated": r(np.mean(np.abs(dV) > fixed * (1 + 1e-9)), 4), "step(4) violated share": r(viol4, 4),
                    "n_l": int(nl), "n_r": int(nr)}
    c9[f"n={n}"]["n needed for bound = V (2nd term only)"] = r((2 * D * Cab * math.sqrt(ln) / (V / n)) ** 2, 0)
# 손으로 따라갈 예: 표본 8 개, A 없음(a = 0), b = 1/2 -> 무게 2
g = np.array([1., 1., -1., -1., 1., 1., -1., -1.])
left = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
B = np.array([0, 1, 6, 7])
fac = 2.0
Bl, Br = g[B][left[B]].sum(), g[B][~left[B]].sum()
V = g[left].sum() ** 2 / 4 + g[~left].sum() ** 2 / 4
Vt = (fac * Bl) ** 2 / 4 + (fac * Br) ** 2 / 4
c9["toy8"] = {"V": V, "Vt": Vt, "total dev": fac * g[B].sum() - g.sum(), "max(C)": max(abs(fac * Bl) / 4, abs(fac * Br) / 4)}
# 걸음 (4) 의 예: a = 0, b = 1/4 -> 무게 4. 왼쪽 네 개의 g = (1, 0, 0, 0) 가운데 g = 1 하나가 뽑혔다
c9["toy step4"] = {"C_l": (4 * 1 + 1) / 4, "count dev": 4 * 1 - 4, "2D": 2 * .25}
c9["beta/a0 for alpha"] = {s: [r(1 / (1 - (1 - a) ** 2 / al ** 2), 3) for a in (0, .05, .1)] for s, al in (("sqrt2", 2 ** .5), ("sqrt3", 3 ** .5), ("2", 2.0))}
c9["alpha needed"] = {"a=b=.05": r(.95 * math.sqrt(2), 4), "a=b=.1": r(.9 * math.sqrt(2), 4)}
C["c9_theorem32"] = c9

# ------------------------------------------------ 셈 10. GOSS 대 균등 표본: 기울기 합의 분산
# 유한 모집단. 균등: (n^2 (1-be) / (n be)) S^2, GOSS: ((n(1-a))^2 (1 - b/(1-a)) / (n b)) S_Ac^2
def ratio(g, a, b, key=None):
    key = np.abs(g) if key is None else key
    be = a + b
    n = len(g)
    o = np.argsort(-key)
    Ac = g[o[int(a * n):]]
    vu = (1 - be) / be * np.mean(g ** 2)
    vg = (1 - a) ** 2 * (1 - b / (1 - a)) / b * np.mean(Ac ** 2)
    share = 1 - (Ac ** 2).sum() / (g ** 2).sum()
    return vg / vu, share


c10 = {"all |g| equal": {"a=b=.05": r((1 - .05) * 2, 3), "a=b=.1": r((1 - .1) * 2, 3)}, "break-even share of sum g^2 in A": "a/(a+b)"}
rows = []
N = 400000
for name, base, s in (("양성 절반, 잘 안 갈림", 0.0, 0.5), ("양성 절반, 잘 갈림", 0.0, 3.0), ("양성 20%", -1.6, 1.0), ("양성 1%", -5.1, 1.0), ("양성 0.03%", -8.6, 1.0)):
    rg = np.random.default_rng(7)
    z = rg.standard_normal(N)
    p = 1 / (1 + np.exp(-(base + s * z)))
    y = rg.random(N) < p
    g = y - p
    row = {"case": name, "positive": r(y.mean(), 5)}
    for a, b in ((.05, .05), (.1, .1)):
        q, sh = ratio(g, a, b)
        row[f"a=b={a}"] = {"var GOSS/uniform": r(q, 3), "share of sum g^2 in top a": r(sh, 3)}
    rows.append(row)
c10["cases"] = rows
C["c10_variance"] = c10

# ------------------------------------------------ 셈 11. 고르는 잣대 셋: h, |g|, |g h|
c11 = {"table": [{"|g|": v, "h=|g|(1-|g|)": r(v * (1 - v)), "|g h|": r(v * v * (1 - v))} for v in (.01, .1, .3, .5, 2 / 3, .9, .99)]}
# 라벨 잡음 5%: 모형이 깨끗한 확률을 이미 배웠다고 두고, 상위 5% 안에 뒤집힌 표본이 얼마나 드는가
rg = np.random.default_rng(11)
N = 200000
cls = rg.random(N) < .5
logit = np.where(cls, 1, -1) * rg.normal(3.0, 1.5, N)
p = 1 / (1 + np.exp(-logit))
clean = rg.random(N) < p
flip = rg.random(N) < .05
y = clean ^ flip
g = y - p
h = p * (1 - p)
res = {}
for nm, key in (("|g|", np.abs(g)), ("|g h|", np.abs(g * h)), ("h", h)):
    o = np.argsort(-key)[: int(.05 * N)]
    res[nm] = {"flipped share in top 5%": r(flip[o].mean(), 3), "flipped kept share": r(flip[o].sum() / flip.sum(), 3)}
c11["label noise 5%"] = res
# 드문 양성: 양성 중 상위 5% 에 드는 몫
res = {}
for base, s in ((-5.1, 1.0), (-8.6, 1.0), (-8.6, 2.0)):
    rg = np.random.default_rng(13)
    N2 = 2000000
    z = rg.standard_normal(N2)
    p = 1 / (1 + np.exp(-(base + s * z)))
    y = rg.random(N2) < p
    g = y - p
    h = p * (1 - p)
    e = {"positive": r(y.mean(), 6), "n_pos": int(y.sum())}
    for nm, key in (("|g|", np.abs(g)), ("|g h|", np.abs(g * h))):
        o = np.argsort(-key)[: int(.05 * N2)]
        e["pos in top5% by " + nm] = r(y[o].sum() / y.sum(), 3)
    res[f"base={base},s={s}"] = e
c11["rare positives"] = res
C["c11_selection"] = c11

# ------------------------------------------------ 셈 12. 욕심쟁이 묶기: 왕관 그래프와 알고리즘 3 글자 그대로


def conflict_rows(m):
    """특징 2m 개(u_1..u_m, v_1..v_m). i != j 인 (u_i, v_j) 마다 둘 다 0 이 아닌 행 하나."""
    feats = {f"u{i}": set() for i in range(m)} | {f"v{i}": set() for i in range(m)}
    row = 0
    for i in range(m):
        for j in range(m):
            if i != j:
                feats[f"u{i}"].add(row)
                feats[f"v{j}"].add(row)
                row += 1
    return feats, row


def greedy(feats, order, K, literal=False):
    bundles, rows, used = [], [], []
    for f in order:
        placed = False
        for j in range(len(bundles)):
            cnt = len(rows[j] & feats[f])
            have = 0 if literal else used[j]  # 글자 그대로면 bundlesConflict[i] 는 한 번도 갱신되지 않아 0
            if cnt + have <= K:
                bundles[j].append(f)
                rows[j] |= feats[f]
                used[j] += cnt
                placed = True
                break
        if not placed:
            bundles.append([f])
            rows.append(set(feats[f]))
            used.append(0)
    return bundles, used


c12 = {}
for m in (3, 10, 50):
    feats, nrow = conflict_rows(m)
    bad = [x for i in range(m) for x in (f"u{i}", f"v{i}")]
    good = [f"u{i}" for i in range(m)] + [f"v{i}" for i in range(m)]
    c12[f"crown m={m}"] = {"features": 2 * m, "rows": nrow, "degree(all)": m - 1, "nonzeros(all)": m - 1,
                           "greedy (u1,v1,u2,v2,...)": len(greedy(feats, bad, 0)[0]), "greedy (u..., v...) = optimum": len(greedy(feats, good, 0)[0])}
feats = {"f0": set(range(10))} | {f"f{k}": {k - 1, 100 + k} for k in range(1, 6)}
for nm, lit in (("literal", True), ("fixed", False)):
    bs, used = greedy(feats, list(feats), 1, lit)
    c12["alg3 K=1 " + nm] = {"bundles": bs, "conflicts": used}
# 알고리즘 4: 배타 특징 셋을 합친 열에서 특징마다의 히스토그램을 되찾는가 (0 칸은 전체에서 뺀다)
rg = np.random.default_rng(3)
n = 5000
which = rg.integers(0, 4, n)  # 3 이면 셋 다 0
bins = [4, 6, 3]
F = [np.where(which == j, rg.integers(1, bins[j], n), 0) for j in range(3)]
off = np.concatenate([[0], np.cumsum(bins)])
new = np.zeros(n, int)
for j in range(3):
    new = np.where(F[j] != 0, F[j] + off[j], new)
gg = rg.standard_normal(n)
ok = True
for j in range(3):
    for b_ in range(1, bins[j]):
        ok &= abs(gg[F[j] == b_].sum() - gg[new == b_ + off[j]].sum()) < 1e-9
    zero = gg.sum() - sum(gg[new == b_ + off[j]].sum() for b_ in range(1, bins[j]))
    ok &= abs(zero - gg[F[j] == 0].sum()) < 1e-9
c12["alg4 histogram recovered"] = bool(ok)
c12["alg4 bins: allocated / reachable"] = [int(off[-1]) + 1, int(sum(b - 1 for b in bins)) + 1]
C["c12_bundling"] = c12

# ------------------------------------------------ 셈 13. 명제 2.1 과 보충 표 5 · 6
T5 = {"KDD10": (.78735, .785806, .787218, .78738, .787391), "KDD12": (.704854, .703197, .704606, .704612, .704757)}
T6 = {"KDD10": (6.33, 5.88, 6.12, 6.25, 6.29), "KDD12": (20.23, 19.06, 19.78, 20.04, 20.18)}
c13 = {}
for d in ("KDD10", "KDD12"):
    nn = NDATA[d]
    c13[d] = {"bound gamma=0": float(f"{nn ** (-2/3):.4g}"), "bound gamma=.01": float(f"{(.99 * nn) ** (-2/3):.4g}"),
              "AUC diff": [r(v - T5[d][0], 6) for v in T5[d][1:]], "time saved %": [r(100 * (1 - v / T6[d][0]), 2) for v in T6[d][1:]]}
c13["bound ratio .01 vs 0"] = r(.99 ** (-2 / 3), 4)
c13["bound ratio .5 vs 0"] = r(.5 ** (-2 / 3), 4)
C["c13_gamma"] = c13

# ------------------------------------------------ 셈 14. Friedman 의 영향 다듬기와 GOSS 를 같은 표본에서
# Friedman 노트 셈 1 의 표본 다섯 (y, F), y in {-1, 1}, F = 로그 오즈의 절반
pts = [(1, .3), (1, -.2), (-1, .1), (1, .8), (-1, -.5)]
rows = []
for y, F_ in pts:
    p = 1 / (1 + math.exp(-2 * F_))
    ag = abs((1 if y == 1 else 0) - p)
    ty = abs(2 * y / (1 + math.exp(2 * y * F_)))
    rows.append({"y": y, "F": F_, "|g|": r(ag), "|ytilde| = 2|g|": r(ty), "w=|yt|(2-|yt|)": r(ty * (2 - ty)), "4h": r(4 * p * (1 - p))})
C["c14_trimming"] = {"rows": rows, "order by |g| (big first)": sorted(range(5), key=lambda i: -rows[i]["|g|"]), "order by w": sorted(range(5), key=lambda i: -rows[i]["w=|yt|(2-|yt|)"])}

(HERE / "checks_lgb.json").write_text(json.dumps(C, ensure_ascii=False, indent=1), encoding="utf-8")

# ================================================================ 내 그림
FONT = "Malgun Gothic, sans-serif"


def svg(path, w, h, body):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}" font-size="12">'
                    f'<rect width="{w}" height="{h}" fill="white"/>' + "".join(body) + "</svg>\n", encoding="utf-8")


# 그림 1: 표 2 의 LightGBM 대비 배수, 분모 셋
W, H, Lm, R, T, Bm = 860, 420, 70, 220, 60, 60
sx = lambda i: Lm + (i + .5) / 5 * (W - Lm - R)
sy = lambda v: H - Bm - math.log(v) / math.log(50) * (H - T - Bm)
ser = [("xgb_exa / LightGBM", "#7f7f7f", 0), ("lgb_baseline / LightGBM (원문의 배수)", "#1f4e79", 2), ("xgb_his / LightGBM", "#c55a11", 1)]
body = [f'<text x="{Lm}" y="24" font-size="14">표 2: 반복 한 번 시간이 LightGBM 의 몇 배인가 (로그 축)</text>',
        f'<text x="{Lm}" y="42" fill="#555">초록 · 1 절의 「20 배 넘게」 는 Allstate 의 파란 점 하나다. xgb_his 는 KDD10 · KDD12 에서 메모리 부족</text>',
        f'<line x1="{Lm}" y1="{H-Bm}" x2="{W-R}" y2="{H-Bm}" stroke="black"/><line x1="{Lm}" y1="{T}" x2="{Lm}" y2="{H-Bm}" stroke="black"/>']
for v in (1, 2, 5, 10, 20, 50):
    body.append(f'<line x1="{Lm}" y1="{sy(v):.1f}" x2="{W-R}" y2="{sy(v):.1f}" stroke="#e5e5e5"/><text x="{Lm-8}" y="{sy(v)+4:.1f}" text-anchor="end">{v}</text>')
for i, d in enumerate(DS):
    body.append(f'<text x="{sx(i):.1f}" y="{H-Bm+20}" text-anchor="middle">{d}</text>')
    for j, (nm, col, idx) in enumerate(ser):
        if T2[d][idx] is None:
            continue
        v = T2[d][idx] / T2[d][4]
        x = sx(i) + (j - 1) * 18
        body.append(f'<circle cx="{x:.1f}" cy="{sy(v):.1f}" r="5" fill="{col}"/><text x="{x:.1f}" y="{sy(v)-9:.1f}" text-anchor="middle" font-size="10" fill="{col}">{v:.1f}</text>')
for j, (nm, col, _) in enumerate(ser):
    body.append(f'<circle cx="{W-R+20}" cy="{T+20+j*22}" r="5" fill="{col}"/><text x="{W-R+32}" y="{T+24+j*22}" font-size="11">{nm}</text>')
svg(HERE / "fig01_speedup_by_baseline.svg", W, H, body)

# 그림 2: LETOR 처음 40 초. 두 곡선이 반복 20 번까지 겹친다
W, H, Lm, R, T, Bm = 760, 420, 80, 40, 70, 60
xmax, y0, y1 = 40, .43, .51
sx = lambda x: Lm + x / xmax * (W - Lm - R)
sy = lambda y: H - Bm - (y - y0) / (y1 - y0) * (H - T - Bm)
last = C["c3_warmup_in_figures"]["LETOR"]["last_same (t_lgbm, t_base, y)"]
body = [f'<text x="{Lm}" y="22" font-size="14">본문 그림 2(LETOR)의 처음 40 초를 벡터 좌표로 다시 그림</text>',
        f'<text x="{Lm}" y="40" fill="#555">두 곡선의 값이 처음 20 번 같다(좌표 차 0.000015 안). 20 = 1 / 학습률 0.05.</text>',
        f'<text x="{Lm}" y="56" fill="#555">이 구간에는 표본 뽑기(GOSS)가 없다 - 본문은 이것을 적지 않는다</text>',
        f'<line x1="{Lm}" y1="{H-Bm}" x2="{W-R}" y2="{H-Bm}" stroke="black"/><line x1="{Lm}" y1="{T}" x2="{Lm}" y2="{H-Bm}" stroke="black"/>']
for x in range(0, 41, 5):
    body.append(f'<text x="{sx(x):.1f}" y="{H-Bm+18}" text-anchor="middle">{x}</text>')
for k_ in range(43, 52, 2):
    body.append(f'<text x="{Lm-8}" y="{sy(k_/100)+4:.1f}" text-anchor="end">{k_/100:.2f}</text>')
for m, col in (("lgb_baseline", "#c55a11"), ("LightGBM", "#1f4e79")):
    ps = [(sx(x), sy(y)) for x, y in curve("LETOR", m) if x <= xmax and y0 <= y <= y1]
    body.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in ps) + '"/>')
    body += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.4" fill="{col}"/>' for a, b in ps]
body.append(f'<line x1="{sx(last[0]):.1f}" y1="{T}" x2="{sx(last[0]):.1f}" y2="{H-Bm}" stroke="#888" stroke-dasharray="4 4"/>'
            f'<text x="{sx(last[0])+6:.1f}" y="{H-Bm-12}" fill="#555">20 번째 ({last[0]:.1f} 초)</text>'
            f'<text x="{sx(30):.1f}" y="{sy(.497):.1f}" fill="#1f4e79">LightGBM</text><text x="{sx(31):.1f}" y="{sy(.481):.1f}" fill="#c55a11">lgb_baseline</text>'
            f'<text x="{(Lm+W-R)/2:.0f}" y="{H-15}" text-anchor="middle">시간 (초)</text>'
            f'<text x="20" y="{(T+H-Bm)/2:.0f}" transform="rotate(-90 20 {(T+H-Bm)/2:.0f})" text-anchor="middle">NDCG@10</text>')
svg(HERE / "fig02_letor_first_iterations.svg", W, H, body)

# 그림 3: 로지스틱 손실에서 |g| 에 따른 잣대 셋 (가장 큰 값을 1 로)
W, H, Lm, R, T, Bm = 700, 400, 70, 200, 60, 60
sx = lambda x: Lm + x * (W - Lm - R)
sy = lambda y: H - Bm - y * (H - T - Bm)
xs = [i / 100 for i in range(101)]
ser = [("|g| : 논문의 GOSS", "#1f4e79", lambda v: v), ("h = |g|(1-|g|) : XGBoost 분위 무게,", "#c55a11", lambda v: 4 * v * (1 - v)), ("|g h| : 공개 코드의 GOSS", "#548235", lambda v: v * v * (1 - v) / (4 / 27))]
body = [f'<text x="{Lm}" y="24" font-size="14">로지스틱 손실: 표본의 |g| = |y - p| 에 따라 잣대가 매기는 무게</text>',
        f'<text x="{Lm}" y="42" fill="#555">잣대마다 가장 큰 값을 1 로 맞췄다. 오른쪽 끝은 크게 틀린 표본(라벨이 틀린 표본 포함)</text>',
        f'<line x1="{Lm}" y1="{H-Bm}" x2="{W-R}" y2="{H-Bm}" stroke="black"/><line x1="{Lm}" y1="{T}" x2="{Lm}" y2="{H-Bm}" stroke="black"/>']
for v in (0, .25, .5, .75, 1):
    body.append(f'<text x="{sx(v):.1f}" y="{H-Bm+18}" text-anchor="middle">{v:g}</text><text x="{Lm-8}" y="{sy(v)+4:.1f}" text-anchor="end">{v:g}</text>')
for j, (nm, col, f) in enumerate(ser):
    body.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="' + " ".join(f"{sx(v):.1f},{sy(f(v)):.1f}" for v in xs) + '"/>')
    body.append(f'<rect x="{W-R+10}" y="{T+16+j*40}" width="14" height="4" fill="{col}"/><text x="{W-R+28}" y="{T+22+j*40}" font-size="11">{nm}</text>')
body.append(f'<text x="{W-R+28}" y="{T+38+40}" font-size="11">Friedman 영향 다듬기</text>'
            f'<text x="{(Lm+W-R)/2:.0f}" y="{H-15}" text-anchor="middle">|g|</text>')
svg(HERE / "fig03_selection_weights.svg", W, H, body)

print(json.dumps(C, ensure_ascii=False, indent=1))
