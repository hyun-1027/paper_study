"""Botezatu 외 (KDD 2016) 노트의 책상 확인 셈 1 ~ 12 와 내 그림 넷.

표준 라이브러리만 쓴다. python make_figures.py 로 셈을 찍고 checks_botezatu.json 과 그림 넷을 쓴다.
- 표 1 ~ 6 의 숫자는 원문 PDF 의 글자 층에서 옮겼다(아래 상수).
- 그림 2 · 4 · 6 의 값은 read_figures.py 가 픽셀로 읽어 쓴 figures_botezatu.json 을 읽는다
  (그림 2 의 세 자리는 이 파일 FIG2 상수에 적었다. 읽는 법은 상수 옆 주석).
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_botezatu.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- 원문 숫자

# 표 1: 원 자료(Original)와 정리 · 묶음 뒤(Post-aggregation)의 건강(H) · 교체(R) 수. 원문 캡션은 「disks」.
TABLE1 = {"SgtA": dict(oH=247524, oR=543, pH=17769, pR=457),
          "SgtB": dict(oH=30859, oR=375, pH=2188, pR=227),
          "HitA": dict(oH=75618, oR=150, pH=4616, pR=115),
          "HitB": dict(oH=74040, oR=80, pH=4662, pR=73)}
DATASET_DISKS = 50984   # 3.1절: Backblaze 자료 전체 디스크 수

# 표 2: (SgtA 비, SgtA 넣음, HitA 비, HitA 넣음). 비는 %, None 은 원문의 「−」. 넣음 칸의 「−」 는 None.
T2 = {
    "1 norm": (23, True, 28, True), "1 raw": (2, True, 15, True),
    "3 norm": (None, False, 13, True), "3 raw": (None, False, 15, True),
    "5 norm": (2, True, 22, True), "5 raw": (19, True, 31, True),
    "7 norm": (14, True, None, False), "7 raw": (26, True, None, False),
    "183 norm": (0.5, False, None, False), "183 raw": (0.5, False, None, False),
    "184 norm": (1, True, None, False), "184 raw": (1, True, None, False),
    "187 norm": (21, True, None, False), "187 raw": (21, True, None, False),
    "188 norm": (0, False, None, False), "188 raw": (10, True, None, False),
    "189 norm": (1, True, None, False), "189 raw": (1, True, None, False),
    "190 norm": (2, True, None, False), "190 raw": (2, True, None, False),
    "193 norm": (10, True, None, False), "193 raw": (63, True, None, False),
    "194 norm": (2, True, 31, True), "194 raw": (2, True, 2, True),
    "196 norm": (None, False, 20, True), "196 raw": (None, False, 26, True),
    "197 norm": (5, True, 4, True), "197 raw": (27, True, 22, True),
    "198 norm": (6, True, None, False), "198 raw": (27, True, None, False),
    "199 norm": (0, False, None, False), "199 raw": (0.5, False, None, False),
    "240 norm": (0.5, False, None, False), "240 raw": (21, True, None, False),
    "241 norm": (0, None, None, False), "241 raw": (15, True, None, False),
    "242 norm": (0, False, None, False), "242 raw": (19, True, None, False),
}

# 표 3: 분류기마다 (SgtA, HitA) 의 교체 P R F Sd, 건강 P R F Sd. 100 번 무작위 분할의 가운데값.
T3 = {
    "RGF":  {"SgtA": dict(rP=.98, rR=.98, rF=.98, rSd=.01, hP=.99, hR=.98, hF=.98, hSd=.01),
             "HitA": dict(rP=.84, rR=.79, rF=.81, rSd=.02, hP=.93, hR=.95, hF=.94, hSd=.02)},
    "GBDT": {"SgtA": dict(rP=.97, rR=.96, rF=.96, rSd=.01, hP=.98, hR=.98, hF=.98, hSd=.02),
             "HitA": dict(rP=.82, rR=.78, rF=.80, rSd=.04, hP=.92, hR=.94, hF=.93, hSd=.03)},
    "RF":   {"SgtA": dict(rP=.93, rR=.94, rF=.94, rSd=.05, hP=.97, hR=.96, hF=.97, hSd=.04),
             "HitA": dict(rP=.82, rR=.76, rF=.79, rSd=.08, hP=.92, hR=.93, hF=.92, hSd=.05)},
    "SVM":  {"SgtA": dict(rP=.93, rR=.95, rF=.94, rSd=.02, hP=.97, hR=.96, hF=.96, hSd=.02),
             "HitA": dict(rP=.72, rR=.65, rF=.68, rSd=.05, hP=.87, hR=.90, hF=.88, hSd=.04)},
    "LR":   {"SgtA": dict(rP=.73, rR=.81, rF=.77, rSd=.07, hP=.89, hR=.85, hF=.87, hSd=.08),
             "HitA": dict(rP=.72, rR=.59, rF=.65, rSd=.10, hP=.85, hR=.90, hF=.87, hSd=.05)},
    "DT":   {"SgtA": dict(rP=.89, rR=.87, rF=.88, rSd=.04, hP=.94, hR=.95, hF=.94, hSd=.02),
             "HitA": dict(rP=.74, rR=.61, rF=.67, rSd=.03, hP=.86, hR=.91, hF=.88, hSd=.02)},
}
# 표 4: 옮겨 배우기. Base = SgtA(HitA)로 배운 모형을 SgtB(HitB)에 그대로, TL = 알고리즘 3.
T4 = {"SgtB": {"Base": dict(rP=.65, rR=.52, rF=.58, hP=.89, hR=.93, hF=.91),
               "TL":   dict(rP=.90, rR=.82, rF=.86, hP=.96, hR=.98, hF=.97)},
      "HitB": {"Base": dict(rP=.53, rR=.84, rF=.65, hP=.92, hR=.73, hF=.81),
               "TL":   dict(rP=.76, rR=.78, rF=.77, hP=.83, hR=.82, hF=.83)}}
# 표 5: Backblaze 가 쓴다는 SMART 다섯(5 · 187 · 188 · 197 · 198)만으로 배운 결정 나무.
T5 = {"SgtA": dict(rP=.95, rR=.53, rF=.68, rSd=.06, hP=.70, hR=.98, hF=.81, hSd=.02),
      "HitA": dict(rP=.66, rR=.44, rF=.51, rSd=.15, hP=.84, hR=.96, hF=.92, hSd=.12)}
# 3.4절: 건강 쪽을 줄인 수
DOWNSAMPLE = {"SgtA": dict(healthy=1000, clusters=100, per_cluster=10),
              "HitA": dict(healthy=500, clusters=50, per_cluster=10)}
# 3.3절: 창 길이(일)
WINDOW = {"SMART_1_RAW": 4, "SMART_5_RAW": 12, "SMART_7_RAW": 25,
          "SMART_187_RAW": 15, "SMART_197_RAW": 10, "SMART_240_RAW": 25}
T2_KEY = {"SMART_1_RAW": "1 raw", "SMART_5_RAW": "5 raw", "SMART_7_RAW": "7 raw",
          "SMART_187_RAW": "187 raw", "SMART_197_RAW": "197 raw", "SMART_240_RAW": "240 raw"}
# 그림 2(이미지 307 x 183). 아래 판 x 축 격자선 42 · 101 · 159 · 218 · 276 px 가 0 · 20 · 40 · 60 · 80 일.
# 회색 점선(변화점) 185.5 px, 빨간 점선 254 px, 위 판 검은 선의 오른쪽 끝 267 px.
FIG2 = dict(grid_px=[42, 101, 159, 218, 276], grid_days=[0, 20, 40, 60, 80],
            changepoint_px=185.5, red_dash_px=254, series_end_px=267)


def r(x, n=3):
    return round(x, n)


def interval(f, center_vals, half=0.005, steps=11):
    """원문 값이 소수 둘째 자리 반올림이라는 가정으로, 각 값을 ±0.005 안에서 움직여 f 의 범위를 낸다."""
    keys = list(center_vals)
    grids = [[center_vals[k] - half + 2 * half * i / (steps - 1) for i in range(steps)] for k in keys]
    lo, hi = math.inf, -math.inf

    def rec(i, cur):
        nonlocal lo, hi
        if i == len(keys):
            v = f(**cur)
            lo, hi = min(lo, v), max(hi, v)
            return
        for g in grids[i]:
            cur[keys[i]] = g
            rec(i + 1, cur)
    rec(0, {})
    return lo, hi


# ---------------------------------------------------------------- 셈

def calc1_table1():
    out = {}
    for m, v in TABLE1.items():
        out[m] = dict(orig_total=v["oH"] + v["oR"], post_total=v["pH"] + v["pR"],
                      orig_replaced_pct=r(100 * v["oR"] / (v["oH"] + v["oR"])),
                      post_replaced_pct=r(100 * v["pR"] / (v["pH"] + v["pR"])),
                      replaced_kept_pct=r(100 * v["pR"] / v["oR"], 1),
                      healthy_orig_over_post=r(v["oH"] / v["pH"], 2))
    out["orig_sum_all"] = sum(v["oH"] + v["oR"] for v in TABLE1.values())
    out["post_sum_all"] = sum(v["pH"] + v["pR"] for v in TABLE1.values())
    out["post_sum_SgtA_HitA"] = sum(TABLE1[m]["pH"] + TABLE1[m]["pR"] for m in ("SgtA", "HitA"))
    out["dataset_disks"] = DATASET_DISKS
    return out


def calc2_table2():
    sg = [k for k, v in T2.items() if v[1] is True]
    hi = [k for k, v in T2.items() if v[3] is True]
    # 넣은 행 가운데 비가 1% 인 행(「1% 보다 높은」 규칙과 비교)
    sg_eq1 = [k for k in sg if T2[k][0] == 1]
    # 본문 3.2절: Seagate 「19 ~ 26%」 로 든 여덟 행(193 raw 63% 는 따로)
    named = ["7 raw", "1 norm", "240 raw", "197 raw", "198 raw", "187 raw", "5 raw"]
    hit_named = ["196 raw", "194 norm", "5 raw", "197 raw"]
    hit_vals = {k: T2[k][2] for k in T2 if T2[k][2] is not None}
    return dict(seagate_included=len(sg), hitachi_included=len(hi), seagate_included_at_exactly_1pct=sg_eq1,
                seagate_named_values={k: T2[k][0] for k in named},
                hitachi_named_values={k: T2[k][2] for k in hit_named},
                hitachi_max=max(hit_vals.values()),
                hitachi_rows_at_or_above_30=[k for k, v in hit_vals.items() if v >= 30],
                less_predictors_vs_26=r(1 - 12 / 26), less_predictors_vs_24=r(1 - 12 / 24))


def calc3_fig4():
    f4 = FIG["fig4"]
    out = {}
    sgtA_R = {"post": TABLE1["SgtA"]["pR"], "orig": TABLE1["SgtA"]["oR"]}
    for name, v in f4.items():
        bars = v["bars"]
        n = sum(b["count"] for b in bars)
        # 가운데값이 든 구간: (n+1)/2 번째(짝수면 n/2 · n/2+1 번째 둘 다)
        cum = 0
        idx = []
        targets = {(n + 1) // 2, (n + 2) // 2}
        for b in bars:
            lo = cum + 1
            cum += b["count"]
            for t in targets:
                if lo <= t <= cum:
                    idx.append(tuple(b["bin"]))
        mean = sum(b["count"] * (b["bin"][0] + b["bin"][1]) / 2 for b in bars) / n
        ratio = T2[T2_KEY[name]][0]
        out[name] = dict(n=n, median_bins=sorted(set(idx)), mean_from_bin_mid=r(mean, 1), window=WINDOW[name],
                         window_in_median_bin=any(a <= WINDOW[name] <= b for a, b in set(idx)),
                         table2_ratio_pct=ratio,
                         table2_implied_disks_post=r(ratio / 100 * sgtA_R["post"], 1),
                         n_over_implied_post=r(n / (ratio / 100 * sgtA_R["post"]), 2),
                         max_height_residual=r(max(abs(b["height"] - b["count"]) for b in bars), 3))
    return out


def f1(P, R):
    return 2 * P * R / (P + R)


def calc4_fscore():
    out = {}

    def check(tag, d):
        res = {}
        for cls in ("r", "h"):
            lo, hi = interval(lambda P, R: f1(P, R), {"P": d[cls + "P"], "R": d[cls + "R"]})
            rep = d[cls + "F"]
            ok = lo - 0.005 <= rep <= hi + 0.005
            res[cls] = dict(reported=rep, from_PR=r(f1(d[cls + "P"], d[cls + "R"])), range=[r(lo), r(hi)], ok=ok)
        out[tag] = res
    for c, mm in T3.items():
        for m, d in mm.items():
            check(f"T3 {c} {m}", d)
    for m, mm in T4.items():
        for k, d in mm.items():
            check(f"T4 {m} {k}", d)
    for m, d in T5.items():
        check(f"T5 {m}", d)
    out["mismatch"] = [k for k, v in out.items() if isinstance(v, dict) and not (v["r"]["ok"] and v["h"]["ok"])]
    return out


def calc5_test_ratio():
    """표 3 의 네 값(교체 P · R, 건강 P · R)이 한 혼동 행렬에서 왔다면 시험 집합의 건강 / 교체 비가 정해진다.
    fp = R_r n_r (1 - P_r) / P_r = (1 - R_h) n_h  ->  n_h / n_r = R_r (1 - P_r) / (P_r (1 - R_h))
    fn = (1 - R_r) n_r,  P_h = R_h n_h / (R_h n_h + fn)  ->  n_h / n_r = P_h (1 - R_r) / (R_h (1 - P_h))"""
    out = {}
    for tag, d in [("T3 RGF SgtA", T3["RGF"]["SgtA"]), ("T3 RGF HitA", T3["RGF"]["HitA"]),
                   ("T3 GBDT SgtA", T3["GBDT"]["SgtA"]), ("T3 GBDT HitA", T3["GBDT"]["HitA"]),
                   ("T3 DT SgtA", T3["DT"]["SgtA"]), ("T3 DT HitA", T3["DT"]["HitA"])]:
        a = interval(lambda rP, rR, hR: rR * (1 - rP) / (rP * (1 - hR)), {"rP": d["rP"], "rR": d["rR"], "hR": d["hR"]})
        b = interval(lambda hP, rR, hR: hP * (1 - rR) / (hR * (1 - hP)), {"hP": d["hP"], "rR": d["rR"], "hR": d["hR"]})
        out[tag] = dict(from_fp=[r(a[0], 2), r(a[1], 2)], from_fn=[r(b[0], 2), r(b[1], 2)])
    for m in ("SgtA", "HitA"):
        out[m + " balanced set"] = r(DOWNSAMPLE[m]["healthy"] / TABLE1[m]["pR"], 2)
        out[m + " post-aggregation"] = r(TABLE1[m]["pH"] / TABLE1[m]["pR"], 2)
    return out


def calc6_population_precision():
    """표 3 의 교체 재현율과 건강 재현율(= 1 - 건강한 디스크 경보 몫)을 그대로 두고,
    교체 몫을 표 1 정리 뒤 값(SgtA 2.51%, HitA 2.43%)으로 바꾸면 정밀도가 얼마가 되나."""
    out = {}
    for c, mm in T3.items():
        for m, d in mm.items():
            pi = TABLE1[m]["pR"] / (TABLE1[m]["pH"] + TABLE1[m]["pR"])
            fpr = 1 - d["hR"]
            prec = d["rR"] * pi / (d["rR"] * pi + fpr * (1 - pi))
            alarms_h = fpr * TABLE1[m]["pH"]
            hits = d["rR"] * TABLE1[m]["pR"]
            out[f"{c} {m}"] = dict(reported_precision=d["rP"], healthy_alarm_pct=r(100 * fpr, 1),
                                   precision_at_population=r(prec), false_alarms=round(alarms_h),
                                   true_hits=round(hits))
    return out


def calc7_split_spread():
    """시험 집합 교체 디스크 수 = 교체 수의 20%. 디스크마다 맞고 틀림이 정해져 있다고 두면,
    분할마다 재현율의 흩어짐은 초기하 분포의 표준 편차다(다시 배우며 생기는 흩어짐은 더해지지 않은 아래 끝)."""
    out = {}
    for m in ("SgtA", "HitA"):
        N = TABLE1[m]["pR"]
        n = round(0.2 * N)
        for c in ("RGF", "DT"):
            p = T3[c][m]["rR"]
            sd = math.sqrt(n * p * (1 - p) * (N - n) / (N - 1)) / n
            out[f"{c} {m}"] = dict(test_replaced=n, one_disk_pts=r(100 / n, 1), recall=p,
                                   expected_sd_floor=r(sd), reported_sd=T3[c][m]["rSd"])
        Nh = DOWNSAMPLE[m]["healthy"]
        nh = round(0.2 * Nh)
        p = T3["RGF"][m]["hR"]
        out[f"RGF {m} healthy (balanced test)"] = dict(
            test_healthy=nh, expected_sd_floor=r(math.sqrt(nh * p * (1 - p) * (Nh - nh) / (Nh - 1)) / nh),
            reported_sd=T3["RGF"][m]["hSd"])
    return out


def calc8_recall_decomposition():
    out = {}
    for m in ("SgtA", "HitA"):
        rgf, dt, dt5 = T3["RGF"][m]["rR"], T3["DT"][m]["rR"], T5[m]["rR"]
        out[m] = dict(RGF_all=rgf, DT_all=dt, DT_five=dt5, total_gap=r(rgf - dt5, 2),
                      feature_part=r(dt - dt5, 2), learner_part=r(rgf - dt, 2),
                      paper_relative_drop=r(1 - dt5 / rgf), paper_text_HitA_recall_used=0.81)
    return out


def calc9_transfer():
    out = {}
    for m, mm in T4.items():
        b, t = mm["Base"], mm["TL"]
        out[m] = {k: dict(base=b[k], tl=t[k], diff_pts=r(100 * (t[k] - b[k]), 0), rel_pct=r(100 * (t[k] / b[k] - 1), 1))
                  for k in b}
    return out


def calc10_fig6():
    f6 = FIG["fig6"]
    vals = {}
    for side in ("left", "right"):
        for s, marks in f6[side]["series"].items():
            vals[s] = {m["day"]: m["nearest_label"] for m in marks}
    table_recall = {"SgtA": T3["RGF"]["SgtA"]["rR"], "HitA": T3["RGF"]["HitA"]["rR"],
                    "SgtB": T4["SgtB"]["TL"]["rR"], "HitB": T4["HitB"]["TL"]["rR"]}
    table_prec = {"SgtA": T3["RGF"]["SgtA"]["rP"], "HitA": T3["RGF"]["HitA"]["rP"],
                  "SgtB": T4["SgtB"]["TL"]["rP"], "HitB": T4["HitB"]["TL"]["rP"]}
    out = {}
    for s, v in vals.items():
        out[s] = dict(values=v, day30_over_day1=r(v[30] / v[1]), table_recall=table_recall[s],
                      table_precision=table_prec[s])
    out["tick_gaps_px_left"] = f6["left"]["tick_gaps_px"]
    out["tick_gaps_px_right"] = f6["right"]["tick_gaps_px"]
    return out


def calc11_dropped_replaced():
    """표 1 에서 정리 · 묶음으로 빠진 교체 디스크를 모두 놓친 것으로 세면 재현율이 얼마까지 내려가나."""
    out = {}
    for m, rec in (("SgtA", T3["RGF"]["SgtA"]["rR"]), ("HitA", T3["RGF"]["HitA"]["rR"])):
        oR, pR = TABLE1[m]["oR"], TABLE1[m]["pR"]
        out[m] = dict(orig_replaced=oR, kept=pR, dropped=oR - pR, recall=rec,
                      recall_if_dropped_missed=r(rec * pR / oR))
    return out


def calc12_fig2():
    g, d = FIG2["grid_px"], FIG2["grid_days"]
    a = (d[-1] - d[0]) / (g[-1] - g[0])

    def day(p):
        return r((p - g[0]) * a, 1)
    cp, red, end = day(FIG2["changepoint_px"]), day(FIG2["red_dash_px"]), day(FIG2["series_end_px"])
    return dict(changepoint_day=cp, red_dash_day=red, series_end_day=end,
                end_minus_changepoint=r(end - cp, 1), red_minus_changepoint=r(red - cp, 1), paper_says=30)


# ---------------------------------------------------------------- 그림

def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def write(name, out):
    out.append("</svg>")
    (HERE / name).write_text("\n".join(out) + "\n", encoding="utf-8")


COLS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARK = ["circle", "square", "diamond", "triangle"]


def marker(kind, x, y, c):
    if kind == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
    if kind == "square":
        return f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
    if kind == "diamond":
        return f'<path d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y:.1f} L{x:.1f},{y + 6:.1f} L{x - 6:.1f},{y:.1f} Z" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
    return f'<path d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y + 5:.1f} L{x - 6:.1f},{y + 5:.1f} Z" fill="{c}" stroke="#ffffff" stroke-width="2"/>'


def fig01(c6):
    """표 3 교체 정밀도: 원문 값(시험 집합) 대 교체 몫을 표 1 정리 뒤 값으로 바꾼 값."""
    W, H = 900, 470
    L, R, T, B = 80, 860, 80, 380
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">표 3 의 교체 정밀도를 실제 교체 몫(2.4 ~ 2.5%)에서 다시 세면</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 6. 재현율과 건강한 디스크 경보 몫(1 - 건강 재현율)은 표 3 그대로 두고 교체 몫만 표 1 정리 뒤 값으로 바꿨다</text>')
    out.append('<text x="20" y="64" fill="#555">진한 막대 = 원문 표 3 의 값, 옅은 막대 = 다시 센 값. 막대 위 숫자는 다시 센 값</text>')
    clfs = list(T3)

    def Y(v):
        return B - v * (B - T)
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.1f}</text>')
    out.append(f'<text x="22" y="{(T + B) / 2:.0f}" transform="rotate(-90 22 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">교체로 맞힌 것 가운데 실제 교체 몫 (정밀도)</text>')
    gw = (R - L) / len(clfs)
    bw = gw / 5.4
    for i, c in enumerate(clfs):
        x0 = L + i * gw + gw * 0.12
        for j, m in enumerate(("SgtA", "HitA")):
            d = c6[f"{c} {m}"]
            col = COLS[j]
            xa = x0 + j * (2 * bw + 6)
            out.append(f'<rect x="{xa:.1f}" y="{Y(d["reported_precision"]):.1f}" width="{bw:.1f}" height="{B - Y(d["reported_precision"]):.1f}" fill="{col}"/>')
            out.append(f'<rect x="{xa + bw + 1:.1f}" y="{Y(d["precision_at_population"]):.1f}" width="{bw:.1f}" height="{B - Y(d["precision_at_population"]):.1f}" fill="{col}" fill-opacity="0.35" stroke="{col}"/>')
            out.append(f'<text x="{xa + bw * 1.5 + 1:.1f}" y="{Y(d["precision_at_population"]) - 5:.1f}" text-anchor="middle" font-size="11" fill="#222">{d["precision_at_population"]:.2f}</text>')
        out.append(f'<text x="{L + i * gw + gw / 2:.1f}" y="{B + 20}" text-anchor="middle" fill="#333">{c}</text>')
    lx = 100
    for j, m in enumerate(("SgtA (Seagate ST4000DM000)", "HitA (Hitachi HDS722020ALA330)")):
        out.append(f'<rect x="{lx}" y="{H - 52}" width="12" height="12" fill="{COLS[j]}"/>')
        out.append(f'<text x="{lx + 18}" y="{H - 42}" fill="#222">{m}</text>')
        lx += 330
    out.append(f'<text x="100" y="{H - 18}" fill="#555">가정: 시험 집합의 건강 디스크 경보 몫이 정리 뒤 건강 디스크 전체에 그대로 옮겨진다(원문은 시험 집합 구성을 적지 않는다)</text>')
    write("fig01_precision_at_population.svg", out)


def fig02(c10):
    """그림 6 을 선형 세로축으로 다시 그림."""
    W, H = 900, 430
    L, R, T, B = 80, 700, 70, 350
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">원문 그림 6 을 같은 간격 눈금으로 다시 그리면</text>')
    out.append('<text x="20" y="46" fill="#555">원문 그림 6 의 세로축은 값 이름(98 · 97 · 92 · 84 ...)을 같은 간격으로 늘어놓은 범주 축이다. 값은 점이 앉은 눈금 이름을 그대로 옮겼다</text>')
    lo, hi = 60, 100

    def Y(v):
        return B - (v - lo) / (hi - lo) * (B - T)

    def X(d):
        return L + d / 32 * (R - L)
    for v in range(60, 101, 5):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v}</text>')
    for d in (1, 3, 10, 30):
        out.append(f'<text x="{X(d):.1f}" y="{B + 20}" text-anchor="middle" fill="#333">{d}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 42}" text-anchor="middle" fill="#555">교체 며칠 전 스냅샷인가 (일)</text>')
    out.append(f'<text x="22" y="{(T + B) / 2:.0f}" transform="rotate(-90 22 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">교체로 맞힌 교체 디스크 몫 (%)</text>')
    labels = []
    for j, s in enumerate(("SgtA", "HitA", "SgtB", "HitB")):
        v = c10[s]["values"]
        pts = [(X(d), Y(v[d])) for d in (1, 3, 10, 30)]
        dash = '' if j < 2 else ' stroke-dasharray="6 4"'
        out.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + f'" fill="none" stroke="{COLS[j]}" stroke-width="2"{dash}/>')
        for (x, y), d in zip(pts, (1, 3, 10, 30)):
            out.append(marker(MARK[j], x, y, COLS[j]))
        labels.append([pts[-1][1], s, j])
    labels.sort()
    for k in range(1, len(labels)):
        labels[k][0] = max(labels[k][0], labels[k - 1][0] + 15)
    names = {"SgtA": "SgtA (표 3 모형)", "HitA": "HitA (표 3 모형)", "SgtB": "SgtB (옮겨 배운 모형)", "HitB": "HitB (옮겨 배운 모형)"}
    for y, s, j in labels:
        out.append(f'<text x="{X(30) + 12:.1f}" y="{y + 4:.1f}" fill="#222">{names[s]} {c10[s]["values"][30]}</text>')
    out.append(f'<text x="80" y="{H - 14}" fill="#555">원문은 이 그림에서 교체 디스크 쪽(재현율)만 보이고, 같은 스냅샷에서 건강한 디스크에 몇 번 경보가 났는지는 적지 않는다</text>')
    write("fig02_fig6_linear_axis.svg", out)


def fig03(c3):
    """그림 4: 판마다 가운데값이 든 구간, 구간 가운데로 센 평균, 원문이 쓴 창."""
    W, H = 900, 390
    L, R, T, B = 150, 820, 80, 330
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">창 길이는 그림 4 분포의 가운데값인가 — 막대를 세어 본 것</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 3. 회색 띠 = 가운데값이 든 막대 구간, 동그라미 = 구간 가운데로 센 평균, 주황 네모 = 원문 3.3절이 쓴 창 길이</text>')
    names = list(c3)

    def X(d):
        return L + d / 30 * (R - L)
    for d in range(0, 31, 5):
        out.append(f'<line x1="{X(d):.1f}" y1="{T - 10}" x2="{X(d):.1f}" y2="{B}" stroke="#ececec"/>')
        out.append(f'<text x="{X(d):.1f}" y="{B + 18}" text-anchor="middle" fill="#555">{d}</text>')
    out.append(f'<text x="{(L + R) / 2:.0f}" y="{B + 40}" text-anchor="middle" fill="#555">교체 며칠 전 (일)</text>')
    rowh = (B - T) / len(names)
    for i, n in enumerate(names):
        v = c3[n]
        y = T + i * rowh + rowh / 2
        for a, b in v["median_bins"]:
            out.append(f'<rect x="{X(a):.1f}" y="{y - 9:.1f}" width="{X(b) - X(a):.1f}" height="18" fill="#c8c8c8"/>')
        mx = min(v["mean_from_bin_mid"], 30)
        out.append(marker("circle", X(mx), y, COLS[0]))
        out.append(marker("square", X(v["window"]), y, COLS[1]))
        out.append(f'<text x="{L - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#222">{n.replace("SMART_", "SMART ").replace("_RAW", " raw")} (n={v["n"]})</text>')
    out.append(f'<text x="80" y="{H - 14}" fill="#555">원문 2.2절: 창 = 변화점 시각 분포의 가운데값. 여섯 가운데 셋(5 raw · 7 raw · 240 raw)은 창이 가운데값 구간 밖이다</text>')
    write("fig03_window_vs_fig4.svg", out)


def fig04(c8):
    W, H = 760, 380
    L, R, T, B = 80, 700, 70, 300
    out = svg_open(W, H)
    out.append('<text x="20" y="26" font-size="15" font-weight="bold">표 5 의 재현율 차이를 특징과 학습기로 나누면</text>')
    out.append('<text x="20" y="46" fill="#555">내 셈 8. 같은 결정 나무(DT)를 SMART 전부(표 3)와 다섯(표 5)에서 맞대고, RGF 와 DT 를 SMART 전부에서 맞댔다</text>')

    def Y(v):
        return B - v * (B - T)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}" stroke="#ececec"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.2f}</text>')
    out.append(f'<text x="22" y="{(T + B) / 2:.0f}" transform="rotate(-90 22 {(T + B) / 2:.0f})" text-anchor="middle" fill="#555">교체 재현율</text>')
    gw = (R - L) / 2
    for i, m in enumerate(("SgtA", "HitA")):
        d = c8[m]
        vals = [("DT · SMART 다섯", d["DT_five"]), ("DT · SMART 전부", d["DT_all"]), ("RGF · SMART 전부", d["RGF_all"])]
        bw = gw / 5
        for j, (lab, v) in enumerate(vals):
            x = L + i * gw + gw * 0.12 + j * (bw + 8)
            out.append(f'<rect x="{x:.1f}" y="{Y(v):.1f}" width="{bw:.1f}" height="{B - Y(v):.1f}" fill="{COLS[j]}"/>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{Y(v) - 5:.1f}" text-anchor="middle" fill="#222">{v:.2f}</text>')
        out.append(f'<text x="{L + i * gw + gw / 2:.1f}" y="{B + 20}" text-anchor="middle" fill="#333">{m}: 특징 몫 {d["feature_part"]:.2f} · 학습기 몫 {d["learner_part"]:.2f}</text>')
    lx = 80
    for j, lab in enumerate(("DT · SMART 다섯 (표 5)", "DT · SMART 전부 (표 3)", "RGF · SMART 전부 (표 3)")):
        out.append(f'<rect x="{lx}" y="{H - 36}" width="12" height="12" fill="{COLS[j]}"/>')
        out.append(f'<text x="{lx + 18}" y="{H - 26}" fill="#222">{lab}</text>')
        lx += 220
    write("fig04_recall_decomposition.svg", out)


def main():
    checks = dict(calc1_table1=calc1_table1(), calc2_table2=calc2_table2(), calc3_fig4=calc3_fig4(),
                  calc4_fscore=calc4_fscore(), calc5_test_ratio=calc5_test_ratio(),
                  calc6_population_precision=calc6_population_precision(), calc7_split_spread=calc7_split_spread(),
                  calc8_recall_decomposition=calc8_recall_decomposition(), calc9_transfer=calc9_transfer(),
                  calc10_fig6=calc10_fig6(), calc11_dropped_replaced=calc11_dropped_replaced(),
                  calc12_fig2=calc12_fig2())
    (HERE / "checks_botezatu.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in checks.items():
        print("==", k)
        print(json.dumps(v, ensure_ascii=False))
    fig01(checks["calc6_population_precision"])
    fig02(checks["calc10_fig6"])
    fig03(checks["calc3_fig4"])
    fig04(checks["calc8_recall_decomposition"])


if __name__ == "__main__":
    main()
