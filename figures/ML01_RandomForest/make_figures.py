"""Breiman (Machine Learning 2001) Random Forests 노트의 책상 셈 1 ~ 14 와 내 그림 셋.

python make_figures.py
- 입력: read_figures.py 가 쓴 figures_rf.json (그림 1 ~ 6 을 픽셀로 읽은 값)
  과 아래 상수(표 1 ~ 8 과 본문 숫자, 게재판에서 옮겼다).
- 출력: checks_rf.json, fig01 ~ fig03 SVG. 표준 라이브러리만 쓴다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figures_rf.json").read_text(encoding="utf-8"))

# 표 1: 이름 -> (학습 수, 시험 수 또는 None, 입력 수 M, 부류 수)
TABLE1 = {
    "Glass": (214, None, 9, 6), "Breast cancer": (699, None, 9, 2), "Diabetes": (768, None, 8, 2),
    "Sonar": (208, None, 60, 2), "Vowel": (990, None, 10, 11), "Ionosphere": (351, None, 34, 2),
    "Vehicle": (846, None, 18, 4), "Soybean": (685, None, 35, 19), "German credit": (1000, None, 24, 2),
    "Image": (2310, None, 19, 7), "Ecoli": (336, None, 7, 8), "Votes": (435, None, 16, 2),
    "Liver": (345, None, 6, 2), "Letters": (15000, 5000, 16, 26), "Sat-images": (4435, 2000, 36, 6),
    "Zip-code": (7291, 2007, 256, 10), "Waveform": (300, 3000, 21, 3), "Twonorm": (300, 3000, 20, 2),
    "Threenorm": (300, 3000, 20, 2), "Ringnorm": (300, 3000, 20, 2),
}
# 표 2 (Forest-RI): Adaboost, 고른 것(selection), 입력 하나(F = 1), 나무 하나 (%)
TABLE2 = {
    "Glass": (22.0, 20.6, 21.2, 36.9), "Breast cancer": (3.2, 2.9, 2.7, 6.3),
    "Diabetes": (26.6, 24.2, 24.3, 33.1), "Sonar": (15.6, 15.9, 18.0, 31.7),
    "Vowel": (4.1, 3.4, 3.3, 30.4), "Ionosphere": (6.4, 7.1, 7.5, 12.7),
    "Vehicle": (23.2, 25.8, 26.4, 33.1), "German credit": (23.5, 24.4, 26.2, 33.3),
    "Image": (1.6, 2.1, 2.7, 6.4), "Ecoli": (14.8, 12.8, 13.0, 24.5), "Votes": (4.8, 4.1, 4.6, 7.4),
    "Liver": (30.7, 25.1, 24.7, 40.6), "Letters": (3.4, 3.5, 4.7, 19.8),
    "Sat-images": (8.8, 8.6, 10.5, 17.2), "Zip-code": (6.2, 6.3, 7.8, 20.6),
    "Waveform": (17.8, 17.2, 17.3, 34.0), "Twonorm": (4.9, 3.9, 3.9, 24.7),
    "Threenorm": (18.8, 17.5, 17.5, 38.4), "Ringnorm": (6.9, 4.9, 4.9, 25.7),
}
# 표 3 (Forest-RC): Adaboost, 고른 것, 특징 둘(F = 2), 나무 하나 (%)
TABLE3 = {
    "Glass": (22.0, 24.4, 23.5, 42.4), "Breast cancer": (3.2, 3.1, 2.9, 5.8),
    "Diabetes": (26.6, 23.0, 23.1, 32.1), "Sonar": (15.6, 13.6, 13.8, 31.7),
    "Vowel": (4.1, 3.3, 3.3, 30.4), "Ionosphere": (6.4, 5.5, 5.7, 14.2),
    "Vehicle": (23.2, 23.1, 22.8, 39.1), "German credit": (23.5, 22.8, 23.8, 32.6),
    "Image": (1.6, 1.6, 1.8, 6.0), "Ecoli": (14.8, 12.9, 12.4, 25.3), "Votes": (4.8, 4.1, 4.0, 8.6),
    "Liver": (30.7, 27.3, 27.2, 40.3), "Letters": (3.4, 3.4, 4.1, 23.8),
    "Sat-images": (8.8, 9.1, 10.2, 17.3), "Zip-code": (6.2, 6.2, 7.2, 22.7),
    "Waveform": (17.8, 16.0, 16.1, 33.2), "Twonorm": (4.9, 3.8, 3.9, 20.9),
    "Threenorm": (18.8, 16.8, 16.9, 34.8), "Ringnorm": (6.9, 4.8, 4.6, 24.6),
}
# 표 4: 잡음 5 % 로 늘어난 오차의 비율 (%): Adaboost, Forest-RI, Forest-RC
TABLE4 = {
    "Glass": (1.6, 0.4, -0.4), "Breast cancer": (43.2, 1.8, 11.1), "Diabetes": (6.8, 1.7, 2.8),
    "Sonar": (15.1, -6.6, 4.2), "Ionosphere": (27.7, 3.8, 5.7), "Soybean": (26.9, 3.2, 8.5),
    "Ecoli": (7.5, 7.9, 7.8), "Votes": (48.9, 6.3, 4.6), "Liver": (10.3, -0.2, 4.8),
}
# 5.1 절: Soybean 은 표 2 · 3 에 없고 본문에만 있다. Adaboost 5.8, RI(F = 12) 5.3, RC(F = 8) 5.5
SOYBEAN = (5.8, 5.3, 5.5)
# 표 6: 평균 제곱 시험 오차. Bagging, Adaptive bagging, Forest (눈금 배수는 원문 그대로 둔다)
TABLE6 = {
    "Boston Housing": (11.4, 9.7, 10.2), "Ozone": (17.8, 17.8, 16.3), "Servo": (24.5, 25.1, 24.6),
    "Abalone": (4.9, 4.9, 4.6), "Robot Arm": (4.7, 2.8, 4.2), "Friedman #1": (6.3, 4.1, 5.7),
    "Friedman #2": (21.5, 21.5, 19.6), "Friedman #3": (24.8, 24.8, 21.6),
}
# 표 7: 시험 오차, OB 오차, PE*(tree), Cor
TABLE7 = {
    "Boston Housing": (10.2, 11.6, 26.3, 0.45), "Ozone": (16.3, 17.6, 32.5, 0.55),
    "Servo": (24.6, 27.9, 56.4, 0.56), "Abalone": (4.6, 4.6, 8.3, 0.56),
    "Robot Arm": (4.2, 3.7, 9.1, 0.41), "Friedman #1": (5.7, 6.3, 15.3, 0.41),
    "Friedman #2": (19.6, 20.4, 40.7, 0.51), "Friedman #3": (21.6, 22.9, 48.3, 0.49),
}
# 표 8: With bagging, With noise
TABLE8 = {
    "Boston Housing": (10.2, 9.1), "Ozone": (17.8, 16.3), "Servo": (24.6, 23.2), "Abalone": (4.6, 4.7),
    "Robot Arm": (4.2, 3.9), "Friedman #1": (5.7, 5.1), "Friedman #2": (19.6, 20.4),
    "Friedman #3": (21.6, 19.8),
}
# 9 절: 약한 입력 1,000 개. (F, 시험 오차, strength, correlation, 본문 c/s2, 나무 하나 오차)
SEC9 = [(1, 0.107, 0.069, 0.012, 2.5, 0.80), (10, 0.030, 0.22, 0.045, 0.91, 0.65),
        (25, 0.028, 0.28, 0.065, 0.83, 0.60)]
SEC9_BAYES, SEC9_NB = 0.010, 0.062


def r(x, k=4):
    return None if x is None else round(x, k)


def mean(xs):
    return sum(xs) / len(xs)


C = {}

# 셈 1. 표 2 · 3 을 자료마다 맞대기
def table_summary(tab, name_sel, name_alt):
    d_sel = {k: v[1] - v[0] for k, v in tab.items()}
    return {
        "datasets": len(tab),
        "mean_adaboost": r(mean([v[0] for v in tab.values()]), 3),
        f"mean_{name_sel}": r(mean([v[1] for v in tab.values()]), 3),
        f"mean_{name_alt}": r(mean([v[2] for v in tab.values()]), 3),
        "mean_one_tree": r(mean([v[3] for v in tab.values()]), 3),
        "forest_lower_than_adaboost": sum(1 for x in d_sel.values() if x < 0),
        "tie": sum(1 for x in d_sel.values() if x == 0),
        "forest_higher_than_adaboost": [k for k, x in d_sel.items() if x > 0],
        "diff_forest_minus_adaboost": {k: r(x, 1) for k, x in d_sel.items()},
        "median_diff": r(sorted(d_sel.values())[len(d_sel) // 2], 2),
        f"mean_abs_{name_sel}_minus_{name_alt}": r(mean([abs(v[1] - v[2]) for v in tab.values()]), 3),
        f"{name_sel}_worse_than_{name_alt}": [k for k, v in tab.items() if v[1] > v[2]],
        "forest_over_one_tree": {k: r(v[1] / v[3], 3) for k, v in tab.items()},
        "forest_over_one_tree_range": [r(min(v[1] / v[3] for v in tab.values()), 3),
                                       r(max(v[1] / v[3] for v in tab.values()), 3)],
    }


C["c01_table2_RI"] = table_summary(TABLE2, "selection", "single")
C["c01_table3_RC"] = table_summary(TABLE3, "selection", "two")
C["c01_RI_vs_RC_selection"] = {
    "RC_lower": [k for k in TABLE2 if TABLE3[k][1] < TABLE2[k][1]],
    "RI_lower": [k for k in TABLE2 if TABLE3[k][1] > TABLE2[k][1]],
    "same": [k for k in TABLE2 if TABLE3[k][1] == TABLE2[k][1]],
}
C["c01_table1_vs_table2"] = {
    "table1_rows": len(TABLE1), "table2_rows": len(TABLE2),
    "missing_from_table2": [k for k in TABLE1 if k not in TABLE2],
    "uci_small_in_table1": sum(1 for v in TABLE1.values() if v[1] is None),
}

# 셈 2. 「F = log2 M + 1 보다 작은 첫 정수」 와 int(log2 M + 1) 가 갈리는 자료
f_rows = {}
for k, (n, nt, m, _) in TABLE1.items():
    v = math.log2(m) + 1
    as_int = int(v)
    first_less = math.ceil(v) - 1  # v 보다 작은 가장 큰 정수
    f_rows[k] = {"M": m, "log2M_plus_1": r(v, 3), "int": as_int, "first_integer_less": first_less,
                 "differs": as_int != first_less}
C["c02_F_values"] = {"rows": f_rows, "differs_on": [k for k, v in f_rows.items() if v["differs"]],
                      "sec9_M1000_int": int(math.log2(1000) + 1)}

# 셈 3. 부트스트랩에서 빠지는 몫과 OOB 투표에 드는 나무 수
oob = {}
for k in ("Sonar", "Glass", "Diabetes", "Letters", "Zip-code"):
    n = TABLE1[k][0] if k not in ("Sonar", "Glass", "Diabetes") else round(TABLE1[k][0] * 0.9)
    p_out = (1 - 1 / n) ** n
    oob[k] = {"N_used": n, "left_out_share": r(p_out, 4), "oob_trees_of_100": r(100 * p_out, 1)}
C["c03_oob_share"] = {"rows": oob, "limit_1_over_e": r(math.exp(-1), 4),
                       "note": "작은 자료는 10 % 를 뗀 90 % 가 학습이라 N 을 0.9 배로 두었다"}

# 셈 4. 계산 시간 비 F log2(N) / M (zip-code, F = 1)
n_zip, m_zip = TABLE1["Zip-code"][0], TABLE1["Zip-code"][2]
ratio = 1 * math.log2(n_zip) / m_zip
C["c04_time_ratio"] = {
    "formula_value": r(ratio, 4), "speedup_formula": r(1 / ratio, 1), "text_value": 0.025,
    "text_speedup": 40, "N_that_gives_0.025": r(2 ** (0.025 * m_zip), 1),
    "with_ln": r(math.log(n_zip) / m_zip, 4),
    "per_tree_minutes_RI": 4.0 / 100,
    "per_tree_minutes_adaboost_if_100_trees": r(180 / 100, 2),
    "per_tree_minutes_adaboost_if_50_trees": r(180 / 50, 2),
    "note": "Adaboost 는 「almost three hours」 라 180 분을 위 끝으로 둔다. zip-code 의 Adaboost 나무 수는 4 절이 100 이라 적는다",
}

# 셈 5. 9 절의 c/s2 를 다시 세고 정리 2.3 의 위 끝과 실제 오차를 맞대기
sec9 = []
for f, err, s, rho, cs_text, tree_err in SEC9:
    cs = rho / s ** 2
    lo = (rho - 0.0005) / (s + 0.005) ** 2
    hi = (rho + 0.0005) / (s - 0.005) ** 2
    bound = rho * (1 - s ** 2) / s ** 2
    sec9.append({"F": f, "c_s2": r(cs, 3), "c_s2_text": cs_text, "c_s2_rounding_range": [r(lo, 3), r(hi, 3)],
                 "bound": r(bound, 3), "test_error": err, "bound_over_error": r(bound / err, 1),
                 "tree_error": tree_err, "forest_over_tree_error": r(err / tree_err, 3)})
C["c05_sec9"] = {"rows": sec9, "bayes": SEC9_BAYES, "naive_bayes": SEC9_NB,
                  "best_minus_bayes_pp": r((SEC9[2][1] - SEC9_BAYES) * 100, 1), "chance_error_10_classes": 0.9}

# 셈 6. 그림 1 ~ 3 의 읽은 값으로 c/s2 와 정리 2.3 의 위 끝
def series(fig, panel, name):
    return [p["value"] for p in FIG[fig][panel]["series"][name]]


fig_rows = {}
for fig, label in (("fig1", "sonar, Forest-RI"), ("fig2", "breast, Forest-RC (L = 3)"),
                   ("fig3", "satellite, Forest-RC (L = 2)")):
    s = series(fig, "strength_correlation", "strength")
    c = series(fig, "strength_correlation", "correlation")
    te = series(fig, "test_ob_error", "test_error")
    ob = series(fig, "test_ob_error", "ob_error")
    n = len(s)
    if fig == "fig1":  # F = 50 은 점이 오른쪽 틀에 걸려 읽지 않는다
        n = 49
    rows = []
    for i in range(n):
        if None in (s[i], c[i], te[i], ob[i]):
            continue
        cs = c[i] / s[i] ** 2
        rows.append({"F": i + 1, "strength": s[i], "corr": c[i], "c_s2": r(cs, 3),
                     "bound": r(c[i] * (1 - s[i] ** 2) / s[i] ** 2, 3),
                     "test_error_pct": te[i], "ob_error_pct": ob[i]})
    best_te = min(rows, key=lambda d: d["test_error_pct"])
    best_ob = min(rows, key=lambda d: d["ob_error_pct"])
    best_cs = min(rows, key=lambda d: d["c_s2"])
    first, last = rows[0], rows[-1]
    d_te = [rows[i + 1]["test_error_pct"] - rows[i]["test_error_pct"] for i in range(len(rows) - 1)]
    d_ob = [rows[i + 1]["ob_error_pct"] - rows[i]["ob_error_pct"] for i in range(len(rows) - 1)]
    fig_rows[fig] = {
        "label": label, "points": len(rows),
        "one_px": {"strength_axis": FIG[fig]["strength_correlation"]["one_px_in_y_units"],
                   "error_axis_pct": FIG[fig]["test_ob_error"]["one_px_in_y_units"]},
        "strength_first_last": [first["strength"], last["strength"]],
        "corr_first_last": [first["corr"], last["corr"]],
        "argmin_test_error": [best_te["F"], best_te["test_error_pct"]],
        "argmin_ob_error": [best_ob["F"], best_ob["ob_error_pct"]],
        "argmin_c_s2": [best_cs["F"], best_cs["c_s2"]],
        "c_s2_range": [min(d["c_s2"] for d in rows), max(d["c_s2"] for d in rows)],
        "bound_range": [min(d["bound"] for d in rows), max(d["bound"] for d in rows)],
        "bound_over_test_error_range": [r(min(d["bound"] / (d["test_error_pct"] / 100) for d in rows), 2),
                                        r(max(d["bound"] / (d["test_error_pct"] / 100) for d in rows), 2)],
        "test_error_range_pct": [min(d["test_error_pct"] for d in rows), max(d["test_error_pct"] for d in rows)],
        "mean_ob_minus_test_pp": r(mean([d["ob_error_pct"] - d["test_error_pct"] for d in rows]), 3),
        "ob_above_test_count": sum(1 for d in rows if d["ob_error_pct"] > d["test_error_pct"]),
        "mean_abs_step_test_pp": r(mean([abs(x) for x in d_te]), 3),
        "mean_abs_step_ob_pp": r(mean([abs(x) for x in d_ob]), 3),
        "rows": rows,
    }
f1 = {d["F"]: d for d in fig_rows["fig1"]["rows"]}
fig_rows["fig1"]["strength_F4_F10_F49"] = [f1[4]["strength"], f1[10]["strength"], f1[49]["strength"]]
fig_rows["fig1"]["corr_F4_F10_F49"] = [f1[4]["corr"], f1[10]["corr"], f1[49]["corr"]]
fig_rows["fig1"]["mean_test_F1_8_vs_F40_49"] = [r(mean([f1[i]["test_error_pct"] for i in range(1, 9)]), 2),
                                                r(mean([f1[i]["test_error_pct"] for i in range(40, 50)]), 2)]
C["c06_fig1_3"] = fig_rows

# 셈 7. 표 4 의 상대 증가를 백분율 점으로 어림
t4 = {}
for k, (a, ri, rc) in TABLE4.items():
    if k == "Soybean":
        base = SOYBEAN
    else:
        base = (TABLE2[k][0], min(TABLE2[k][1], TABLE2[k][2]), min(TABLE3[k][1], TABLE3[k][2]))
    t4[k] = {"base_pct": base, "increase_pp": [r(base[0] * a / 100, 2), r(base[1] * ri / 100, 2), r(base[2] * rc / 100, 2)]}
C["c07_table4_pp"] = {
    "rows": t4,
    "mean_relative": [r(mean([v[i] for v in TABLE4.values()]), 2) for i in range(3)],
    "mean_pp": [r(mean([v["increase_pp"][i] for v in t4.values()]), 3) for i in range(3)],
    "adaboost_pp_max": max((v["increase_pp"][0], k) for k, v in t4.items()),
    "note": "기본 오차는 표 2 · 3 (Soybean 은 5.1 절) 값이고, 표 4 는 다른 50 번 실행이라 어림이다. RI · RC 는 표 2 · 3 의 두 F 가운데 낮은 쪽",
}

# 셈 8. 표 6 의 문장 확인
C["c08_table6"] = {
    "forest_not_better_than_bagging": [k for k, v in TABLE6.items() if v[2] >= v[0]],
    "adaptive_improved": [k for k, v in TABLE6.items() if v[1] < v[0]],
    "adaptive_same_or_worse": [k for k, v in TABLE6.items() if v[1] >= v[0]],
    "forest_minus_bagging": {k: r(v[2] - v[0], 2) for k, v in TABLE6.items()},
    "forest_minus_adaptive": {k: r(v[2] - v[1], 2) for k, v in TABLE6.items()},
}

# 셈 9. 정리 11.2 를 표 7 로: 오차 / PE*(tree) 와 Cor
t7 = {}
for k, (te, ob, pt, cor) in TABLE7.items():
    t7[k] = {"test_over_tree": r(te / pt, 3), "ob_over_tree": r(ob / pt, 3), "cor": cor,
             "test_over_tree_min_by_rounding": r((te - 0.05) / (pt + 0.05), 3),
             "ob_over_tree_min_by_rounding": r((ob - 0.05) / (pt + 0.05), 3),
             "cor_max_by_rounding": r(cor + 0.005, 3),
             "ob_minus_test": r(ob - te, 2)}
C["c09_table7"] = {
    "rows": t7,
    "test_exceeds_cor_beyond_rounding": [k for k, v in t7.items() if v["test_over_tree_min_by_rounding"] > v["cor_max_by_rounding"]],
    "ob_exceeds_cor_beyond_rounding": [k for k, v in t7.items() if v["ob_over_tree_min_by_rounding"] > v["cor_max_by_rounding"]],
    "ob_higher_than_test": [k for k, v in t7.items() if v["ob_minus_test"] > 0],
}

# 셈 10. 표 8 과 표 6 · 7 맞대기
C["c10_table8"] = {
    "with_bagging_vs_table6_forest": {k: [TABLE8[k][0], TABLE6[k][2]] for k in TABLE8},
    "mismatch": [k for k in TABLE8 if TABLE8[k][0] != TABLE6[k][2]],
    "noise_vs_best_of_table6": {k: [TABLE8[k][1], min(TABLE6[k])] for k in ("Boston Housing", "Ozone")},
    "noise_better_than_bagging_forest": [k for k in TABLE8 if TABLE8[k][1] < TABLE8[k][0]],
}

# 셈 11. 10 절의 변수 중요도(그림 4 ~ 6)
def imp(fig):
    return {p["variable"]: p["value"] for p in FIG[fig]["points"]}


i4, i5, i6 = imp("fig4"), imp("fig5"), imp("fig6")
rank = lambda d: [k for k, v in sorted(((k, v) for k, v in d.items() if v is not None), key=lambda t: -t[1])]
C["c11_importance"] = {
    "fig4_diabetes_RI_F1": i4, "fig4_rank": rank(i4), "fig4_one_px": FIG["fig4"]["one_px"],
    "fig5_diabetes_RC_F2": i5, "fig5_rank": rank(i5), "fig5_one_px": FIG["fig5"]["one_px"],
    "fig6_votes": i6, "fig6_rank_top3": rank(i6)[:3], "fig6_one_px": FIG["fig6"]["one_px"],
    "votes_var4_error_multiple": r(1 + i6[4] / 100, 2),
    "diabetes_reruns_pct": {"all": 23.1, "var2": 29.7, "var2+8": 29.4, "var2+6": 26.4},
    "drop_by_adding_8_pp": r(29.7 - 29.4, 1), "drop_by_adding_6_pp": r(29.7 - 26.4, 1),
    "diabetes_all_vs_tables": {"text": 23.1, "table2_RI": TABLE2["Diabetes"][1:3], "table3_RC": TABLE3["Diabetes"][1:3]},
    "negative_importance": {"fig4": [k for k, v in i4.items() if v is not None and v < 0],
                            "fig5": [k for k, v in i5.items() if v is not None and v < 0],
                            "fig6": [k for k, v in i6.items() if v is not None and v < 0]},
}

# 셈 12. 식 (8) 과 (A2) 를 작은 수로
p1, p2 = 0.6, 0.3
C["c12_equations"] = {
    "A2_example": {"p1": p1, "p2": p2, "E_rmg": r(p1 - p2, 3), "E_rmg2": r(p1 + p2, 3),
                   "var_correct": r(p1 + p2 - (p1 - p2) ** 2, 4), "sd_correct": r(math.sqrt(p1 + p2 - (p1 - p2) ** 2), 4),
                   "sd_printed_plus": r(math.sqrt(p1 + p2 + (p1 - p2) ** 2), 4)},
    "eq8_example": {
        "note": "Θ 두 값이 반반, 한 쪽은 rmg 가 늘 +1(평균 1, 분산 0), 다른 쪽은 +1 · -1 반반(평균 0, 분산 1)",
        "s": 0.5, "E_var": 0.5, "printed_middle": r((1 ** 2 + 0 ** 2) / 2 - 0.25, 3),
        "derived_middle": r((1 + 1) / 2 - 0.25, 3), "one_minus_s2": 0.75,
    },
}

# 셈 13. 나무 수 세기
C["c13_counts"] = {"sec6_sonar_trees": 50 * 100 * 80, "text": 400000,
                    "sec7_weights_kept": 75 - 25, "sec7_text": "w(1) ... w(50), 처음 25 버림"}

# 셈 14. 작은 자료의 10 % 시험 몫 하나에서 나오는 이항 표준 편차(참고값)
spread = {}
for k in ("Sonar", "Glass", "Liver", "Ionosphere", "Breast cancer", "Diabetes"):
    n_test = round(TABLE1[k][0] * 0.1)
    p_ = TABLE2[k][1] / 100
    sd_one = math.sqrt(p_ * (1 - p_) / n_test)
    spread[k] = {"test_examples_per_run": n_test, "p_forest_RI": p_,
                 "binomial_sd_one_run_pp": r(100 * sd_one, 2),
                 "if_100_runs_were_independent_pp": r(100 * sd_one / 10, 2),
                 "abs_diff_RI_minus_adaboost_pp": r(abs(TABLE2[k][1] - TABLE2[k][0]), 1)}
C["c14_spread_reference"] = {
    "rows": spread,
    "note": "100 번의 시험 몫은 같은 자료에서 다시 뽑아 서로 겹치므로 독립이 아니고, Adaboost 와 같은 분할을 썼는지도 적혀 있지 않다. 평균의 표준 오차는 이 값으로 정해지지 않는다",
}

(HERE / "checks_rf.json").write_text(json.dumps(C, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------- 내 그림 ----------------
def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="white"/>']


COL = {"fig1": "#1f5fa8", "fig2": "#c0392b", "fig3": "#2e8b57", "sec9": "#7a4fa0"}


def fig01():
    """정리 2.3 의 위 끝 ρ(1 - s^2)/s^2 대 실제 시험 오차 (로그 축)."""
    W, H, L, T, R, B = 760, 520, 80, 60, 230, 450
    lo, hi = 0.01, 4.0
    X = lambda v: L + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (W - L - R)
    Y = lambda v: B - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (B - T)
    o = svg_open(W, H)
    o.append('<text x="20" y="26" font-size="15" font-weight="bold">정리 2.3 의 위 끝과 실제 시험 오차 (가로 · 세로 모두 로그)</text>')
    o.append('<text x="20" y="44" fill="#555">점 하나가 F 하나. 그림 1 ~ 3 은 내가 픽셀로 읽은 strength · correlation · 시험 오차, 9 절은 본문 숫자</text>')
    for v in (0.01, 0.03, 0.1, 0.3, 1, 3):
        o.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="#eee"/>')
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="#eee"/>')
        o.append(f'<text x="{X(v):.1f}" y="{B + 18}" text-anchor="middle" fill="#555">{v:g}</text>')
        o.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555">{v:g}</text>')
    o.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{B - T}" fill="none" stroke="#333"/>')
    o.append(f'<line x1="{X(lo)}" y1="{Y(lo)}" x2="{X(hi)}" y2="{Y(hi)}" stroke="#999" stroke-dasharray="5,4"/>')
    o.append(f'<text x="{X(0.5):.1f}" y="{Y(0.5) + 16:.1f}" fill="#777">위 끝 = 실제</text>')
    o.append(f'<line x1="{L}" y1="{Y(1):.1f}" x2="{W - R}" y2="{Y(1):.1f}" stroke="#b33" stroke-dasharray="2,3"/>')
    o.append(f'<text x="{X(0.011):.1f}" y="{Y(1) - 6:.1f}" fill="#b33">위 끝 1 = 아무 말도 하지 않는 선</text>')
    for fig in ("fig1", "fig2", "fig3"):
        for d in C["c06_fig1_3"][fig]["rows"]:
            o.append(f'<circle cx="{X(d["test_error_pct"] / 100):.1f}" cy="{Y(d["bound"]):.1f}" r="3" '
                     f'fill="{COL[fig]}" fill-opacity="0.7"/>')
    for d in C["c05_sec9"]["rows"]:
        o.append(f'<rect x="{X(d["test_error"]) - 5:.1f}" y="{Y(d["bound"]) - 5:.1f}" width="10" height="10" fill="{COL["sec9"]}"/>')
        tx = X(d["test_error"]) + (-10 if d["F"] == 1 else 8)
        anchor = "end" if d["F"] == 1 else "start"
        o.append(f'<text x="{tx:.1f}" y="{Y(d["bound"]) + 4:.1f}" font-size="11" text-anchor="{anchor}" fill="{COL["sec9"]}">9 절 F = {d["F"]}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{B + 40}" text-anchor="middle">실제 시험 오차 (비율)</text>')
    o.append(f'<text x="22" y="{(T + B) / 2}" transform="rotate(-90 22 {(T + B) / 2})" text-anchor="middle">정리 2.3 의 위 끝</text>')
    lx = W - R + 20
    items = [("fig1", "그림 1 sonar, RI, F 1 ~ 49"), ("fig2", "그림 2 breast, RC, F 1 ~ 24"),
             ("fig3", "그림 3 satellite, RC, F 1 ~ 24"), ("sec9", "9 절 약한 입력 1,000 개")]
    for i, (k, t) in enumerate(items):
        y = T + 20 + i * 24
        if k == "sec9":
            o.append(f'<rect x="{lx}" y="{y - 5}" width="10" height="10" fill="{COL[k]}"/>')
        else:
            o.append(f'<circle cx="{lx + 5}" cy="{y}" r="4" fill="{COL[k]}"/>')
        o.append(f'<text x="{lx + 16}" y="{y + 4}" font-size="11">{t}</text>')
    f1, f2, f3 = (C["c06_fig1_3"][k] for k in ("fig1", "fig2", "fig3"))
    notes = [f"sonar: 위 끝 {f1['bound_range'][0]:.2f} ~ {f1['bound_range'][1]:.2f}",
             f"breast: 위 끝 {f2['bound_range'][0]:.3f} ~ {f2['bound_range'][1]:.3f}",
             f"satellite: 위 끝 {f3['bound_range'][0]:.2f} ~ {f3['bound_range'][1]:.2f}",
             "9 절: 위 끝 / 실제 = " + " · ".join(str(d["bound_over_error"]) for d in C["c05_sec9"]["rows"])]
    for i, t in enumerate(notes):
        o.append(f'<text x="{lx}" y="{T + 140 + i * 18}" font-size="11" fill="#333">{t}</text>')
    o.append("</svg>")
    (HERE / "fig01_bound_vs_error.svg").write_text("\n".join(o), encoding="utf-8")


def fig02():
    """그림 1(sonar) 을 다시 그리기: 위 판 c/s2, 아래 판 시험 · OB 오차. 가장 낮은 F 에 세로선."""
    rows = C["c06_fig1_3"]["fig1"]["rows"]
    W, H, L, R = 760, 560, 70, 30
    o = svg_open(W, H)
    o.append('<text x="20" y="26" font-size="15" font-weight="bold">그림 1 (sonar, Forest-RI) 을 읽은 값으로 다시: c/s2 가 가장 낮은 F 와 오차가 가장 낮은 F</text>')
    X = lambda f: L + (f - 1) / 48 * (W - L - R)
    panels = [(60, 250, "c/s2 = correlation / strength^2", [("c_s2", "#333", None)], 2.6, 3.2),
              (310, 500, "오차 (%)", [("test_error_pct", COL["fig1"], "시험"), ("ob_error_pct", "#e08a00", "OB")], 13.5, 19.5)]
    for top, bot, title, keys, ylo, yhi in panels:
        Y = lambda v: bot - (v - ylo) / (yhi - ylo) * (bot - top)
        o.append(f'<rect x="{L}" y="{top}" width="{W - L - R}" height="{bot - top}" fill="none" stroke="#333"/>')
        o.append(f'<text x="{L}" y="{top - 8}" font-weight="bold">{title}</text>')
        step = 0.1 if yhi - ylo < 1 else 1.0
        v = math.ceil(ylo / step) * step
        while v <= yhi + 1e-9:
            o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="#eee"/>')
            o.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#555" font-size="11">{v:.1f}</text>')
            v += step
        for f in (1, 10, 20, 30, 40, 49):
            o.append(f'<text x="{X(f):.1f}" y="{bot + 16}" text-anchor="middle" fill="#555" font-size="11">{f}</text>')
        for key, col, lab in keys:
            pts = " ".join(f"{X(d['F']):.1f},{Y(d[key]):.1f}" for d in rows)
            o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.5"/>')
            best = min(rows, key=lambda d: d[key])
            o.append(f'<line x1="{X(best["F"]):.1f}" y1="{top}" x2="{X(best["F"]):.1f}" y2="{bot}" stroke="{col}" stroke-dasharray="4,3"/>')
            txt = f'가장 낮은 F = {best["F"]} ({best[key]:.2f})' if lab is None else f'{lab} 가장 낮은 F = {best["F"]} ({best[key]:.1f}%)'
            ty = bot - 10 if lab == "OB" else top + 16
            o.append(f'<text x="{X(best["F"]) + 5:.1f}" y="{ty}" fill="{col}" font-size="11">{txt}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 20}" text-anchor="middle">F (마디마다 무작위로 고르는 입력 수)</text>')
    o.append("</svg>")
    (HERE / "fig02_sonar_cs2_and_error.svg").write_text("\n".join(o), encoding="utf-8")


def fig03():
    """표 2 · 3: 자료마다 숲(고른 것) - Adaboost, 백분율 점."""
    names = list(TABLE2)
    W, L, R, T = 760, 150, 40, 70
    rowh = 22
    H = T + rowh * len(names) + 76
    lo, hi = -6.0, 3.0
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    o = svg_open(W, H)
    o.append('<text x="20" y="26" font-size="15" font-weight="bold">표 2 · 3 을 자료마다: 숲(OOB 로 고른 F) 시험 오차 - Adaboost 시험 오차</text>')
    o.append('<text x="20" y="44" fill="#555">왼쪽이 숲이 낮은 쪽. 원 = Forest-RI(표 2), 네모 = Forest-RC(표 3). 단위는 백분율 점</text>')
    for v in range(-6, 4):
        o.append(f'<line x1="{X(v):.1f}" y1="{T - 8}" x2="{X(v):.1f}" y2="{T + rowh * len(names)}" stroke="{"#999" if v == 0 else "#eee"}"/>')
        o.append(f'<text x="{X(v):.1f}" y="{T + rowh * len(names) + 16}" text-anchor="middle" fill="#555" font-size="11">{v:+d}</text>')
    for i, k in enumerate(names):
        y = T + i * rowh + rowh / 2
        o.append(f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11">{k}</text>')
        a = TABLE2[k][1] - TABLE2[k][0]
        b = TABLE3[k][1] - TABLE3[k][0]
        o.append(f'<line x1="{X(a):.1f}" y1="{y:.1f}" x2="{X(b):.1f}" y2="{y:.1f}" stroke="#ccc"/>')
        o.append(f'<circle cx="{X(a):.1f}" cy="{y:.1f}" r="4.5" fill="{COL["fig1"]}"/>')
        o.append(f'<rect x="{X(b) - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{COL["fig2"]}"/>')
    ri, rc = C["c01_table2_RI"], C["c01_table3_RC"]
    o.append(f'<text x="{L}" y="{H - 30}" font-size="11" fill="#333">숲이 낮은 자료: RI {ri["forest_lower_than_adaboost"]} / 19, RC {rc["forest_lower_than_adaboost"]} / 19 '
             f'(같음 RI {ri["tie"]} · RC {rc["tie"]}).</text>')
    o.append(f'<text x="{L}" y="{H - 12}" font-size="11" fill="#333">작은 자료는 100 번 · 합성 자료는 50 번 돌린 평균이고, 흩어짐(표준 편차)은 적혀 있지 않다.</text>')
    o.append("</svg>")
    (HERE / "fig03_table2_3_forest_minus_adaboost.svg").write_text("\n".join(o), encoding="utf-8")


fig01()
fig02()
fig03()
print(json.dumps({k: v for k, v in C.items() if k != "c06_fig1_3"}, ensure_ascii=False, indent=1)[:9000])
for k in ("fig1", "fig2", "fig3"):
    print(k, {kk: vv for kk, vv in C["c06_fig1_3"][k].items() if kk != "rows"})
