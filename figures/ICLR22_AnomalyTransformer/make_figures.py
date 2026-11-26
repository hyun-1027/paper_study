"""Anomaly Transformer (ICLR 2022) 노트의 책상 확인 셈과 그림.

표준 라이브러리만 쓴다. python make_figures.py 로 셈 1 ~ 16 을 찍고 그림 넷을 쓴다.
그림 3 · 7 의 값은 read_figures.py 가 쓴 figures_anomaly_transformer.json 을 읽는다(없으면 멈춘다).
표의 숫자는 arXiv v5(2022-06-29, ICLR 2022 머리글, 20 쪽)에서 옮겼다. v4 와는 감사의 글 한 절만 다르다.
OmniAnomaly 의 숫자는 그 편의 camera-ready 판 표 2 에서, 이상 구간 수는 Telemanom arXiv v3 표 1 에서 옮겼다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = ["SMD", "MSL", "SMAP", "SWaT", "PSM"]

# ---------------------------------------------------------------- 원문 표 (단위 %)
# 표 1: 방법 -> 다섯 자료의 (P, R, F1)
T1_RAW = """
OCSVM 44.34 76.72 56.19 59.78 86.87 70.82 53.85 59.07 56.34 45.39 49.22 47.23 62.75 80.89 70.67
IsolationForest 42.31 73.29 53.64 53.94 86.54 66.45 52.39 59.07 55.53 49.29 44.95 47.02 76.09 92.45 83.48
LOF 56.34 39.86 46.68 47.72 85.25 61.18 58.93 56.33 57.60 72.15 65.43 68.62 57.89 90.49 70.61
Deep-SVDD 78.54 79.67 79.10 91.92 76.63 83.58 89.93 56.02 69.04 80.42 84.45 82.39 95.41 86.49 90.73
DAGMM 67.30 49.89 57.30 89.60 63.93 74.62 86.45 56.73 68.51 89.92 57.84 70.40 93.49 70.03 80.08
MMPCACD 71.20 79.28 75.02 81.42 61.31 69.95 88.61 75.84 81.73 82.52 68.29 74.73 76.26 78.35 77.29
VAR 78.35 70.26 74.08 74.68 81.42 77.90 81.38 53.88 64.83 81.59 60.29 69.34 90.71 83.82 87.13
LSTM 78.55 85.28 81.78 85.45 82.50 83.95 89.41 78.13 83.39 86.15 83.27 84.69 76.93 89.64 82.80
CL-MPPCA 82.36 76.07 79.09 73.71 88.54 80.44 86.13 63.16 72.88 76.78 81.50 79.07 56.02 99.93 71.80
ITAD 86.22 73.71 79.48 69.44 84.09 76.07 82.42 66.89 73.85 63.13 52.08 57.08 72.80 64.02 68.13
LSTM-VAE 75.76 90.08 82.30 85.49 79.94 82.62 92.20 67.75 78.10 76.00 89.50 82.20 73.62 89.92 80.96
BeatGAN 72.90 84.09 78.10 89.75 85.42 87.53 92.38 55.85 69.61 64.01 87.46 73.92 90.30 93.84 92.04
OmniAnomaly 83.68 86.82 85.22 89.02 86.37 87.67 92.49 81.99 86.92 81.42 84.30 82.83 88.39 74.46 80.83
InterFusion 87.02 85.43 86.22 81.28 92.70 86.62 89.77 88.52 89.14 80.59 85.58 83.01 83.61 83.45 83.52
THOC 79.76 90.95 84.99 88.45 90.97 89.69 92.06 89.34 90.68 83.94 86.36 85.13 88.14 90.99 89.54
Ours 89.40 95.45 92.33 92.09 95.15 93.59 94.13 99.40 96.69 91.55 96.73 94.07 96.91 98.90 97.89
"""
# 부록 표 4 ~ 9 · 11 · 12 의 줄 (같은 15 칸 꼴). 'Ours' 와 같은 줄은 넣지 않는다.
APPX_RAW = """
T4:layer1 87.15 92.87 89.92 90.36 94.11 92.19 93.65 99.03 96.26 92.61 91.92 92.27 97.20 97.50 97.35
T4:layer2 87.22 95.17 91.02 90.82 92.41 91.60 93.69 98.75 96.15 92.48 92.50 92.49 96.12 98.62 97.35
T4:layer3 87.27 93.89 90.46 91.61 88.81 90.19 93.40 98.83 96.04 88.75 91.22 89.96 77.25 94.53 85.02
T5:L2 85.26 74.80 79.69 85.58 81.30 83.39 91.25 56.77 70.00 79.90 87.45 83.51 70.24 96.34 81.24
T5:CE 88.23 81.85 84.92 90.07 86.44 88.22 92.37 64.08 75.67 62.78 81.50 70.93 70.71 94.68 80.96
T5:Wasserstein 78.80 71.86 75.17 60.77 36.47 45.58 90.46 57.62 70.40 92.00 71.63 80.55 68.25 92.18 78.43
T5:JSD 85.33 90.09 87.64 91.19 92.42 91.80 94.83 95.14 94.98 83.75 96.75 89.78 95.33 98.58 96.93
T6:Power-law 89.41 92.46 90.91 90.95 85.87 88.34 91.95 58.24 71.31 92.52 93.29 92.90 96.46 98.15 97.30
T7:Recon 78.63 65.29 71.35 79.15 78.07 78.61 89.38 56.35 69.12 76.81 86.89 81.53 69.84 94.73 80.40
T7:AssDis 86.74 88.42 87.57 91.20 89.81 90.50 91.56 90.41 90.98 97.27 89.48 93.21 97.80 93.25 95.47
T7:Addition 77.16 70.58 73.73 88.08 87.37 87.72 91.28 55.97 69.39 84.34 81.98 83.14 97.60 97.61 97.61
T8:L=1 89.24 93.73 91.43 91.99 97.59 94.71 93.58 99.35 96.38 91.57 95.33 93.42 96.74 98.09 97.41
T8:L=2 89.26 94.33 91.72 91.89 94.73 93.29 93.79 98.91 96.28 92.37 94.59 93.47 97.22 98.23 97.72
T8:L=4 89.59 95.76 92.58 91.88 95.40 93.61 93.75 99.13 96.37 93.37 93.45 93.41 97.30 97.58 97.44
T9:d=256 88.83 91.82 90.30 91.96 97.60 94.70 93.74 99.47 96.52 93.91 93.99 93.95 97.38 98.16 97.77
T9:d=1024 89.44 96.33 92.76 91.80 94.99 93.37 93.58 99.47 96.43 92.02 95.01 93.49 95.78 98.12 96.94
T11:by-delta 88.65 97.17 92.71 91.86 95.15 93.47 97.69 98.24 97.96 86.02 95.01 90.29 97.69 98.24 97.96
T12:BOCPD 70.90 82.04 76.07 80.32 87.20 83.62 84.65 85.85 85.24 89.46 70.75 79.01 80.22 75.33 77.70
T12:TS-CP2 87.42 66.25 75.38 86.45 68.48 76.42 87.65 83.18 85.36 81.23 74.10 77.50 82.67 78.16 80.35
T12:U-Time 65.95 74.75 70.07 57.20 71.66 63.62 49.71 56.18 52.75 46.20 87.94 60.58 82.85 79.34 81.06
"""
# 표 2: 줄 -> 다섯 자료 F1 + 평균 F1
T2 = {
    "Transformer Recon": (79.72, 76.64, 73.74, 74.56, 78.43, 76.62),
    "AT Recon Learnable Minmax": (71.35, 78.61, 69.12, 81.53, 80.40, 76.20),
    "AT AssDis Learnable Minmax": (87.57, 90.50, 90.98, 93.21, 95.47, 91.55),
    "AT Assoc Fix Max": (83.95, 82.17, 70.65, 79.46, 79.04, 79.05),
    "AT Assoc Learnable Max": (88.88, 85.20, 87.84, 81.65, 93.83, 87.48),
    "AT Assoc Learnable Minmax (final)": (92.33, 93.59, 96.90, 94.07, 97.89, 94.96),
}
# 표 7 의 평균 F1 열
T7_AVG = {"THOC": 88.01, "T7:Recon": 76.20, "T7:AssDis": 91.55, "T7:Addition": 82.32, "Ours": 94.96}
# 본문 7 · 8 쪽의 차
TEXT_GAINS = [("criterion", 76.20, 94.96, 18.76), ("learnable prior", 79.05, 87.48, 8.43),
              ("minimax", 87.48, 94.96, 7.48), ("vs Transformer", 76.62, 94.96, 18.34)]
# 표 3: 인접 연관 무게 (%), 자료마다 (Recon, Max, Ours) 의 이상 · 정상 · 대비
T3 = {"SMD": ((1.08, 0.95, 0.86), (0.94, 0.75, 0.36), (1.15, 1.27, 2.39)),
      "MSL": ((1.01, 0.65, 0.35), (1.00, 0.59, 0.22), (1.01, 1.10, 1.59)),
      "SMAP": ((1.29, 1.18, 0.70), (1.23, 1.09, 0.49), (1.05, 1.08, 1.43)),
      "SWaT": ((1.27, 0.89, 0.37), (1.18, 0.78, 0.21), (1.08, 1.14, 1.76)),
      "PSM": ((1.02, 0.56, 0.29), (0.99, 0.54, 0.11), (1.03, 1.04, 2.64))}
# 표 9 의 메모리(GB) · 100 회 시간(s)
T9_COST = {256: (4.9, 0.12), 512: (5.5, 0.15), 1024: (6.6, 0.27)}
# 표 10: 검증 점수 구간별 개수 (전체, 아래, 가운데, 위, 원문 비율 %)
T10 = {"SMD": (141681, 140925, 2, 754, 0.53), "MSL": (11664, 11537, 8, 119, 1.02),
       "SWaT": (99000, 98849, 17, 134, 0.14), "SMAP": (27037, 26732, 0, 305, 1.12),
       "PSM": (26497, 26223, 5, 269, 1.01)}
# 표 13: 차원, 창, 학습, 검증, 시험, AR
T13 = {"SMD": (38, 100, 566724, 141681, 708420, 0.042), "PSM": (25, 100, 105984, 26497, 87841, 0.278),
       "MSL": (55, 100, 46653, 11664, 73729, 0.105), "SMAP": (25, 100, 108146, 27037, 427617, 0.128),
       "SWaT": (51, 100, 396000, 99000, 449919, 0.121), "NeurIPS-TS": (1, 100, 20000, 10000, 20000, 0.018)}
TEXT_DIM = {"SMD": 38, "PSM": 26, "MSL": 55, "SMAP": 25, "SWaT": 51}  # 4 절 본문
R_PROTO = {"SMD": 0.005, "MSL": 0.01, "SMAP": 0.01, "SWaT": 0.001, "PSM": 0.01}  # 4 절 · 부록 H 의 r
# 표 14 (UCR): 방법 -> (P, R, F1)
T14 = {"LSTM-VAE": (62.08, 97.60, 75.89), "InterFusion": (60.74, 95.20, 74.16), "OmniAnomaly": (64.21, 86.93, 73.86),
       "THOC": (54.61, 80.83, 65.19), "Deep-SVDD": (47.08, 88.91, 61.56), "BeatGAN": (45.20, 88.42, 59.82),
       "LOF": (41.47, 98.80, 58.42), "OC-SVM": (41.14, 94.00, 57.23), "IF": (40.77, 93.60, 56.80),
       "Ours": (72.80, 99.60, 84.12)}
# 그림 4 (NeurIPS-TS) 막대 위 글자
FIG4 = {"Anomaly Transformer": 71.31, "OmniAnomaly": 60.14, "Deep-SVDD": 56.51, "THOC": 62.52,
        "LSTM-VAE": 58.39, "DAGMM": 51.77, "BeatGAN": 67.45}

# OmniAnomaly (KDD 2019) 표 2, 같은 세 자료 · 점 보정 (단위 %로 바꿈). LSTM-NDT 는 이 편 표 1 의 LSTM(2018, Hundman) 과 짝짓는다
OMNI = {"OmniAnomaly": {"SMD": (83.34, 94.49, 88.57), "MSL": (88.67, 91.17, 89.89), "SMAP": (74.16, 97.76, 84.34)},
        "LSTM-VAE": {"SMD": (79.22, 70.75, 78.42), "MSL": (52.57, 95.46, 67.80), "SMAP": (85.51, 63.66, 72.98)},
        "DAGMM": {"SMD": (59.51, 87.82, 70.94), "MSL": (54.12, 99.34, 70.07), "SMAP": (58.45, 90.58, 71.05)},
        "LSTM": {"SMD": (56.84, 64.38, 60.37), "MSL": (59.34, 53.74, 56.40), "SMAP": (89.65, 88.46, 89.05)}}
OMNI_DATA = {"SMD": (708405, 708420, 4.16), "MSL": (58317, 73729, 10.72), "SMAP": (135183, 427617, 13.13)}
# Telemanom (KDD 2018, arXiv v3) 표 1 의 이상 구간 수
SEGMENTS = {"SMAP": 69, "MSL": 36}


def parse(raw):
    rows = {}
    for line in raw.strip().splitlines():
        name, *vals = line.split()
        vals = [float(v) for v in vals]
        rows[name] = {d: tuple(vals[3 * i:3 * i + 3]) for i, d in enumerate(DS)}
    return rows


T1 = parse(T1_RAW)
APPX = parse(APPX_RAW)


def hr(title):
    print()
    print("=" * 76)
    print(title)
    print("=" * 76)


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def load_fig():
    path = HERE / "figures_anomaly_transformer.json"
    if not path.exists():
        raise SystemExit("figures_anomaly_transformer.json 이 없다. read_figures.py 를 먼저 돌린다.")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 셈
def calc1_f1_consistency():
    hr("셈 1. 표 1 · 부록 표의 F1 을 같은 칸의 P · R 로 다시 센다 (조화 평균, 차 0.01 넘는 칸만 찍는다)")
    n = bad = 0
    for tab in (T1, APPX):
        for name, row in tab.items():
            for d, (p, r, f) in row.items():
                n += 1
                g = f1(p, r)
                if abs(g - f) > 0.01:
                    bad += 1
                    print(f"  {name:18s} {d:5s} P {p:6.2f} R {r:6.2f} 표 F1 {f:6.2f} 다시 센 F1 {g:6.2f} 차 {f - g:+.2f}")
    print(f"  칸 {n} 개 중 차가 0.01 을 넘는 칸 {bad} 개")
    for name, (p, r, f) in T14.items():
        g = f1(p, r)
        print(f"  UCR {name:12s} 표 F1 {f:6.2f} 다시 센 F1 {g:6.2f} 차 {f - g:+.3f}")


def calc2_smap():
    hr("셈 2. 최종 모형의 SMAP F1: 표 1 (96.69) 대 표 2 (96.90), 평균 94.96 은 어느 값에서 나오나")
    t1 = [T1["Ours"][d][2] for d in DS]
    t2 = list(T2["AT Assoc Learnable Minmax (final)"][:5])
    print(f"  표 1 의 다섯 F1 {t1} 평균 {sum(t1) / 5:.3f}")
    print(f"  표 2 의 다섯 F1 {t2} 평균 {sum(t2) / 5:.3f} (표 2 · 표 7 의 평균 칸 94.96)")
    print("  표 4 multiple-layer · 5 · 6 · 7 · 8 L=3 · 9 d=512 · 11 by r · 12 의 'Ours' 줄은 모두 표 1 과 같은 96.69 다 (원문 대조)")
    for name, avg in T7_AVG.items():
        row = T1.get(name) or APPX.get(name)
        vals = [row[d][2] for d in DS]
        print(f"  표 7 {name:12s} 다섯 F1 평균 {sum(vals) / 5:.3f}  표의 평균 {avg}")
    return sum(t1) / 5


def calc3_ablation_text():
    hr("셈 3. 표 2 의 평균 칸과 본문의 차 넷")
    for name, vals in T2.items():
        print(f"  {name:36s} 다섯 평균 {sum(vals[:5]) / 5:.3f}  표 {vals[5]}")
    for what, a, b, g in TEXT_GAINS:
        print(f"  {what:16s} {a} -> {b}: 차 {b - a:.2f} (본문 {g})")
    thoc = [T1["THOC"][d][2] for d in DS]
    print(f"  THOC 다섯 평균 {sum(thoc) / 5:.3f} (본문 88.01)")


def calc4_table3():
    hr("셈 4. 표 3 의 대비 = 이상 / 정상 을 다시 센다, 그리고 창 길이 100 의 고른 분포 1/N")
    for d, (ab, no, co) in T3.items():
        print(f"  {d:5s} " + "  ".join(f"{a}/{n} = {a / n:.2f} (표 {c})" for a, n, c in zip(ab, no, co)))
    print(f"  N = 100 에서 모든 점에 같은 무게를 주면 한 점의 무게는 {100 / 100:.2f}% 다. Recon 줄 10 값의 범위 "
          f"{min(min(v[0][0], v[1][0]) for v in T3.values())} ~ {max(max(v[0][0], v[1][0]) for v in T3.values())}%")


def calc5_data():
    hr("셈 5. 표 10 의 합 · 비율, 표 13 의 학습 + 검증, AR 과 OmniAnomaly 표 4 의 비율")
    for d, (tot, lo, mid, hi, ratio) in T10.items():
        print(f"  {d:5s} {lo} + {mid} + {hi} = {lo + mid + hi} (표 {tot})  위 구간 {hi / tot * 100:.3f}% (표 {ratio}%)"
              f"  검증 크기 표 13 {T13[d][3]}")
    for d, (dim, win, tr, va, te, ar) in T13.items():
        line = f"  {d:10s} 차원 {dim} (본문 {TEXT_DIM.get(d, '-')}) 학습 + 검증 = {tr + va:,} 검증 몫 {va / (tr + va):.4f}"
        if d in OMNI_DATA:
            otr, ote, oar = OMNI_DATA[d]
            line += (f" | OmniAnomaly 학습 {otr:,} 시험 {ote:,} (이 편 {te:,}) 이상 비율 {oar}% 대 {ar * 100:.1f}%"
                     f" -> 이상 점 {round(ote * oar / 100):,} 대 {round(te * ar):,}"
                     f" (AR 반올림 폭 +-{te * 0.0005:.0f} 점)")
        print(line)


def calc6_table11():
    hr("셈 6. 표 11 'Choose by delta' 줄의 SMAP 세 칸과 PSM 세 칸")
    a, b = APPX["T11:by-delta"]["SMAP"], APPX["T11:by-delta"]["PSM"]
    print(f"  SMAP {a}  PSM {b}  같은가 {a == b}")
    for d in DS:
        print(f"  {d:5s} by delta F1 {APPX['T11:by-delta'][d][2]:6.2f}  by r F1 {T1['Ours'][d][2]:6.2f}"
              f"  차 {APPX['T11:by-delta'][d][2] - T1['Ours'][d][2]:+.2f}")


def calc7_cross_paper():
    hr("셈 7. 같은 방법 · 같은 자료 · 같은 점 보정 채점: OmniAnomaly 편 표 2 대 이 편 표 1")
    out = []
    for m, rows in OMNI.items():
        for d in ("SMD", "MSL", "SMAP"):
            o = rows[d][2]
            t = T1[m][d][2]
            out.append((m, d, o, t))
            print(f"  {m:12s} {d:5s} OmniAnomaly 편 {o:6.2f}  이 편 {t:6.2f}  차 {t - o:+6.2f}")
    diffs = [t - o for _, _, o, t in out]
    print(f"  12 칸 차의 범위 {min(diffs):+.2f} ~ {max(diffs):+.2f}, 절댓값 평균 {sum(abs(x) for x in diffs) / 12:.2f}")
    gap = [T1["Ours"][d][2] - max(T1[m][d][2] for m in T1 if m != "Ours") for d in DS]
    print(f"  이 편 표 1 에서 Ours 와 다음 방법의 차: " + ", ".join(f"{d} {g:+.2f}" for d, g in zip(DS, gap)))
    # 순위가 뒤집히는 짝
    for d in ("SMD", "MSL", "SMAP"):
        a = OMNI["OmniAnomaly"][d][2] - OMNI["LSTM"][d][2]
        b = T1["OmniAnomaly"][d][2] - T1["LSTM"][d][2]
        print(f"  {d:5s} OmniAnomaly - LSTM: OmniAnomaly 편 {a:+.2f}, 이 편 {b:+.2f}")
    return out


def implied_fpr(p, r, ar):
    """점 보정 뒤 P · R 과 이상 비율 AR 로, 시험 자료 정상 점 가운데 경보가 난 몫을 거꾸로 센다."""
    return r * ar * (1 / p - 1) / (1 - ar)


def calc8_protocol_precision():
    hr("셈 8. 표 1 의 P · R 과 표 13 의 AR 로 시험 정상 점의 경보 몫을 거꾸로 센다, 그리고 r 과 견준다")
    print("  FP = TP (1/P - 1), TP = R AR N, 정상 점 = (1 - AR) N  ->  경보 몫 = R AR (1/P - 1) / (1 - AR)")
    rows = {}
    for d in DS:
        p, r, _ = (v / 100 for v in T1["Ours"][d])
        ar = T13[d][5]
        q = implied_fpr(p, r, ar)
        p_star = r * ar / (r * ar + R_PROTO[d] * (1 - ar))
        rows[d] = (q, p_star)
        print(f"  {d:5s} P {p:.4f} R {r:.4f} AR {ar}  경보 몫 {q * 100:.2f}%  r {R_PROTO[d] * 100}%"
              f"  | 경보 몫이 r 이면 P = {p_star * 100:.2f} (표 {p * 100:.2f})")
    print("  같은 셈을 비교 상대에 (r 이 적혀 있지 않아 경보 몫만):")
    for m in ("THOC", "InterFusion", "OmniAnomaly", "LSTM-VAE", "BeatGAN", "Deep-SVDD"):
        qs = []
        for d in DS:
            p, r, _ = (v / 100 for v in T1[m][d])
            qs.append(implied_fpr(p, r, T13[d][5]) * 100)
        print(f"    {m:12s} " + "  ".join(f"{d} {q:5.2f}%" for d, q in zip(DS, qs)))
    return rows


def random_pa(ar, q, seg_len):
    """점마다 확률 q 로 경보를 내는 탐지기, 이상이 모두 길이 seg_len 의 구간일 때 점 보정 F1 (기댓값의 비로 근사)."""
    h = 1 - (1 - q) ** seg_len
    p = h * ar / (h * ar + q * (1 - ar))
    return f1(p, h), p, h


def calc9_random_floor():
    hr("셈 9. 점 보정 아래 무작위 경보의 F1: 경보 몫을 이 편의 r 로 두고 구간 길이를 바꾼다 (원문 자료가 아니다)")
    lens = [1, 10, 30, 100, 300, 1000]
    table = {}
    for d in DS:
        ar, q = T13[d][5], R_PROTO[d]
        vals = [random_pa(ar, q, L)[0] for L in lens]
        table[d] = vals
        lim_p = ar / (ar + q * (1 - ar))
        print(f"  {d:5s} AR {ar} q {q}: " + "  ".join(f"len {L} {v:.3f}" for L, v in zip(lens, vals))
              + f"  | 길이 -> 무한 P {lim_p:.4f} F1 {f1(lim_p, 1):.4f}  표 1 F1 {T1['Ours'][d][2]}")
    mean_len = {}
    for d, k in SEGMENTS.items():
        n_anom = T13[d][4] * T13[d][5]
        L = n_anom / k
        mean_len[d] = L
        v, p, h = random_pa(T13[d][5], R_PROTO[d], L)
        print(f"  {d}: 이상 점 {n_anom:,.0f} / 구간 {k} = 평균 길이 {L:.0f}. 모든 구간이 이 길이면 무작위 경보 F1 {v:.4f}"
              f" (P {p:.4f}, 맞힌 구간 몫 {h:.4f}). 표 1 F1 {T1['Ours'][d][2]}")
    # 맞힌 구간 몫 h 는 길이에 오목하다. 길이가 고르지 않으면 평균 길이로 센 값보다 낮다. 두 길이 예
    L1, L2 = 20, 1566  # 평균 793 을 둘로 가른 예(구간 수 같음)
    h_eq = 1 - 0.99 ** 793
    h_mix_seg = (2 - 0.99 ** L1 - 0.99 ** L2) / 2
    h_mix_pt = ((1 - 0.99 ** L1) * L1 + (1 - 0.99 ** L2) * L2) / (L1 + L2)
    ar = T13["SMAP"][5]
    p_mix = h_mix_pt * ar / (h_mix_pt * ar + 0.01 * (1 - ar))
    print(f"  두 길이 예 (20 · 1,566, 평균 793): 구간 몫 {h_mix_seg:.3f} (같은 길이면 {h_eq:.4f}), "
          f"점 보정 재현율(길이 가중) {h_mix_pt:.4f}, SMAP 의 AR · r 로 F1 {f1(p_mix, h_mix_pt):.4f}")
    return lens, table, mean_len


def calc10_ucr():
    hr("셈 10. UCR 250 자료의 재현율이 k / 250 로 떨어지는가 (자료마다 구간 하나, 점 보정이면 자료마다 R 은 0 또는 1)")
    for m, (p, r, f) in T14.items():
        k = r * 250 / 100
        print(f"  {m:12s} R {r:6.2f}  x 250 = {k:7.3f}  {'정수' if abs(k - round(k)) < 0.01 else '정수 아님'}")


def calc11_bigger():
    hr("셈 11. 부록 G '모형을 키우면 대개 더 좋다': 표 8 · 9 의 F1 을 L = 3 · d = 512 (표 1) 와 견준다")
    base = {d: T1["Ours"][d][2] for d in DS}
    for name in ("T8:L=1", "T8:L=2", "T8:L=4", "T9:d=256", "T9:d=1024"):
        s = "  ".join(f"{d} {APPX[name][d][2] - base[d]:+.2f}" for d in DS)
        wins = sum(APPX[name][d][2] > base[d] for d in DS)
        print(f"  {name:10s} 차 {s}  (L=3 · d=512 보다 높은 자료 {wins}/5)")
    for d, (m, t) in T9_COST.items():
        print(f"  d = {d}: 메모리 {m} GB, '100 회 평균 시간' {t} s")


def params(d_in, d_model=512, h=8, layers=3, d_ff=512):
    attn = 3 * (d_model * d_model + d_model) + (d_model * h + h) + (d_model * d_model + d_model)
    ffn = d_model * d_ff + d_ff + d_ff * d_model + d_model
    ln = 2 * 2 * d_model
    emb = d_in * d_model + d_model  # 가정: 선형 투영 하나 (원문은 Embedding(X) 라고만 적는다)
    out = d_model * d_in + d_in
    final_ln = 2 * d_model
    return emb + layers * (attn + ffn + ln) + final_ln + out, attn, ffn


def calc12_params_and_time():
    hr("셈 12. 파라미터 수 (내 셈, 가정 넷) 와 한 회 연산량")
    for d in DS:
        for dff in (512, 2048):
            tot, attn, ffn = params(T13[d][0], d_ff=dff)
            print(f"  {d:5s} d_ff {dff:4d}: 전체 {tot:,}  (층 하나: 주의 {attn:,}, 앞먹임 {ffn:,})")
    tot, _, _ = params(38)
    tokens = 32 * 100
    fwd = 2 * tot * tokens + 3 * 32 * 2 * (2 * 100 * 100 * 512)
    print(f"  SMD, d_ff 512, 배치 32 x 창 100: 앞 계산 {fwd / 1e9:.1f} GFLOP, 앞 + 뒤 (x3) {3 * fwd / 1e9:.0f} GFLOP")
    peak = 16.3e12  # TITAN RTX FP32 제조사 값
    t = 3 * fwd / peak
    print(f"  FP32 최고 속도 16.3 TFLOPS 로 한 회 아래 한계 {t * 1e3:.1f} ms, 100 회 {t * 100:.2f} s (표 9: 0.15 s)")


def gauss_row(i, sigma, n=100):
    w = [math.exp(-((j - i) ** 2) / (2 * sigma ** 2)) for j in range(n)]
    s = sum(w)
    return [x / s for x in w]


def kl(a, b):
    return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)


def calc13_prior():
    hr("셈 13. 가우스 사전 연관 한 줄 (N = 100, 가운데 점 i = 50): 자기 무게 · +-3 안 몫 · 고른 분포와의 대칭 KL")
    uni = [0.01] * 100
    for s in (0.5, 1, 2, 5, 20):
        p = gauss_row(50, s)
        near = sum(p[47:54])
        pf = [max(x, 1e-300) for x in p]
        print(f"  sigma {s:4}: 자기 {p[50] * 100:6.2f}%  +-1 {p[51] * 100:6.2f}%  +-3 안 {near * 100:6.2f}%"
              f"  KL(P||U)+KL(U||P) {kl(pf, uni) + kl(uni, pf):9.2f}")
    p0 = gauss_row(0, 2)
    print(f"  창 끝 점 i = 0, sigma 2: 자기 {p0[0] * 100:.2f}% (가운데 점은 {gauss_row(50, 2)[50] * 100:.2f}%)")


def softmax(v):
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def calc14_softmax_window():
    hr("셈 14. 식 6 의 Softmax(-AssDis) 는 창 100 점 안에서 합이 1 이다: 같은 점이 창 이웃에 따라 받는 무게")
    cases = {
        "모두 AssDis 1.0": [1.0] * 100,
        "한 점만 0.0, 나머지 1.0": [0.0] + [1.0] * 99,
        "한 점만 0.0, 나머지 5.0": [0.0] + [5.0] * 99,
        "앞 30 점이 0.0 (긴 이상), 나머지 5.0": [0.0] * 30 + [5.0] * 70,
        "창 전체가 0.0 (창보다 긴 이상)": [0.0] * 100,
    }
    for k, v in cases.items():
        w = softmax([-x for x in v])
        print(f"  {k:36s} 첫 점 무게 {w[0]:.4f}  끝 점 무게 {w[-1]:.4f}")
    print("  무게의 합이 1 이라 한 창에서 무게 0.1 을 넘는 점은 많아야 9 개다. 점수 = 무게 x 복원 오차 이고 문턱 delta 는 0.1 (SMD · MSL · SWaT)")


def calc15_fig3(fig):
    hr("셈 15. 그림 3 ROC: 꼭짓점 수, 꼭짓점을 이은 사다리꼴 넓이 대 범례 AUC, 꼭짓점의 FPR")
    legend = {}
    for name, auc, x, y, size in fig["fig3_legend_words"]:
        legend.setdefault(size, []).append((name, auc))
    big = legend[max(legend)]   # 크게 찍힌 범례 (쪽 그림에서 보이는 층)
    small = legend[min(legend)]
    k = 0
    for panel in DS:
        for m in ("Ours", "BeatGAN", "Deep-SVDD", "LSTM-VAE"):
            c = fig["fig3_roc"][panel][m]
            lb, ls = big[k][1], small[k][1]
            k += 1
            fprs = [round(v[0], 3) for v in c["vertices"][1:-1]]
            print(f"  {panel:5s} {m:10s} 꼭짓점 {c['n_vertices']}  넓이 {c['trapezoid_auc']:.4f}  범례 {lb}"
                  f"{'' if lb == ls else f' (작은 글자 층 {ls})'}  안쪽 FPR {fprs}")
    o = fig["fig3_roc"]
    for d in DS:
        v = o[d]["Ours"]["vertices"]
        print(f"  {d:5s} Ours 첫 꼭짓점 (FPR, TPR) = ({v[1][0]:.4f}, {v[1][1]:.4f}), 표 1 R {T1['Ours'][d][1] / 100:.4f}"
              f" r {R_PROTO[d] * 100}%   마지막 안쪽 꼭짓점에서 (1, 1) 까지의 넓이 {(1 - v[-2][0]) * (1 + v[-2][1]) / 2:.4f}")


def calc16_fig7(fig):
    hr("셈 16. 그림 7: 창 크기 · lambda 곡선, 고른 값(100 · 3)과 그 곡선의 최댓값, 표 1 과의 맞음")
    w, lam = fig["fig7"]["window"], fig["fig7"]["lambda"]
    for d in DS:
        wv = {x: y for x, y in w[d]}
        lv = {round(x): y for x, y in lam[d]}
        bw = max(wv, key=wv.get)
        bl = max(lv, key=lv.get)
        print(f"  {d:5s} 창 100 {wv[100]:6.2f} (최댓값 {wv[bw]:6.2f} @ {bw}, 폭 {max(wv.values()) - min(wv.values()):5.2f})"
              f" | lambda 3 {lv[3]:6.2f} (최댓값 {lv[bl]:6.2f} @ {bl}, 2 ~ 4 폭 {max(lv[2], lv[3], lv[4]) - min(lv[2], lv[3], lv[4]):4.2f},"
              f" lambda 0 {lv[0]:6.2f}) | 표 1 F1 {T1['Ours'][d][2]}")
    l0 = [dict((round(x), y) for x, y in lam[d])[0] for d in DS]
    print(f"  lambda = 0 다섯 평균 {sum(l0) / 5:.2f} (표 2 의 'Recon Learnable Minmax' 평균 76.20, 'Transformer Recon' 76.62)")
    return w, lam


# ---------------------------------------------------------------- 그림
def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def axes(out, x0, y0, w, h, xr, yr, xt, yt, xlabel, ylabel, logx=False):
    def X(v):
        if logx:
            return x0 + (math.log10(v) - math.log10(xr[0])) / (math.log10(xr[1]) - math.log10(xr[0])) * w
        return x0 + (v - xr[0]) / (xr[1] - xr[0]) * w

    def Y(v):
        return y0 + h - (v - yr[0]) / (yr[1] - yr[0]) * h
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>')
    for v in xt:
        out.append(f'<line x1="{X(v):.1f}" y1="{y0}" x2="{X(v):.1f}" y2="{y0 + h}" stroke="#eee"/>')
        out.append(f'<text x="{X(v):.1f}" y="{y0 + h + 16}" text-anchor="middle">{v:g}</text>')
    for v in yt:
        out.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0 + w}" y2="{Y(v):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 36}" text-anchor="middle">{xlabel}</text>')
    out.append(f'<text transform="translate({x0 - 44},{y0 + h / 2}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    return X, Y


DCOL = {"SMD": "#c0392b", "MSL": "#8e44ad", "SMAP": "#e67e22", "SWaT": "#2e8b57", "PSM": "#2c3e90"}
MCOL = {"OmniAnomaly": "#8e44ad", "LSTM-VAE": "#2e8b57", "DAGMM": "#b59a00", "LSTM": "#c0392b"}


def fig01_cross_paper(rows):
    W, H = 760, 520
    out = svg_open(W, H)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">같은 방법 · 같은 자료 · 같은 점 보정 채점, 두 편이 적은 F1</text>')
    out.append('<text x="20" y="42" fill="#555">빈 원 = OmniAnomaly 편(KDD 2019) 표 2, 찬 원 = 이 편 표 1. LSTM 줄은 LSTM-NDT(Hundman 2018)와 짝지었다</text>')
    x0, y0, w, h = 200, 60, 500, 390
    X, _ = axes(out, x0, y0, w, h, (50, 95), (0, 1), [50, 60, 70, 80, 90], [], "F1 (%)", "")
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 52}" text-anchor="middle" fill="#555">세로 띠: 이 편 표 1 의 Ours (SMD 92.33 · MSL 93.59 · SMAP 96.69)</text>')
    step = h / (len(rows) + 1)
    for k, (m, d, o, t) in enumerate(rows):
        y = y0 + step * (k + 1)
        col = MCOL[m]
        out.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{m} · {d}</text>')
        out.append(f'<line x1="{X(o):.1f}" y1="{y:.1f}" x2="{X(t):.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2"/>')
        out.append(f'<circle cx="{X(o):.1f}" cy="{y:.1f}" r="5" fill="#fff" stroke="{col}" stroke-width="2"/>')
        out.append(f'<circle cx="{X(t):.1f}" cy="{y:.1f}" r="5" fill="{col}"/>')
        out.append(f'<text x="{max(X(o), X(t)) + 9:.1f}" y="{y + 4:.1f}" fill="#333">{t - o:+.2f}</text>')
        ours = T1["Ours"][d][2]
        out.append(f'<line x1="{X(ours):.1f}" y1="{y - step / 2 + 2:.1f}" x2="{X(ours):.1f}" y2="{y + step / 2 - 2:.1f}" '
                   f'stroke="#999" stroke-width="3" opacity="0.5"/>')
    out.append("</svg>")
    (HERE / "fig01_cross_paper_baselines.svg").write_text("\n".join(out), encoding="utf-8")


def fig02_random_floor(mean_len):
    W, H = 860, 500
    out = svg_open(W, H)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">점 보정 아래 무작위 경보의 F1 (경보 몫 = 이 편의 r, 모든 이상 구간이 같은 길이라 둘 때)</text>')
    out.append('<text x="20" y="42" fill="#555">내 셈 9. 원문 자료가 아니다. 점선 = 그 자료의 표 1 F1. 세로선 = 이 편 AR 과 Telemanom 의 구간 수로 센 평균 길이</text>')
    x0, y0, w, h = 80, 60, 520, 350
    X, Y = axes(out, x0, y0, w, h, (1, 3000), (0, 1), [1, 10, 100, 1000], [0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "이상 구간 하나의 길이 (점, 로그 눈금)", "F1 기댓값", logx=True)
    for d in DS:
        ar, q = T13[d][5], R_PROTO[d]
        pts = []
        L = 1.0
        while L <= 3000:
            pts.append((X(L), Y(random_pa(ar, q, L)[0])))
            L *= 1.1
        out.append('<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
            DCOL[d], " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)))
        yv = Y(T1["Ours"][d][2] / 100)
        out.append(f'<line x1="{x0}" y1="{yv:.1f}" x2="{x0 + w}" y2="{yv:.1f}" stroke="{DCOL[d]}" stroke-dasharray="4 3" opacity="0.7"/>')
    for d, L in mean_len.items():
        out.append(f'<line x1="{X(L):.1f}" y1="{y0}" x2="{X(L):.1f}" y2="{y0 + h}" stroke="{DCOL[d]}" stroke-width="1" opacity="0.6"/>')
        out.append(f'<text x="{X(L) + 3:.1f}" y="{y0 + h - 8 - (14 if d == "MSL" else 0)}" fill="{DCOL[d]}">{d} 평균 {L:.0f}</text>')
    for k, d in enumerate(DS):
        y = 80 + 22 * k
        out.append(f'<line x1="620" y1="{y}" x2="645" y2="{y}" stroke="{DCOL[d]}" stroke-width="2"/>')
        out.append(f'<text x="652" y="{y + 4}">{d} (AR {T13[d][5]}, r {R_PROTO[d] * 100:g}%)</text>')
    out.append("</svg>")
    (HERE / "fig02_random_floor_point_adjust.svg").write_text("\n".join(out), encoding="utf-8")


def fig03_sensitivity(w, lam):
    W, H = 860, 470
    out = svg_open(W, H)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">그림 7 을 벡터 좌표로 읽은 값: 고른 값(창 100 · lambda 3)과 표 1 의 SMAP 값</text>')
    out.append('<text x="20" y="42" fill="#555">큰 점 = 고른 값의 자리. 검은 테두리 마름모 = 표 1 의 SMAP F1 96.69 (그림 7 · 표 2 는 96.90)</text>')
    X1, Y1 = axes(out, 70, 70, 330, 320, (50, 300), (85, 100), [50, 100, 150, 200, 250, 300], [85, 90, 95, 100],
                  "창 크기", "F1 (%)")
    X2, Y2 = axes(out, 490, 70, 330, 320, (0, 6), (65, 100), [0, 1, 2, 3, 4, 5, 6], [65, 70, 75, 80, 85, 90, 95, 100],
                  "손실 무게 lambda", "F1 (%)")
    for d in DS:
        for data, X, Y, chosen in ((w[d], X1, Y1, 100), (lam[d], X2, Y2, 3)):
            pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in data)
            out.append(f'<polyline fill="none" stroke="{DCOL[d]}" stroke-width="2" points="{pts}"/>')
            for a, b in data:
                r = 5 if round(a) == chosen else 2.5
                out.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="{r}" fill="{DCOL[d]}"/>')
    for X, Y, x in ((X1, Y1, 100), (X2, Y2, 3)):
        cx, cy = X(x), Y(96.69)
        out.append(f'<polygon points="{cx:.1f},{cy - 6:.1f} {cx + 6:.1f},{cy:.1f} {cx:.1f},{cy + 6:.1f} {cx - 6:.1f},{cy:.1f}" '
                   f'fill="none" stroke="#000" stroke-width="1.5"/>')
    for k, d in enumerate(DS):
        x = 80 + 120 * k
        out.append(f'<line x1="{x}" y1="440" x2="{x + 22}" y2="440" stroke="{DCOL[d]}" stroke-width="2"/>')
        out.append(f'<text x="{x + 28}" y="444">{d}</text>')
    out.append("</svg>")
    (HERE / "fig03_fig7_sensitivity_read.svg").write_text("\n".join(out), encoding="utf-8")


def fig04_roc(fig):
    W, H = 860, 470
    out = svg_open(W, H)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">그림 3 의 ROC 곡선을 꼭짓점으로 다시 그림 (SMAP 판, 벡터 좌표 읽기)</text>')
    out.append('<text x="20" y="42" fill="#555">곡선마다 안쪽 꼭짓점이 다섯이고, 마지막 꼭짓점(FPR 0.4 ~ 0.5)에서 (1, 1) 까지는 직선이다</text>')
    x0, y0, w, h = 80, 60, 360, 340
    X, Y = axes(out, x0, y0, w, h, (0, 1), (0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1.0], [0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "FPR", "TPR")
    cols = {"Ours": "#8e44ad", "BeatGAN": "#17a2b8", "Deep-SVDD": "#c0392b", "LSTM-VAE": "#2e8b57"}
    for k, (m, c) in enumerate(fig["fig3_roc"]["SMAP"].items()):
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in c["vertices"])
        out.append(f'<polyline fill="none" stroke="{cols[m]}" stroke-width="2" points="{pts}"/>')
        for a, b in c["vertices"]:
            out.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="3" fill="{cols[m]}"/>')
        out.append(f'<line x1="470" y1="{90 + 22 * k}" x2="495" y2="{90 + 22 * k}" stroke="{cols[m]}" stroke-width="2"/>')
        out.append(f'<text x="502" y="{94 + 22 * k}">{m}: 꼭짓점 넓이 {c["trapezoid_auc"]:.4f}</text>')
    out.append('<text x="470" y="200" fill="#555">캡션의 문턱 몫 r: 0.5 · 1 · 1.5 · 2 · 10 · 20 · 30%</text>')
    fprs = [v[0] for v in fig["fig3_roc"]["SMAP"]["Ours"]["vertices"][1:-1]]
    out.append(f'<text x="470" y="220" fill="#555">Ours 안쪽 꼭짓점의 FPR: {" · ".join(f"{v:.3f}" for v in fprs)}</text>')
    out.append("</svg>")
    (HERE / "fig04_roc_vertices_smap.svg").write_text("\n".join(out), encoding="utf-8")


def main():
    fig = load_fig()
    calc1_f1_consistency()
    calc2_smap()
    calc3_ablation_text()
    calc4_table3()
    calc5_data()
    calc6_table11()
    rows = calc7_cross_paper()
    calc8_protocol_precision()
    lens, table, mean_len = calc9_random_floor()
    calc10_ucr()
    calc11_bigger()
    calc12_params_and_time()
    calc13_prior()
    calc14_softmax_window()
    calc15_fig3(fig)
    w, lam = calc16_fig7(fig)
    fig01_cross_paper(rows)
    fig02_random_floor(mean_len)
    fig03_sensitivity(w, lam)
    fig04_roc(fig)
    print("\n그림 넷을 썼다.")


if __name__ == "__main__":
    main()
