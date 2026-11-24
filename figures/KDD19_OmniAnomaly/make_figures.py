"""OmniAnomaly (KDD 2019) 노트의 책상 확인 셈과 그림.

표준 라이브러리만 쓴다. python make_figures.py 로 셈 1 ~ 13 을 찍고 그림 다섯을 쓴다.
그림 4 · 5 · 7 의 값은 read_figures.py 가 쓴 figures_omnianomaly.json 을 읽는다(없으면 멈춘다).
표의 숫자는 camera-ready 판(저자 연구실 배포본, 10 쪽, 2019-05-21 생성)에서 옮겼다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = ["SMAP", "MSL", "SMD"]

# ---------------------------------------------------------------- 원문 표
# 표 2: 방법 -> 데이터셋 -> (P, R, F1)
T2 = {
    "LSTM-NDT": {"SMAP": (0.8965, 0.8846, 0.8905), "MSL": (0.5934, 0.5374, 0.5640),
                 "SMD": (0.5684, 0.6438, 0.6037), "Total": (0.7598, 0.7794, 0.7694)},
    "DAGMM": {"SMAP": (0.5845, 0.9058, 0.7105), "MSL": (0.5412, 0.9934, 0.7007),
              "SMD": (0.5951, 0.8782, 0.7094), "Total": (0.5835, 0.9042, 0.7093)},
    "LSTM-VAE": {"SMAP": (0.8551, 0.6366, 0.7298), "MSL": (0.5257, 0.9546, 0.6780),
                 "SMD": (0.7922, 0.7075, 0.7842), "Total": (0.7782, 0.7075, 0.7411)},
    "OmniAnomaly": {"SMAP": (0.7416, 0.9776, 0.8434), "MSL": (0.8867, 0.9117, 0.8989),
                    "SMD": (0.8334, 0.9449, 0.8857), "Total": (0.7797, 0.9586, 0.8599)},
}
# 표 3: POT 로 얻은 F1 대 F1best (OmniAnomaly)
T3 = {"SMAP": (0.8434, 0.8535), "MSL": (0.8989, 0.9014), "SMD": (0.8857, 0.9620)}
# 표 4: 실체 수, 차원, 학습 크기, 시험 크기, 이상 비율 %
T4 = {"SMAP": (55, 25, 135183, 427617, 13.13), "MSL": (27, 55, 58317, 73729, 10.72),
      "SMD": (28, 38, 708405, 708420, 4.16)}
# Telemanom (KDD 2018, arXiv v3) 표 1 의 평가한 값 수 · 채널 수 (같은 NASA 자료)
TELEMANOM = {"SMAP": (429735, 55), "MSL": (66709, 27)}
# 본문 수
TEXT = dict(total_f1=0.86, gain_f1=0.09, gain_f1best=0.086, omni_total_best=0.8871, ndt_total_best=0.8012,
            pot_gap=(0.003, 0.077), hit100=0.8002, hit150=0.8919, vae_hit100=0.5046, vae_hit150=0.6239)
# 부록 B
HP = dict(window=100, units=500, zdim=3, nf=20, batch=50, epochs=20, lr=1e-3, clip=10.0, l2=1e-4, val=0.3,
          q=1e-4, low_q={"SMAP": [0.07], "MSL": [0.01], "SMD": [0.0001, 0.0025, 0.005]},
          min_per_epoch={"SMAP": 48, "MSL": 11, "SMD": 87})


def hr(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def f1(p, r):
    return 2 * p * r / (p + r)


def load_fig():
    path = HERE / "figures_omnianomaly.json"
    if not path.exists():
        raise SystemExit("figures_omnianomaly.json 이 없다. read_figures.py 를 먼저 돌린다.")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 셈
def calc1_datasets():
    hr("셈 1. 표 4 의 자료 크기")
    anom = {}
    for d, (ent, dim, tr, te, ratio) in T4.items():
        a = te * ratio / 100
        anom[d] = a
        print(f"  {d:4s} 시험 {te:>8,} x {ratio}% = 이상 점 {a:>9,.0f}   실체당 학습 {tr / ent:>8,.0f} · 시험 {te / ent:>8,.0f}")
    tot_te = sum(v[3] for v in T4.values())
    print(f"  합   시험 {tot_te:,}  이상 점 {sum(anom.values()):,.0f}  비율 {100 * sum(anom.values()) / tot_te:.2f}%")
    ent, _, tr, te, _ = T4["SMD"]
    print(f"  SMD 기계당 (학습 + 시험) {(tr + te) / ent:,.0f} 분 = {(tr + te) / ent / 1440:.2f} 일 (본문 「5 주」 = 35 일)")
    for d, (vals, ch) in TELEMANOM.items():
        te = T4[d][3]
        print(f"  {d} 시험 크기: OmniAnomaly 표 4 {te:,}  대 Telemanom 표 1 평가한 값 {vals:,}  차 {te - vals:+,} ({100 * (te - vals) / vals:+.1f}%)"
              f"  실체 · 채널 수 {T4[d][0]} 대 {ch}")
    return anom


def calc2_f1():
    hr("셈 2. 표 2 의 F1 열을 같은 줄의 P · R 로 다시 센다")
    bad = []
    for m, rows in T2.items():
        for d, (p, r, f) in rows.items():
            g = f1(p, r)
            flag = "맞음" if abs(g - f) < 0.00015 else "어긋남"
            if flag == "어긋남":
                bad.append((m, d, f, g))
            print(f"  {m:11s} {d:5s} P {p:.4f} R {r:.4f}  표 F1 {f:.4f}  다시 센 {g:.4f}  {flag}")
    print(f"  어긋난 칸: {len(bad)} / 16  {bad}")
    p, f = T2["LSTM-VAE"]["SMD"][0], T2["LSTM-VAE"]["SMD"][2]
    r_implied = f * p / (2 * p - f)
    print(f"  LSTM-VAE SMD: P {p} 와 F1 {f} 를 맞추는 R = {r_implied:.4f} (표는 {T2['LSTM-VAE']['SMD'][1]}, Total 열의 R 도 {T2['LSTM-VAE']['Total'][1]})")
    return r_implied


def pool(rows, anom):
    tp = [rows[d][1] * anom[d] for d in DS]
    pp = [tp[i] / rows[d][0] for i, d in enumerate(DS)]
    P, R = sum(tp) / sum(pp), sum(tp) / sum(anom.values())
    return P, R, f1(P, R)


def calc3_total(anom, r_implied):
    hr("셈 3. Total 줄을 세 데이터셋 줄의 합집합으로 되살린다 (이상 점 수 = 시험 크기 x 비율)")
    res = {}
    for m, rows in T2.items():
        P, R, F = pool(rows, anom)
        t = rows["Total"]
        res[m] = (P, R, F)
        print(f"  {m:11s} 되살린 P {P:.4f} R {R:.4f} F1 {F:.4f}   표 {t}   차 P {P - t[0]:+.4f} R {R - t[1]:+.4f} F1 {F - t[2]:+.4f}")
    rows = dict(T2["LSTM-VAE"])
    rows["SMD"] = (rows["SMD"][0], r_implied, rows["SMD"][2])
    P, R, F = pool(rows, anom)
    print(f"  LSTM-VAE 의 SMD R 을 {r_implied:.4f} 로 두면: P {P:.4f} R {R:.4f} F1 {F:.4f}   표 Total {T2['LSTM-VAE']['Total']}")
    # 비율 반올림(0.005%) 이 만드는 흔들림
    lo = {d: T4[d][3] * (T4[d][4] - 0.005) / 100 for d in DS}
    hi = {d: T4[d][3] * (T4[d][4] + 0.005) / 100 for d in DS}
    for m in ("OmniAnomaly",):
        a, b = pool(T2[m], lo), pool(T2[m], hi)
        print(f"  {m}: 비율을 ±0.005% 흔들면 R {min(a[1], b[1]):.4f} ~ {max(a[1], b[1]):.4f} (표 {T2[m]['Total'][1]})")
    return res


def calc4_text():
    hr("셈 4. 본문 수와 표")
    t = T2["OmniAnomaly"]["Total"][2]
    best_base = max(T2[m]["Total"][2] for m in T2 if m != "OmniAnomaly")
    print(f"  Total F1 {t} (본문 0.86) · 가장 좋은 비교 상대 {best_base} · 차 {t - best_base:.4f} (본문 0.09)")
    print(f"  F1best Total 차 {TEXT['omni_total_best']} - {TEXT['ndt_total_best']} = {TEXT['omni_total_best'] - TEXT['ndt_total_best']:.4f} (본문 0.086)")
    print("  「OmniAnomaly 는 세 데이터셋 모두 P · R 이 0.74 를 넘고, 비교 상대는 그렇지 못하다」")
    for m, rows in T2.items():
        mn = min(min(rows[d][0], rows[d][1]) for d in DS)
        print(f"    {m:11s} 세 데이터셋 P · R 의 최솟값 {mn:.4f}  {'넘는다' if mn > 0.74 else '못 넘는다'}")
    print(f"  「F1 이 모두 0.84 를 넘는다」: {[T2['OmniAnomaly'][d][2] for d in DS]}")
    gaps = {d: T3[d][1] - T3[d][0] for d in DS}
    print(f"  표 3 F1best - POT F1: {', '.join(f'{d} {g:.4f}' for d, g in gaps.items())}   (본문 「0.003 ~ 0.077」)")
    print(f"  셋째 자리 반올림: {', '.join(f'{d} {round(g, 3)}' for d, g in gaps.items())}")


def calc5_f1_vs_best(fig):
    hr("셈 5. 그림 4 의 F1best 대 표 2 의 F1 (같은 방법 · 같은 데이터셋)")
    f4 = fig["fig4"]["values"]
    rows = []
    for m in T2:
        for d in DS + ["Total"]:
            b, f = f4[m][d], T2[m][d][2]
            rows.append((m, d, f, b, b - f))
            print(f"  {m:11s} {d:5s} 표 2 F1 {f:.4f}  그림 4 F1best {b:.4f}  차 {b - f:+.4f}{'   <- F1best 가 F1 보다 작다' if b < f else ''}")
    neg = [r for r in rows if r[4] < 0]
    print(f"  F1best < F1 인 칸 {len(neg)} 개, 차가 0.05 를 넘는 칸 {sum(1 for r in rows if r[4] > 0.05)} 개, 최대 {max(r[4] for r in rows):.4f}")
    return rows


def calc6_omni_best(fig):
    hr("셈 6. OmniAnomaly 의 F1best 가 나오는 네 자리")
    out = {}
    for d in DS:
        v = dict(table3=T3[d][1], fig4=fig["fig4"]["values"]["OmniAnomaly"][d],
                 fig5=fig["fig5"]["values"]["OmniAnomaly"][d], fig7_z3=fig["fig7"]["values"][d]["3"])
        out[d] = v
        print(f"  {d:4s} 표 3 {v['table3']:.4f}  그림 4 {v['fig4']:.3f}  그림 5 {v['fig5']:.3f}  그림 7 (z = 3) {v['fig7_z3']:.3f}"
              f"   POT F1 {T3[d][0]:.4f}")
    return out


def calc7_ablation(fig):
    hr("셈 7. 그림 5 의 변형들이 OmniAnomaly 에서 떨어진 몫")
    f5 = fig["fig5"]["values"]
    base = f5["OmniAnomaly"]
    out = {}
    for m, v in f5.items():
        if m == "OmniAnomaly":
            continue
        out[m] = {d: v[d] - base[d] for d in DS}
        print(f"  {m:18s} " + "  ".join(f"{d} {v[d]:.3f} ({v[d] - base[d]:+.3f})" for d in DS))
    for d in DS:
        vals = [v[d] for v in f5.values()]
        print(f"  {d}: 일곱 막대 범위 {min(vals):.3f} ~ {max(vals):.3f} (폭 {max(vals) - min(vals):.3f})")
    f4 = fig["fig4"]["values"]
    print(f"  비교: 그림 4 LSTM-VAE {f4['LSTM-VAE']['SMAP']:.4f} (SMAP) · {f4['LSTM-VAE']['SMD']:.4f} (SMD) 대 "
          f"C2-no z connected {f5['C2-no z connected']['SMAP']:.3f} · {f5['C2-no z connected']['SMD']:.3f}")
    return out


def calc8_zdim(fig):
    hr("셈 8. 그림 7 (z 차원 13 값)")
    f7 = fig["fig7"]["values"]
    f4 = fig["fig4"]["values"]
    for d in DS:
        v = {int(k): x for k, x in f7[d].items()}
        sub = {k: x for k, x in v.items() if k >= 3}
        best = max(v.values())
        print(f"  {d:4s} 3 ~ 32 범위 {min(sub.values()):.3f} ~ {max(sub.values()):.3f} (폭 {max(sub.values()) - min(sub.values()):.3f})"
              f"   z = 3 값 {v[3]:.3f}, 13 값 중 최댓값 {best:.3f} (z = {[k for k, x in v.items() if x == best]})")
    v = {int(k): x for k, x in f7["SMAP"].items()}
    others = {m: f4[m]["SMAP"] for m in f4 if m != "OmniAnomaly"}
    print("  SMAP: 다른 z 를 골랐다면 그림 4 의 순위 (비교 상대 다섯과 견줌)")
    for k in sorted(v):
        rank = 1 + sum(1 for x in others.values() if x > v[k])
        print(f"    z = {k:2d}  F1best {v[k]:.3f}  순위 {rank} / 6")
    return v, others


def calc9_hitrate():
    hr("셈 9. HitRate@P% 의 작은 예 (원문 5.2.3절)")
    AS, GT = [2, 3, 6, 1, 5, 4], {2, 6}
    for P in (100, 150):
        k = math.floor(P / 100 * len(GT))
        hit = len(set(AS[:k]) & GT)
        print(f"  P = {P}%: 위 {k} 개 {AS[:k]} 중 맞은 것 {hit} -> {hit / len(GT):.2f}")
    print(f"  본문 SMD 평균: OmniAnomaly {TEXT['hit100']} · {TEXT['hit150']},  LSTM-VAE {TEXT['vae_hit100']} · {TEXT['vae_hit150']}")
    # 무작위 순서의 기댓값: 정답 g 개, 차원 M 개, 위 k 개를 뽑으면 기대 적중 k*g/M, 적중률 k/M
    for g in (1, 2, 3, 5):
        for P in (100, 150):
            k = math.floor(P / 100 * g)
            print(f"    무작위 순서 (M = 38, 정답 {g} 개, P = {P}%): 기대 HitRate = {k}/38 = {k / 38:.3f}")


def pot_threshold(th, beta, gamma, q, n, n_th):
    return th - beta / gamma * ((q * n / n_th) ** (-gamma) - 1)


def calc10_pot():
    hr("셈 10. POT 의 꼬리에 들어가는 점수 수 (낮은 분위수 x 점수 수)")
    for d in DS:
        ent, _, tr, _, _ = T4[d]
        n_fit = tr * (1 - HP["val"])
        for lq in HP["low_q"][d]:
            print(f"  {d:4s} 낮은 분위수 {lq:<7g}: 학습 전체 {tr:,} 개면 꼬리 {tr * lq:,.1f} 개, 검증 뺀 70% 면 {n_fit * lq:,.1f} 개,"
                  f" 실체 하나({tr / ent:,.0f} 개)면 {tr / ent * lq:,.1f} 개")
    # 식 7 이 th 아래로 가는지
    th, beta, gamma, q, n = -10.0, 2.0, 0.1, 1e-4, 100000
    n_th = 1000
    print(f"  식 7 예: th {th}, β {beta}, γ {gamma}, q {q}, N' {n:,}, N'_th {n_th:,} -> th_F = {pot_threshold(th, beta, gamma, q, n, n_th):.3f} (th 보다 작다)")


def gru_params(inp, h):
    return 3 * (inp * h + h * h + h)


def calc11_params():
    hr("셈 11. 파라미터 수 (내 셈, 가정: 그림 3 의 층 하나씩, GRU 편향 한 벌, SSM 은 T · O 행렬만)")
    h, z = HP["units"], HP["zdim"]
    out = {}
    for d in DS:
        M = T4[d][1]
        q = dict(gru=gru_params(M, h), dense=(z + h) * h + h, mu=h * z + z, sigma=h * z + z, nf=HP["nf"] * (z + z + 1))
        p = dict(ssm=2 * z * z, gru=gru_params(z, h), dense=h * h + h, mu=h * M + M, sigma=h * M + M)
        tot = sum(q.values()) + sum(p.values())
        out[d] = tot
        print(f"  {d:4s} M = {M}: qnet {sum(q.values()):,} {q}  pnet {sum(p.values()):,} {p}  합 {tot:,}")
    print(f"  압축: SMD 38 차원 -> z 3 차원. 결정적 기억 e_t · d_t 는 각 {h} 차원")
    return out


def calc12_time():
    hr("셈 12. 학습 시간 (부록 B, 「에폭당 분」 x 20 에폭, 조기 종료 전 최대)")
    for d, m in HP["min_per_epoch"].items():
        print(f"  {d:4s} {m} 분 x 20 = {m * 20} 분 = {m * 20 / 60:.1f} 시간")


def binom_pmf(n, p):
    out = [0.0] * (n + 1)
    lp, lq = (math.log(p) if p > 0 else None), math.log1p(-p)
    for k in range(n + 1):
        if p == 0:
            out[k] = 1.0 if k == 0 else 0.0
            continue
        out[k] = math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq)
    return out


def expected_f1(n_norm, seg_len, n_seg, q, adjust=True):
    """점마다 q 확률로 경보를 내는 무작위 탐지기의 F1 기댓값."""
    fp_pmf = binom_pmf(n_norm, q)
    n_anom = seg_len * n_seg
    e = 0.0
    if adjust:
        d = 1 - (1 - q) ** seg_len
        k_pmf = binom_pmf(n_seg, d)
        for k, pk in enumerate(k_pmf):
            if pk < 1e-15:
                continue
            tp = k * seg_len
            for fp, pf in enumerate(fp_pmf):
                if pf < 1e-15:
                    continue
                den = 2 * tp + fp + (n_anom - tp)
                e += pk * pf * (2 * tp / den if den else 0)
    else:
        tp_pmf = binom_pmf(n_anom, q)
        for tp, pt in enumerate(tp_pmf):
            if pt < 1e-15:
                continue
            for fp, pf in enumerate(fp_pmf):
                if pf < 1e-15:
                    continue
                den = 2 * tp + fp + (n_anom - tp)
                e += pt * pf * (2 * tp / den if den else 0)
    return e


def calc13_point_adjust():
    hr("셈 13. 점 보정(point-adjust) 아래 무작위 탐지기의 F1 기댓값 (원문 자료가 아니다)")
    n_norm, n_anom = 900, 100  # 이상 비율 10% (MSL 10.72 % 와 SMAP 13.13 % 사이)
    qs = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3]
    cases = [(100, 1, "구간 하나 100 점"), (10, 10, "구간 열 개 x 10 점"), (1, 100, "점 이상 100 개")]
    table = {}
    for L, S, name in cases:
        vals = [expected_f1(n_norm, L, S, q) for q in qs]
        table[name] = vals
        b = max(range(len(qs)), key=lambda i: vals[i])
        print(f"  {name:16s} " + "  ".join(f"q {q:g}: {v:.3f}" for q, v in zip(qs, vals)) + f"   최대 {vals[b]:.3f} (q = {qs[b]})")
    raw = [expected_f1(n_norm, 1, 100, q, adjust=False) for q in qs]
    print(f"  보정 없음(점 단위)   " + "  ".join(f"q {q:g}: {v:.3f}" for q, v in zip(qs, raw)))
    return qs, table, raw


# ---------------------------------------------------------------- SVG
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


COL = {"LSTM-NDT": "#c0392b", "DAGMM": "#b59a00", "LSTM-VAE": "#2e8b57", "OmniAnomaly": "#8e44ad",
       "Donut": "#777777", "EncDec-AD": "#3b6ea5"}


def fig01_f1_vs_best(rows):
    w, h = 760, 590
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">표 2 의 F1 대 그림 4 의 F1best, 같은 방법 · 같은 데이터셋 16 칸 (내 읽기)</text>')
    X, Y = axes(out, 80, 50, 520, 380, (0.5, 1.0), (0.5, 1.0), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "표 2 의 F1 (각 방법의 문턱 고르기)", "그림 4 의 F1best (시험 라벨로 고른 문턱)")
    out.append(f'<line x1="{X(0.5):.1f}" y1="{Y(0.5):.1f}" x2="{X(1.0):.1f}" y2="{Y(1.0):.1f}" stroke="#bbb" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{X(0.66):.1f}" y="{Y(0.63):.1f}" font-size="11" fill="#777">같으면 이 점선 위</text>')
    shape = {"SMAP": "circle", "MSL": "square", "SMD": "triangle", "Total": "diamond"}
    for m, d, f, b, gap in rows:
        x, y, c = X(f), Y(b), COL[m]
        s = shape[d]
        if s == "circle":
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{c}" fill-opacity="0.85"/>')
        elif s == "square":
            out.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="{c}" fill-opacity="0.85"/>')
        elif s == "triangle":
            out.append(f'<polygon points="{x:.1f},{y - 6:.1f} {x - 6:.1f},{y + 5:.1f} {x + 6:.1f},{y + 5:.1f}" fill="{c}" fill-opacity="0.85"/>')
        else:
            out.append(f'<polygon points="{x:.1f},{y - 6:.1f} {x + 6:.1f},{y:.1f} {x:.1f},{y + 6:.1f} {x - 6:.1f},{y:.1f}" fill="{c}" fill-opacity="0.85"/>')
        if gap < 0:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="none" stroke="#000" stroke-width="1.2"/>')
    yy = 478
    for i, m in enumerate(["LSTM-NDT", "DAGMM", "LSTM-VAE", "OmniAnomaly"]):
        out.append(f'<rect x="{90 + i * 130}" y="{yy - 9}" width="10" height="10" fill="{COL[m]}"/><text x="{105 + i * 130}" y="{yy}" font-size="11">{m}</text>')
    out.append(f'<text x="90" y="{yy + 20}" font-size="11">모양: 원 SMAP · 네모 MSL · 세모 SMD · 마름모 Total.</text>')
    out.append(f'<text x="90" y="{yy + 38}" font-size="11">검은 고리: F1best 가 F1 보다 작은 칸 둘(LSTM-NDT MSL · OmniAnomaly MSL).</text>')
    out.append(f'<text x="90" y="{yy + 56}" font-size="11">본문은 「표 2 의 방법들은 F1 과 F1best 사이에 뚜렷한 차이가 없다」 고 적는다. 차는 -0.005 ~ +0.160 이다(셈 5).</text>')
    out.append(f'<text x="90" y="{yy + 74}" font-size="11">같은 점수에서 문턱만 훑어 고른 F1best 는 어떤 문턱의 F1 보다도 작을 수 없다.</text>')
    out.append("</svg>")
    (HERE / "fig01_f1_vs_f1best.svg").write_text("\n".join(out), encoding="utf-8")


def fig02_ablation(fig):
    f5 = fig["fig5"]["values"]
    names = list(f5.keys())
    cols = ["#e08a1e", "#1f3fbf", "#3a8ee6", "#e7a2b5", "#d03cd0", "#b5283c", "#2e8b57"]
    w, h = 760, 490
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">그림 5 의 막대를 벡터 좌표로 읽은 값 (F1best, 한 번 실행)</text>')
    X0, Y0, W, H = 80, 70, 640, 300
    lo, hi = 0.65, 1.0

    def Y(v):
        return Y0 + H - (v - lo) / (hi - lo) * H
    out.append(f'<rect x="{X0}" y="{Y0}" width="{W}" height="{H}" fill="none" stroke="#999"/>')
    for v in [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]:
        out.append(f'<line x1="{X0}" y1="{Y(v):.1f}" x2="{X0 + W}" y2="{Y(v):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{X0 - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    gw = W / 3
    bw = gw * 0.8 / len(names)
    for gi, d in enumerate(DS):
        gx = X0 + gi * gw + gw * 0.1
        out.append(f'<text x="{X0 + gi * gw + gw / 2:.1f}" y="{Y0 + H + 18}" text-anchor="middle">{d}</text>')
        base = f5["OmniAnomaly"][d]
        for i, m in enumerate(names):
            v = f5[m][d]
            x = gx + i * bw
            out.append(f'<rect x="{x:.1f}" y="{Y(v):.1f}" width="{bw - 2:.1f}" height="{Y(lo) - Y(v):.1f}" fill="{cols[i]}" fill-opacity="0.85"/>')
            if m != "OmniAnomaly":
                dy = 4 + (12 if i % 2 == 0 else 0)
                out.append(f'<text x="{x + bw / 2 - 1:.1f}" y="{Y(v) - dy:.1f}" text-anchor="middle" font-size="9">{v - base:+.3f}</text>')
            else:
                out.append(f'<text x="{x + bw / 2 - 1:.1f}" y="{Y(v) - 4:.1f}" text-anchor="middle" font-size="9">{v:.3f}</text>')
    out.append(f'<text transform="translate({X0 - 44},{Y0 + H / 2}) rotate(-90)" text-anchor="middle">F1best (세로축이 0.65 에서 시작)</text>')
    for i, m in enumerate(names):
        x = 80 + (i % 4) * 165
        y = 415 + (i // 4) * 18
        out.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" fill="{cols[i]}"/><text x="{x + 15}" y="{y}" font-size="11">{m}</text>')
    out.append('<text x="80" y="465" font-size="11">막대 위 숫자: OmniAnomaly 막대와의 차. MSL 은 일곱 막대가 0.890 ~ 0.901 (폭 0.011) 안이다.</text>')
    out.append('<text x="80" y="482" font-size="11">z 연결을 모두 뺀 판이 SMAP -0.158 · SMD -0.206 으로 가장 크게 떨어진다. 반복 · 흩어짐은 원문에 없다.</text>')
    out.append("</svg>")
    (HERE / "fig02_ablation_fig5.svg").write_text("\n".join(out), encoding="utf-8")


def fig03_zdim(v, others):
    w, h = 780, 470
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">SMAP: z 차원별 F1best (그림 7) 와 비교 상대 다섯의 F1best (그림 4)</text>')
    X, Y = axes(out, 80, 50, 560, 300, (0, 33), (0.65, 0.92), [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 24, 32],
                [0.65, 0.7, 0.75, 0.8, 0.85, 0.9], "z 차원", "F1best")
    for m, b in sorted(others.items(), key=lambda t: -t[1]):
        out.append(f'<line x1="{X(0):.1f}" y1="{Y(b):.1f}" x2="{X(33):.1f}" y2="{Y(b):.1f}" stroke="{COL[m]}" stroke-dasharray="5 3"/>')
        out.append(f'<text x="{X(33) + 4:.1f}" y="{Y(b) + 4:.1f}" font-size="10" fill="{COL[m]}">{m} {b:.3f}</text>')
    ks = sorted(v)
    pts = " ".join(f"{X(k):.1f},{Y(v[k]):.1f}" for k in ks)
    out.append(f'<polyline points="{pts}" fill="none" stroke="#8e44ad" stroke-width="2"/>')
    for k in ks:
        r = 6 if k == 3 else 4
        out.append(f'<circle cx="{X(k):.1f}" cy="{Y(v[k]):.1f}" r="{r}" fill="#8e44ad"/>')
    out.append(f'<text x="{X(3) + 8:.1f}" y="{Y(v[3]) - 8:.1f}" font-size="11" fill="#8e44ad">고른 값 z = 3: {v[3]:.3f} (13 값 중 최댓값)</text>')
    out.append(f'<text x="{X(5):.1f}" y="{Y(v[5]) + 18:.1f}" font-size="11" fill="#8e44ad" text-anchor="middle">z = 5: {v[5]:.3f}</text>')
    out.append('<text x="80" y="412" font-size="11">본문: 「z 차원 3 ~ 32 에서 F1best 가 뚜렷이 바뀌지 않는다」. SMAP 의 3 ~ 32 범위는 0.797 ~ 0.853 (폭 0.056) 이다.</text>')
    out.append('<text x="80" y="430" font-size="11">z = 3 이면 그림 4 의 SMAP 순위가 6 개 중 2 위, z = 5 였다면 4 위다 (셈 8). z 는 시험 라벨로 잰 이 곡선에서 골랐다.</text>')
    out.append('<text x="80" y="448" font-size="11">비교 상대의 점선은 그 방법 한 설정의 값이다. 비교 상대에게 같은 훑기를 했다는 말은 원문에 없다.</text>')
    out.append("</svg>")
    (HERE / "fig03_zdim_smap.svg").write_text("\n".join(out), encoding="utf-8")


def fig04_point_adjust(qs, table, raw):
    w, h = 800, 500
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">점 보정 아래 무작위 탐지기의 F1 기댓값 (내 셈 13, 원문 자료가 아니다)</text>')
    X, Y = axes(out, 80, 50, 560, 300, (0.001, 0.3), (0, 1.0), [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
                [0, 0.2, 0.4, 0.6, 0.8, 1.0], "경보를 내는 점의 비율 q (로그 눈금)", "F1 기댓값", logx=True)
    cols = ["#c0392b", "#e08a1e", "#3b6ea5"]
    for (name, vals), c in zip(table.items(), cols):
        pts = " ".join(f"{X(q):.1f},{Y(v):.1f}" for q, v in zip(qs, vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>')
        for q, v in zip(qs, vals):
            out.append(f'<circle cx="{X(q):.1f}" cy="{Y(v):.1f}" r="3" fill="{c}"/>')
    pts = " ".join(f"{X(q):.1f},{Y(v):.1f}" for q, v in zip(qs, raw))
    out.append(f'<polyline points="{pts}" fill="none" stroke="#999" stroke-width="1.5" stroke-dasharray="4 3"/>')
    for i, (name, c) in enumerate(zip(table.keys(), cols)):
        out.append(f'<rect x="{90 + i * 200}" y="{406}" width="10" height="10" fill="{c}"/><text x="{105 + i * 200}" y="{415}" font-size="11">보정, {name}</text>')
    out.append('<line x1="90" y1="433" x2="100" y2="433" stroke="#999" stroke-dasharray="4 3"/><text x="105" y="437" font-size="11">보정 없음 (점 단위). 점 이상 100 개의 보정 곡선과 겹친다(구간 길이 1 이면 보정이 바꾸는 것이 없다)</text>')
    out.append('<text x="90" y="465" font-size="11">점 1,000 개, 이상 100 개(10%). 탐지기는 점수 없이 점마다 확률 q 로 경보를 낸다. 구간 안 한 점만 맞혀도 구간 전체를 맞음으로 센다.</text>')
    out.append('<text x="90" y="483" font-size="11">이상이 긴 구간 하나로 몰려 있을수록 무작위 경보의 F1 이 커진다. 원문 세 자료의 구간 길이는 원문에 적혀 있지 않다.</text>')
    out.append("</svg>")
    (HERE / "fig04_point_adjust_toy.svg").write_text("\n".join(out), encoding="utf-8")


def fig05_omni_best(out6):
    w, h = 720, 420
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">OmniAnomaly 의 F1best 가 적힌 네 자리와 POT 로 얻은 F1 (내 읽기)</text>')
    X0, Y0, W, H = 140, 50, 480, 240
    lo, hi = 0.83, 0.97

    def Xv(v):
        return X0 + (v - lo) / (hi - lo) * W
    out.append(f'<rect x="{X0}" y="{Y0}" width="{W}" height="{H}" fill="none" stroke="#999"/>')
    for v in [0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96]:
        out.append(f'<line x1="{Xv(v):.1f}" y1="{Y0}" x2="{Xv(v):.1f}" y2="{Y0 + H}" stroke="#eee"/>')
        out.append(f'<text x="{Xv(v):.1f}" y="{Y0 + H + 16}" text-anchor="middle">{v:.2f}</text>')
    marks = [("table3", "#000", "표 3 F1best"), ("fig4", "#c0392b", "그림 4"), ("fig5", "#e08a1e", "그림 5"),
             ("fig7_z3", "#3b6ea5", "그림 7 (z = 3)")]
    for i, d in enumerate(DS):
        yc = Y0 + 40 + i * 80
        out.append(f'<text x="{X0 - 10}" y="{yc + 4}" text-anchor="end">{d}</text>')
        out.append(f'<line x1="{X0}" y1="{yc}" x2="{X0 + W}" y2="{yc}" stroke="#ddd"/>')
        pot = T3[d][0]
        out.append(f'<rect x="{Xv(pot) - 5:.1f}" y="{yc - 5}" width="10" height="10" fill="none" stroke="#555" stroke-width="1.5"/>')
        for j, (k, c, _) in enumerate(marks):
            out.append(f'<circle cx="{Xv(out6[d][k]):.1f}" cy="{yc - 14 + j * 9}" r="4" fill="{c}"/>')
    for j, (k, c, name) in enumerate(marks):
        out.append(f'<circle cx="{150 + j * 120}" cy="322" r="4" fill="{c}"/><text x="{158 + j * 120}" y="326" font-size="11">{name}</text>')
    out.append('<rect x="145" y="337" width="10" height="10" fill="none" stroke="#555" stroke-width="1.5"/><text x="160" y="346" font-size="11">표 2 · 3 의 POT 로 얻은 F1</text>')
    out.append('<text x="40" y="372" font-size="11">MSL: 그림 4 의 0.894 가 POT F1 0.8989 보다 작고, 그림 5 · 7 의 0.901 과 다르다. SMD: 그림 4 · 5 는 0.960, 표 3 · 그림 7 은 0.962.</text>')
    out.append('<text x="40" y="390" font-size="11">세 그림의 막대 · 점은 소수 셋째 자리 값으로 그려져 있다(벡터 좌표).</text>')
    out.append('<text x="40" y="408" font-size="11">한 데이터셋의 네 점은 겹치지 않게 위아래로 조금 벌려 그렸다. 가로 위치만 값이다.</text>')
    out.append("</svg>")
    (HERE / "fig05_omni_f1best_sources.svg").write_text("\n".join(out), encoding="utf-8")


def main():
    fig = load_fig()
    anom = calc1_datasets()
    r_implied = calc2_f1()
    calc3_total(anom, r_implied)
    calc4_text()
    rows = calc5_f1_vs_best(fig)
    out6 = calc6_omni_best(fig)
    calc7_ablation(fig)
    v, others = calc8_zdim(fig)
    calc9_hitrate()
    calc10_pot()
    calc11_params()
    calc12_time()
    qs, table, raw = calc13_point_adjust()
    fig01_f1_vs_best(rows)
    fig02_ablation(fig)
    fig03_zdim(v, others)
    fig04_point_adjust(qs, table, raw)
    fig05_omni_best(out6)
    print("\n그림 다섯을 썼다.")


if __name__ == "__main__":
    main()
