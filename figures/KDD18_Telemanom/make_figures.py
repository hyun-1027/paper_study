"""Telemanom (KDD 2018) 노트의 책상 확인 셈과 그림.

표준 라이브러리만 쓴다. python make_figures.py 로 셈 1 ~ 12 를 찍고 그림 셋을 쓴다.
셈 11 은 read_fig4.py 가 쓴 fig4_readings.json 을 읽는다(없으면 건너뛴다).
표의 숫자는 arXiv v3(2018-06-06, KDD 게재판 머리글) 과 v1(2018-02-13) 에서 옮겼다.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 원문 표
# 표 1 (v3): 이상 구간 수, 점 · 맥락 이상, 채널, ISA, 평가한 값
T1_V3 = {"SMAP": dict(seq=69, point=43, ctx=26, ch=55, isa=28, vals=429735),
         "MSL": dict(seq=36, point=19, ctx=17, ch=27, isa=19, vals=66709),
         "Total": dict(seq=105, point=62, ctx=43, ch=82, isa=47, vals=496444)}
T1_V3_PCT = {"SMAP": (62, 38), "MSL": (53, 47), "Total": (59, 41)}
T1_V1 = {"SMAP": dict(seq=68, point=43, ctx=25, ch=55, isa=28, vals=448031),
         "MSL": dict(seq=44, point=25, ctx=19, ch=29, isa=19, vals=88094),
         "Total": dict(seq=112, point=68, ctx=44, ch=84, isa=47, vals=536125)}
T1_V1_PCT = {"SMAP": (63, 37), "MSL": (57, 43), "Total": (61, 39)}

# 표 2: (방식, 우주선, 정밀도 %, 재현율 %, 표의 F 값)
T2_V3 = [
    ("비모수 + 가지치기 p=0.13", "MSL", 92.6, 69.4, 0.69),
    ("비모수 + 가지치기 p=0.13", "SMAP", 85.5, 85.5, 0.71),
    ("비모수 + 가지치기 p=0.13", "Total", 87.5, 80.0, 0.71),
    ("비모수, 가지치기 없음", "MSL", 75.8, 69.4, 0.61),
    ("비모수, 가지치기 없음", "SMAP", 43.0, 92.8, 0.44),
    ("비모수, 가지치기 없음", "Total", 48.9, 84.8, 0.47),
    ("가우스 꼬리 e=0.0001", "MSL", 84.2, 44.4, 0.54),
    ("가우스 꼬리 e=0.0001", "SMAP", 88.5, 78.3, 0.71),
    ("가우스 꼬리 e=0.0001", "Total", 87.5, 66.7, 0.66),
    ("가우스 꼬리 e=0.01", "MSL", 61.3, 52.8, 0.48),
    ("가우스 꼬리 e=0.01", "SMAP", 82.4, 81.2, 0.68),
    ("가우스 꼬리 e=0.01", "Total", 75.8, 71.4, 0.62),
    ("가우스 꼬리 e=0.01 + 가지치기", "MSL", 88.2, 41.7, 0.54),
    ("가우스 꼬리 e=0.01 + 가지치기", "SMAP", 92.7, 73.9, 0.71),
    ("가우스 꼬리 e=0.01 + 가지치기", "Total", 91.7, 62.9, 0.66),
]
T2_V1 = [  # v1 은 F1 이라 적는다
    ("비모수 + 가지치기 p=0.1", "MSL", 50.9, 63.6, 0.57),
    ("비모수 + 가지치기 p=0.1", "SMAP", 62.6, 91.2, 0.74),
    ("비모수 + 가지치기 p=0.1", "Total", 58.4, 80.4, 0.68),
    ("비모수, 가지치기 없음", "MSL", 22.0, 70.5, 0.34),
    ("비모수, 가지치기 없음", "SMAP", 10.8, 98.5, 0.19),
    ("비모수, 가지치기 없음", "Total", 12.9, 87.5, 0.22),
    ("가우스 꼬리 e=0.0001", "MSL", 32.4, 54.5, 0.41),
    ("가우스 꼬리 e=0.0001", "SMAP", 20.3, 57.4, 0.30),
    ("가우스 꼬리 e=0.0001", "Total", 23.7, 56.3, 0.33),
    ("가우스 꼬리 e=0.001", "MSL", 21.0, 56.8, 0.51),
    ("가우스 꼬리 e=0.001", "SMAP", 17.8, 66.2, 0.54),
    ("가우스 꼬리 e=0.001", "Total", 18.8, 62.5, 0.53),
    ("가우스 꼬리 e=0.001 + 가지치기", "MSL", 57.9, 25.0, 0.35),
    ("가우스 꼬리 e=0.001 + 가지치기", "SMAP", 82.9, 50.0, 0.62),
    ("가우스 꼬리 e=0.001 + 가지치기", "Total", 75.0, 40.2, 0.52),
]
# 표 3 (v3): 평균 예측 오차 %
T3_V3 = {"MSL": 6.8, "SMAP": 5.5, "Total": 5.9}
# 표 4 (v3): 점 · 맥락 재현율 %
T4_V3 = {"MSL": (78.9, 58.8), "SMAP": (95.3, 76.0), "Total": (90.3, 69.0)}
T4_V1 = {"MSL": (80.0, 42.1), "SMAP": (97.7, 79.2), "Total": (91.3, 62.8)}


def hr(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def r1(x):
    """원문처럼 소수 첫째 자리 % 로 반올림."""
    return round(x * 1000 + 1e-9) / 10


def fbeta(p, r, beta):
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def ks_for(pct, n):
    """k / n 을 소수 첫째 자리 % 로 반올림했을 때 pct 가 되는 k 들."""
    return [k for k in range(n + 1) if r1(k / n) == pct]


def ks_for_int_pct(pct, n):
    return [k for k in range(n + 1) if round(100 * k / n + 1e-9) == pct]


# ---------------------------------------------------------------- 셈 1
def check_table1():
    hr("셈 1. 표 1 의 비율과 합")
    for tag, t, pct in (("v3", T1_V3, T1_V3_PCT), ("v1", T1_V1, T1_V1_PCT)):
        for k in ("SMAP", "MSL", "Total"):
            d = t[k]
            pp = 100 * d["point"] / d["seq"]
            cp = 100 * d["ctx"] / d["seq"]
            ok = round(pp) == pct[k][0] and round(cp) == pct[k][1] and d["point"] + d["ctx"] == d["seq"]
            print(f"  {tag} {k:5s} 점 {d['point']}/{d['seq']} = {pp:.1f}% 맥락 {cp:.1f}%  표 {pct[k]}  {'맞음' if ok else '어긋남'}")
        for f in ("seq", "point", "ctx", "ch", "isa", "vals"):
            s = t["SMAP"][f] + t["MSL"][f]
            print(f"  {tag} {f:6s} SMAP + MSL = {s:,}  Total {t['Total'][f]:,}  {'맞음' if s == t['Total'][f] else '어긋남'}")


# ---------------------------------------------------------------- 셈 2, 3
def reconstruct(rows, t1, label):
    """표 2 의 정밀도 · 재현율에서 맞음(TP) · 거짓 경보(FP) 수를 되살린다."""
    hr(f"셈 2. 표 2 ({label}) 에서 개수 되살리기 — TP = 재현율 x 이상 구간 수, FP 는 정밀도에서")
    out = {}
    for name, sc, P, R, F in rows:
        n = t1[sc]["seq"]
        tps = ks_for(R, n)
        sols = []
        for tp in tps:
            for fp in range(0, 2000):
                if tp + fp and r1(tp / (tp + fp)) == P:
                    sols.append((tp, fp))
        out[(name, sc)] = sols
        print(f"  {name:28s} {sc:5s} P {P:5.1f} R {R:5.1f}  -> (TP, FP) 후보 {sols[:4]}{' ...' if len(sols) > 4 else ''}")
    # Total = MSL + SMAP 인지
    names = sorted({k[0] for k in out}, key=lambda s: [r[0] for r in rows].index(s))
    for name in names:
        a, b, c = out[(name, "MSL")], out[(name, "SMAP")], out[(name, "Total")]
        hit = [(x, y) for x in a for y in b if (x[0] + y[0], x[1] + y[1]) in c]
        print(f"  합 확인 {name:28s}: MSL + SMAP = Total 이 되는 짝 {len(hit)} 개 {hit[:2]}")
    return out


def check_fcol(rows, label, claimed):
    hr(f"셈 3. 표 2 ({label}) 의 F 열을 같은 줄의 정밀도 · 재현율로 다시 셈 (표는 {claimed} 라 적는다)")
    res = []
    for name, sc, P, R, F in rows:
        p, r = P / 100, R / 100
        f05, f1, f2 = fbeta(p, r, 0.5), fbeta(p, r, 1), fbeta(p, r, 2)
        res.append((name, sc, F, f05, f1, f2))
        print(f"  {name:28s} {sc:5s} 표 {F:.2f}  F0.5 {f05:.3f}  F1 {f1:.3f}  F2 {f2:.3f}")
    return res


# ---------------------------------------------------------------- 셈 4
def check_table4():
    hr("셈 4. 표 4 (v3) 의 점 · 맥락 재현율이 표 1 · 표 2 와 맞는가")
    tp_total = {"MSL": 25, "SMAP": 59, "Total": 84}  # 셈 2 의 유일한 해
    for sc in ("MSL", "SMAP", "Total"):
        npt, nct = T1_V3[sc]["point"], T1_V3[sc]["ctx"]
        rp, rc = T4_V3[sc]
        kp, kc = ks_for(rp, npt), ks_for(rc, nct)
        print(f"  {sc:5s} 점 {rp}% of {npt}: k = {kp}   맥락 {rc}% of {nct}: k = {kc}")
        if kp and not kc:
            k = tp_total[sc] - kp[0]
            print(f"        맥락 {nct} 에서 {rc}% 를 내는 정수 k 가 없다. 표 2 의 TP {tp_total[sc]} 에서 점 {kp[0]} 을 빼면 맥락 {k}/{nct} = {100 * k / nct:.1f}%")
            alt = [(n, ks_for(rc, n)) for n in range(nct - 3, nct + 4) if ks_for(rc, n)]
            print(f"        {rc}% 를 내는 가까운 분모: {alt}")


# ---------------------------------------------------------------- 셈 5
def check_table3():
    hr("셈 5. 표 3 의 Total 5.9% 는 어떤 평균인가")
    m, s = T3_V3["MSL"], T3_V3["SMAP"]
    by_ch = (m * T1_V3["MSL"]["ch"] + s * T1_V3["SMAP"]["ch"]) / T1_V3["Total"]["ch"]
    by_val = (m * T1_V3["MSL"]["vals"] + s * T1_V3["SMAP"]["vals"]) / T1_V3["Total"]["vals"]
    by_seq = (m * T1_V3["MSL"]["seq"] + s * T1_V3["SMAP"]["seq"]) / T1_V3["Total"]["seq"]
    print(f"  채널 수 가중 {by_ch:.3f}%  이상 구간 수 가중 {by_seq:.3f}%  평가한 값 수 가중 {by_val:.3f}%   표 {T3_V3['Total']}%")


# ---------------------------------------------------------------- 셈 6
def check_text_numbers():
    hr("셈 6. 본문 4.3 절의 차이 값")
    print(f"  재현율 84.8 -> 80.0: {84.8 - 80.0:.1f} 점(본문 4.8)   정밀도 48.9 -> 87.5: {87.5 - 48.9:.1f} 점(본문 38.6)")
    print(f"  맥락 이상 비율 43/105 = {100 * 43 / 105:.1f}% (본문 41%)")


# ---------------------------------------------------------------- 셈 7
def check_fig2():
    hr("셈 7. 그림 2 의 가지치기 예")
    e = [0.01396, 0.01072, 0.00994]
    for i in (1, 2):
        d = (e[i - 1] - e[i]) / e[i - 1]
        print(f"  d({i}) = ({e[i - 1]} - {e[i]}) / {e[i - 1]} = {d:.4f}   p = 0.1 보다 {'크다' if d > 0.1 else '작다'}")


# ---------------------------------------------------------------- 셈 8
def check_fig3():
    hr("셈 8. 그림 3 의 숫자 줄 — 오차 e 와 매끈한 오차 e_s")
    x = [1.40, 1.40, 1.40, 1.45, 1.45, 1.40]   # t = 106 ~ 111 의 원격 측정값
    yhat = [1.39, 1.39, 1.36, 1.48, 1.46, 1.41]
    e_fig = [0.01, 0.01, 0.04, 0.03, 0.01, 0.01]
    es_fig = [0.016, 0.014, 0.015, 0.017, 0.015, 0.012]
    same = [round(abs(a - b), 2) for a, b in zip(x, yhat)]
    nxt = [round(abs(x[i + 1] - yhat[i]), 2) for i in range(5)]
    print(f"  그림의 e          {e_fig}")
    print(f"  |x(t) - y^(t)|     {same}   (같은 걸음과 비교)")
    print(f"  |x(t+1) - y^(t)|   {nxt}        (본문 정의 y(t) = x(t+1), t = 106 ~ 110)")
    # 한 α 의 재귀 EWMA e_s(t) = e_s(t-1) + α (e(t) - e_s(t-1)) 로 맞출 수 있는가.
    # 그림 숫자의 반올림 폭(e 는 ±0.005, e_s 는 ±0.0005)을 넣고 α 의 가능 구간을 걸음마다 구한다.
    lo_all, hi_all = 0.0, 1.0
    for t in range(1, 6):
        num = (es_fig[t] - 0.0005 - (es_fig[t - 1] + 0.0005), es_fig[t] + 0.0005 - (es_fig[t - 1] - 0.0005))
        den = (e_fig[t] - 0.005 - (es_fig[t - 1] + 0.0005), e_fig[t] + 0.005 - (es_fig[t - 1] - 0.0005))
        # α = num / den, 네 꼭짓점과 부호를 따져 구간을 잡는다(den 이 0 을 지나면 구간을 열어 둔다)
        if den[0] <= 0 <= den[1]:
            lo, hi = 0.0, 1.0
        else:
            cands = [a / b for a in num for b in den]
            lo, hi = max(0.0, min(cands)), min(1.0, max(cands))
        lo_all, hi_all = max(lo_all, lo), min(hi_all, hi)
        print(f"  걸음 {t}: α 가능 구간 [{lo:.3f}, {hi:.3f}]")
    print(f"  모든 걸음을 함께 맞추는 α 구간: [{lo_all:.3f}, {hi_all:.3f}] -> {'있다' if lo_all <= hi_all else '없다'}")


# ---------------------------------------------------------------- 셈 9
def lstm_params(inp, h):
    # 케라스 꼴: 문 넷, 문마다 입력 가중치 + 순환 가중치 + 편향 하나
    return 4 * (inp * h + h * h + h)


def check_params():
    hr("셈 9. 채널 모형 하나의 파라미터 수 (2 층 x 80 단위, 출력 1)")
    for sc, inp in (("SMAP", 25), ("MSL", 55)):
        l1, l2, dense = lstm_params(inp, 80), lstm_params(80, 80), 80 + 1
        tot = l1 + l2 + dense
        print(f"  {sc}: 입력 {inp} -> 1 층 {l1:,} + 2 층 {l2:,} + 출력 {dense} = {tot:,}")
    tot_all = 55 * (lstm_params(25, 80) + lstm_params(80, 80) + 81) + 27 * (lstm_params(55, 80) + lstm_params(80, 80) + 81)
    print(f"  82 채널 모형 합: {tot_all:,}")


# ---------------------------------------------------------------- 셈 10
def check_setup():
    hr("셈 10. 실험 설정의 크기")
    for sc in ("SMAP", "MSL"):
        v, ch = T1_V3[sc]["vals"], T1_V3[sc]["ch"]
        print(f"  {sc}: 평가한 값 {v:,} / 채널 {ch} = {v / ch:,.0f} 값   (5 일을 1 분 창으로 모으면 {5 * 24 * 60:,})")
    print(f"  h = 2,100 값 = 1 분 창 {2100 / 60:.0f} 시간 = 70 분 묶음 {2100 // 70} 개")
    z = [2.5 + 0.5 * i for i in range(16)]
    print(f"  z 후보 2.5, 3.0, ..., 10.0: {len(z)} 개 (끝 {z[-1]})")


# ---------------------------------------------------------------- 셈 11
def check_fig4():
    hr("셈 11. 그림 4 를 읽은 값 -> 정수 개수")
    path = HERE / "fig4_readings.json"
    if not path.exists():
        print("  fig4_readings.json 이 없다. read_fig4.py 를 먼저 돌린다.")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"  눈금 0.1 당 픽셀 x {data['px_per_0.1']['x']}, y {data['px_per_0.1']['y']}")
    rows = []
    for p in data["points"]:
        tp = round(p["recall"] * 105)
        fp = round(tp / p["precision"] - tp)
        rows.append((p["series"], p["recall"], p["precision"], tp, fp, tp / (tp + fp)))
        print(f"  {p['series']:14s} R {p['recall']:.4f} (TP {tp}, {tp}/105 = {tp / 105:.4f})  P {p['precision']:.4f} (FP {fp}, {tp}/{tp + fp} = {tp / (tp + fp):.4f})")
    return rows


# ---------------------------------------------------------------- 셈 12
def mean(v):
    return sum(v) / len(v)


def pstd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


def runs(idx):
    out, cur = [], []
    for i in idx:
        if cur and i == cur[-1] + 1:
            cur.append(i)
        else:
            if cur:
                out.append(cur)
            cur = [i]
    if cur:
        out.append(cur)
    return out


def telemanom_threshold(es, zs):
    mu, sd = mean(es), pstd(es)
    best = None
    table = []
    for z in zs:
        eps = mu + z * sd
        below = [e for e in es if e < eps]
        above = [i for i, e in enumerate(es) if e > eps]
        if not above:
            table.append((z, eps, None, 0, 0))
            continue
        seqs = runs(above)
        val = ((mu - mean(below)) / mu + (sd - pstd(below)) / sd) / (len(above) + len(seqs) ** 2)
        table.append((z, eps, val, len(above), len(seqs)))
        if best is None or val > best[2]:
            best = (z, eps, val, seqs)
    return mu, sd, best, table


def prune(es, seqs, p):
    emax = sorted(((max(es[i] for i in s), k) for k, s in enumerate(seqs)), reverse=True)
    flat = {i for s in seqs for i in s}
    nominal_max = max(e for i, e in enumerate(es) if i not in flat)
    vals = [v for v, _ in emax] + [nominal_max]
    ds = [(vals[i - 1] - vals[i]) / vals[i - 1] for i in range(1, len(vals))]
    last = max([i for i, d in enumerate(ds, start=1) if d > p], default=0)
    keep = [emax[j][1] for j in range(last)]
    return vals, ds, keep


def toy_series():
    # 400 걸음의 작은 예. 원문 그림 2 의 모양을 흉내 낸다: 25 걸음마다 0.009 까지 오르는 봉우리,
    # 150 걸음에 정상인 높은 봉우리 0.0104, 275 걸음에 작은 혹 0.0112, 350 걸음에 큰 튐 0.0140.
    es = [0.0055 + 0.0035 * math.sin(math.pi * i / 25) ** 2 for i in range(400)]
    es[150] = 0.0104
    es[149] = es[151] = 0.0100
    es[275] = 0.0112
    es[274] = es[276] = 0.0106
    es[350] = 0.0140
    es[349] = es[351] = 0.0132
    return [round(e, 5) for e in es]


def check_toy():
    hr("셈 12. 작은 예로 문턱 고르기와 가지치기 (z = 2.5 ~ 10.0, p = 0.13, σ 는 모집단 꼴)")
    es = toy_series()
    zs = [2.5 + 0.5 * i for i in range(16)]
    mu, sd, best, table = telemanom_threshold(es, zs)
    print(f"  평균 {mu:.5f}  표준편차 {sd:.5f}")
    for z, eps, val, na, ns in table[:7]:
        print(f"   z {z:4.1f}  ε {eps:.5f}  넘은 값 {na:2d}  구간 {ns}  목적 {('%.4f' % val) if val is not None else '정의 안 됨(넘은 값 0)'}")
    print("   z 5.0 ~ 10.0: 넘은 값 0, 목적 정의 안 됨")
    z, eps, val, seqs = best
    ties = [t[0] for t in table if t[2] is not None and abs(t[2] - val) < 1e-12]
    print(f"  고른 z = {z}, ε = {eps:.5f}, 구간 {[(s[0], s[-1]) for s in seqs]}  (같은 목적 값을 내는 z: {ties})")
    for zz in ties:
        e2 = mu + zz * sd
        s2 = (max(es[i] for i in seqs[0]) - e2) / (mu + sd)
        print(f"    z = {zz} 를 고르면 점수 s = {s2:.3f}")
    vals, ds, keep = prune(es, seqs, 0.13)
    print(f"  가지치기: e_max(+ 정상 최댓값) {vals}  d {['%.3f' % d for d in ds]}  남는 구간 번호 {keep}")
    score = (max(es[i] for i in seqs[keep[0]]) - eps) / (mu + sd)
    print(f"  남은 구간 점수 s = (max - ε) / (μ + σ) = {score:.3f}")
    # 벌점이 없었다면: z = 2.5 의 구간 둘에 가지치기를 걸어 본다
    eps25 = mu + 2.5 * sd
    seqs25 = runs([i for i, e in enumerate(es) if e > eps25])
    vals25, ds25, keep25 = prune(es, seqs25, 0.13)
    print(f"  z = 2.5 (ε {eps25:.5f}) 의 구간 {[(s[0], s[-1]) for s in seqs25]} 에 가지치기: e_max {vals25}  d {['%.3f' % d for d in ds25]}  남는 구간 번호 {keep25}")
    return es, eps, eps25, seqs25, keep25


# ---------------------------------------------------------------- SVG
def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def axes(out, x0, y0, w, h, xr, yr, xt, yt, xlabel, ylabel):
    def X(v):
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


def fig_table2_vs_fig4(fig4_rows):
    w, h = 640, 510
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">표 2 의 Total 다섯 줄 대 그림 4 에서 읽은 점 (내 읽기)</text>')
    X, Y = axes(out, 80, 50, 500, 340, (0.55, 0.9), (0.45, 1.0), [0.6, 0.7, 0.8, 0.9], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "재현율", "정밀도")
    if fig4_rows:
        for s, r, p, tp, fp, _ in fig4_rows:
            c = "#e08a1e" if s == "nonparametric" else "#3b6ea5"
            out.append(f'<circle cx="{X(r):.1f}" cy="{Y(p):.1f}" r="6" fill="none" stroke="{c}" stroke-width="2"/>')
    tot = [(n, P / 100, R / 100) for n, sc, P, R, F in T2_V3 if sc == "Total"]
    for n, p, r in tot:
        c = "#e08a1e" if n.startswith("비모수") else "#3b6ea5"
        out.append(f'<rect x="{X(r) - 4:.1f}" y="{Y(p) - 4:.1f}" width="8" height="8" fill="{c}"/>')
    lab = {"비모수 + 가지치기 p=0.13": (8, 14), "비모수, 가지치기 없음": (8, -6), "가우스 꼬리 e=0.0001": (-10, 18),
           "가우스 꼬리 e=0.01": (8, 14), "가우스 꼬리 e=0.01 + 가지치기": (-10, -10)}
    for n, p, r in tot:
        dx, dy = lab[n]
        anchor = "end" if dx < 0 else "start"
        out.append(f'<text x="{X(r) + dx:.1f}" y="{Y(p) + dy:.1f}" text-anchor="{anchor}" font-size="11">{n}</text>')
    out.append('<rect x="90" y="445" width="8" height="8" fill="#555"/><text x="104" y="453" font-size="11">채운 네모: 표 2 Total (v3)</text>')
    out.append('<circle cx="94" cy="469" r="6" fill="none" stroke="#555" stroke-width="2"/><text x="104" y="473" font-size="11">빈 원: 그림 4 에서 읽은 점 15 개 (주황 = 비모수, 파랑 = 가우스 꼬리)</text>')
    out.append('<text x="104" y="493" font-size="11">p = 0.13 과 e = 0.0001 은 표보다 정밀도가 0.008 ~ 0.010 높게 그려져 있다 (거짓 경보 하나 차이, 셈 11)</text>')
    out.append("</svg>")
    (HERE / "fig01_table2_vs_fig4.svg").write_text("\n".join(out), encoding="utf-8")


def fig_fcol(res):
    w, h = 720, 450
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">표 2 (v3) 의 F0.5 열 대 같은 줄의 P · R 로 다시 센 F0.5 (내 셈)</text>')
    X, Y = axes(out, 80, 50, 520, 300, (0.4, 0.95), (0.4, 0.95), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                "표에 적힌 값", "다시 센 F0.5")
    out.append(f'<line x1="{X(0.4):.1f}" y1="{Y(0.4):.1f}" x2="{X(0.95):.1f}" y2="{Y(0.95):.1f}" stroke="#bbb" stroke-dasharray="4 3"/>')
    for name, sc, F, f05, f1, f2 in res:
        c = "#e08a1e" if name.startswith("비모수") else "#3b6ea5"
        out.append(f'<circle cx="{X(F):.1f}" cy="{Y(f05):.1f}" r="5" fill="{c}" fill-opacity="0.8"/>')
    out.append(f'<text x="{X(0.42):.1f}" y="{Y(0.42) - 8:.1f}" font-size="11" fill="#777">같으면 이 점선 위</text>')
    out.append('<text x="90" y="416" font-size="11">15 줄 모두 점선 위쪽이다. SMAP 비모수 + 가지치기 줄은 P = R = 85.5% 라 어떤 F_β 로 세도 0.855 인데 표는 0.71 이다.</text>')
    out.append('<text x="90" y="434" font-size="11">주황 = 비모수 문턱, 파랑 = 가우스 꼬리. v1(2018-02) 의 같은 열(F1)은 15 줄 중 12 줄이 P · R 과 맞는다(셈 3).</text>')
    out.append("</svg>")
    (HERE / "fig02_f_column.svg").write_text("\n".join(out), encoding="utf-8")


def fig_toy(es, eps, eps25, seqs25, keep25):
    w, h = 820, 380
    out = svg_open(w, h)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">작은 예: 문턱 고르기와 가지치기 (내 셈 12, 원문 자료가 아니다)</text>')
    X, Y = axes(out, 70, 45, 720, 220, (0, 399), (0.004, 0.015), [0, 100, 200, 300, 400], [0.005, 0.0075, 0.01, 0.0125, 0.015],
                "걸음", "매끈한 오차 e_s")
    pts = " ".join(f"{X(i):.1f},{Y(e):.1f}" for i, e in enumerate(es))
    out.append(f'<polyline points="{pts}" fill="none" stroke="#3b6ea5" stroke-width="1.2"/>')
    out.append(f'<line x1="{X(0):.1f}" y1="{Y(eps):.1f}" x2="{X(399):.1f}" y2="{Y(eps):.1f}" stroke="#c0392b" stroke-dasharray="5 3"/>')
    out.append(f'<text x="{X(5):.1f}" y="{Y(eps) - 5:.1f}" fill="#c0392b" font-size="11">목적 함수가 고른 문턱 (z = 3.0) ε = {eps:.4f}</text>')
    out.append(f'<line x1="{X(0):.1f}" y1="{Y(eps25):.1f}" x2="{X(399):.1f}" y2="{Y(eps25):.1f}" stroke="#999" stroke-dasharray="2 3"/>')
    out.append(f'<text x="{X(5):.1f}" y="{Y(eps25) + 13:.1f}" fill="#777" font-size="11">z = 2.5 의 문턱 {eps25:.4f}</text>')
    for k, s in enumerate(seqs25):
        i = max(s, key=lambda j: es[j])
        c = "#c0392b" if k in keep25 else "#999"
        out.append(f'<circle cx="{X(i):.1f}" cy="{Y(es[i]):.1f}" r="5" fill="{c}"/>')
    out.append(f'<text x="{X(350) - 8:.1f}" y="{Y(0.0140) + 4:.1f}" text-anchor="end" font-size="11" fill="#c0392b">큰 튐 0.0140: 남는다</text>')
    out.append(f'<text x="{X(275) - 8:.1f}" y="{Y(0.0112) - 6:.1f}" text-anchor="end" font-size="11" fill="#777">작은 혹 0.0112</text>')
    out.append(f'<text x="{X(150):.1f}" y="{Y(0.0104) - 8:.1f}" text-anchor="middle" font-size="11" fill="#555">정상 봉우리 0.0104</text>')
    out.append('<text x="70" y="326" font-size="11">작은 혹은 z = 3.0 문턱에서 이미 빠진다: 구간 수의 제곱 벌점 때문에 구간 둘(z = 2.5)보다 하나(z = 3.0)의 목적 값이 크다.</text>')
    out.append('<text x="70" y="344" font-size="11">z = 2.5 문턱을 쓰더라도 작은 혹은 가지치기로 정상이 된다: 다음 값(혹의 어깨 0.0106)으로 5.4% 만 내려가 p = 0.13 에 못 미친다.</text>')
    out.append('<text x="70" y="362" font-size="11">z = 3.0, 3.5, 4.0 은 같은 목적 값을 낸다. 원문은 같을 때 어느 z 를 고르는지 적지 않는다(이 셈은 가장 작은 z).</text>')
    out.append("</svg>")
    (HERE / "fig03_toy_threshold.svg").write_text("\n".join(out), encoding="utf-8")


def main():
    check_table1()
    reconstruct(T2_V3, T1_V3, "v3")
    reconstruct(T2_V1, T1_V1, "v1")
    res3 = check_fcol(T2_V3, "v3", "F0.5")
    res1 = check_fcol(T2_V1, "v1", "F1")
    n_match1 = sum(1 for r in res1 if abs(round(r[4], 2) - r[2]) < 0.006)
    n_match3 = sum(1 for r in res3 if abs(round(r[3], 2) - r[2]) < 0.006)
    print(f"  v1 F1 열이 다시 센 F1 과 0.01 안에서 맞는 줄: {n_match1} / {len(res1)}")
    print(f"  v3 F0.5 열이 다시 센 F0.5 와 0.01 안에서 맞는 줄: {n_match3} / {len(res3)}")
    check_table4()
    check_table3()
    check_text_numbers()
    check_fig2()
    check_fig3()
    check_params()
    check_setup()
    fig4_rows = check_fig4()
    es, eps, eps25, seqs25, keep25 = check_toy()
    fig_table2_vs_fig4(fig4_rows)
    fig_fcol(res3)
    fig_toy(es, eps, eps25, seqs25, keep25)
    print("\n그림 셋을 썼다.")


if __name__ == "__main__":
    main()
