"""Wu · Keogh (IEEE TKDE 2021) 노트의 책상 확인 셈 1 ~ 10 과 그림 셋.

표준 라이브러리만 쓴다. python make_figures.py 로 셈을 찍고 그림 셋을 쓴다.
- 셈 1 은 원문 표 1 의 숫자(arXiv v5, v1 과 같다)로 센다.
- 셈 2 는 read_figures.py 가 쓴 figures_wu_keogh.json 을 읽는다.
- 셈 3 ~ 10 은 check_public_labels.py 가 쓴 checks_wu_keogh.json 을 읽는다(공개 라벨 파일로 센 값).
Anomaly Transformer 의 숫자는 그 편 arXiv v5 표 1 · 표 13 에서, OmniAnomaly 의 이상 비율은 그 편 camera-ready 표 1 에서 옮겼다.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 원문 표 1: 자료 -> [(한 줄 식 번호, 푼 수)], 자료의 계열 수, 원문 백분율
TABLE1 = {
    "A1": ([("(3)", 30, 44.8), ("(4)", 14, 20.9)], 67, 65.7),
    "A2": ([("(3)", 40, 40.0), ("(4)", 57, 57.0)], 100, 97.0),
    "A3": ([("(5)", 84, 84.0), ("(6)", 14, 14.0)], 100, 98.0),
    "A4": ([("(5)", 39, 39.0), ("(6)", 38, 38.0)], 100, 77.0),
}
TOTAL = (316, 367, 86.1)
B_ONLY = 193  # 본문: 「(3) 또는 (5) 의 b 하나로 푸는 계열 193 / 367」

# Anomaly Transformer 표 1 (F1, %) 과 표 13 의 AR, OmniAnomaly 표 1 의 이상 비율
AT_F1 = {"SMAP": {"Ours": 96.69, "THOC": 90.68, "InterFusion": 89.14, "OmniAnomaly": 86.92},
         "MSL": {"Ours": 93.59, "THOC": 89.69, "InterFusion": 86.62, "OmniAnomaly": 87.67}}
AT_AR = {"SMAP": 0.128, "MSL": 0.105}
OMNI_AR = {"SMAP": 0.1313, "MSL": 0.1072}
AT_TEST = {"SMAP": 427617, "MSL": 73729}
# Anomaly Transformer 노트 셈 8: 그 편 표 1 의 P · R 과 표 13 의 AR 로 거꾸로 센 시험 정상 점의 경보 몫(%)
AT_ALARM = {"SMAP": {"Ours": 0.91, "THOC": 1.13, "InterFusion": 1.48, "OmniAnomaly": 0.98},
            "MSL": {"Ours": 0.96, "THOC": 1.39, "InterFusion": 2.50, "OmniAnomaly": 1.25}}


def floor_at(lens, n, r):
    """점 보정 아래 점마다 확률 r 의 무작위 경보, 기댓값의 비로 센 F1 (check_public_labels.py 와 같은 셈)."""
    a = sum(lens)
    tp = sum(l * (1 - (1 - r) ** l) for l in lens)
    p = tp / (tp + r * (n - a))
    rec = tp / a
    return 2 * p * rec / (p + rec)


def hr(t):
    print()
    print("=" * 8, t)


def load(name, maker):
    p = HERE / name
    if not p.exists():
        raise SystemExit(f"{name} 이 없다. 먼저 {maker} 를 돌린다.")
    return json.loads(p.read_text(encoding="utf-8"))


def calc1_table1():
    hr("셈 1. 표 1 의 백분율 · 소계 · 합계 · 193")
    tot_solved = tot_n = 0
    for k, (parts, n, sub_pct) in TABLE1.items():
        solved = sum(s for _, s, _ in parts)
        for eq, s, pct in parts:
            print(f"  {k} {eq}: {s}/{n} = {100 * s / n:.2f}% (원문 {pct}%)")
        print(f"  {k} 소계 {solved}/{n} = {100 * solved / n:.2f}% (원문 {sub_pct}%)")
        tot_solved += solved
        tot_n += n
    print(f"  합계 {tot_solved}/{tot_n} = {100 * tot_solved / tot_n:.2f}% (원문 {TOTAL[0]}/{TOTAL[1]} = {TOTAL[2]}%)")
    b = TABLE1["A1"][0][0][1] + TABLE1["A2"][0][0][1] + TABLE1["A3"][0][0][1] + TABLE1["A4"][0][0][1]
    print(f"  (3) · (5) 줄의 합 30 + 40 + 84 + 39 = {b} (본문 {B_ONLY}), {100 * b / tot_n:.1f}% 로 「반이 넘는다」")
    print(f"  풀지 못한 계열 {tot_n - tot_solved} 개 = {100 * (tot_n - tot_solved) / tot_n:.1f}%")


def calc2_fig10(fig):
    hr("셈 2. 그림 10 막대 높이(벡터 좌표)")
    w = 100 / fig["nbins"]
    tot = 0
    for b in fig["bars"]:
        c = round(b["count"])
        tot += c
        print(f"  칸 {b['bin']:2d} ({b['bin'] * w:5.2f} ~ {(b['bin'] + 1) * w:6.2f}%): {b['count']:.3f} -> {c}")
    print(f"  칸 수 {fig['nbins']} (칸 폭 {w}%), 막대 합 {tot} (야후 A1 계열 67)")
    last = round(fig["bars"][-1]["count"])
    q4 = sum(round(b["count"]) for b in fig["bars"] if b["bin"] >= 12)
    print(f"  마지막 칸 {last}/{tot} = {100 * last / tot:.1f}%, 75% 뒤 네 칸 {q4}/{tot} = {100 * q4 / tot:.1f}%")
    print(f"  위치가 고르게 퍼졌다면 칸마다 {tot / fig['nbins']:.1f} 개")
    return tot


def calc3_density(ck):
    hr("셈 3. NASA 채널의 가장 긴 이상 구간 / 시험 길이")
    for cid in ("D-2", "M-1", "M-2"):
        c = ck["nasa"]["named"][cid]
        print(f"  {cid} ({c['craft']}): {c['max_seg']}/{c['n']} = {100 * c['max_frac']:.1f}%  구간 {c['segs']}")
    print(f"  절반을 넘는 채널: {ck['nasa']['ge_half']}")
    g3 = ck["nasa"]["ge_third"]
    print(f"  1/3 이상 채널 {len(g3)} 개: {g3}")
    print(f"  그 가운데 D-2 · M-1 · M-2 를 뺀 수 {len([x for x in g3 if x not in ('D-2', 'M-1', 'M-2')])}")


def calc4_g1(ck):
    hr("셈 4. 그림 9 의 G-1")
    c = ck["nasa"]["named"]["G-1"]
    print(f"  labeled_anomalies.csv 의 G-1: 우주선 {c['craft']}, 구간 {c['segs']}, 시험 길이 {c['n']}")
    print("  원문 그림 9 제목은 「Mars Science Laboratory: G-1」, 라벨 조각이 4600 에서 시작한다")


def calc5_right_end(ck):
    hr("셈 5. NASA 82 채널의 마지막 이상 구간 끝 / 시험 길이")
    r = ck["nasa"]["right_end"]
    print(f"  채널 {r['n']}, 90% 뒤 {r['ge_0.9']} ({100 * r['ge_0.9'] / r['n']:.1f}%), 99% 뒤 {r['ge_0.99']} ({100 * r['ge_0.99'] / r['n']:.1f}%), 가운데값 {r['median']:.3f}")


def calc6_smd311(ck):
    hr("셈 6. SMD machine-3-11 열 19 의 한 줄 식 셋")
    s = ck["smd"]["3-11"]
    print(f"  시험 {s['n']} 점, 차원 {s['dims']}, 이상 점 {s['anom']}, 구간 {s['segments']}")
    for k, v in s["rules"].items():
        print(f"  {k}: 경보 {v['alarms']}, 라벨 밖 {v['outside']}, 맞힌 구간 {v['segments_hit']}/{len(s['segments'])}, 놓친 구간 {v['missed']}, "
              f"점 보정 P {v['pa_P']:.3f} R {v['pa_R']:.3f} F1 {v['pa_F1']:.3f}")


def calc7_smd25(ck):
    hr("셈 7. SMD machine-2-5 의 이상 구간")
    s = ck["smd"]["2-5"]
    print(f"  시험 {s['n']} 점, 구간 {s['nseg']} 개, 이상 점 {s['anom']}, 첫 구간 시작 {s['first']}, 끝 구간 끝 {s['last']}")
    print(f"  구간들이 걸친 폭 = 시험 길이의 {100 * s['span_frac']:.1f}%, 구간 길이 {sorted(s['seg_lens'])}")


def calc8_nab(ck):
    hr("셈 8. Numenta 그림 2 와 NY 택시 라벨")
    a = ck["nab"]["aisd"]
    print(f"  art_increase_spike_density {a['n']} 점, 라벨 창 {a['window']}, 라벨 {a['label']}")
    print(f"  movstd(AISD,5) > 10: 경보 {a['alarms']}, 창 안 {a['inside_window']}, 창 밖 {a['outside_at']}")
    print(f"  nyc_taxi 라벨 {len(ck['nab']['nyc_taxi_labels'])} 개: {ck['nab']['nyc_taxi_labels']}")


def calc9_sets(ck):
    hr("셈 9. SMAP · MSL 시험 자료의 구성과 이상 비율")
    n = ck["nasa"]
    print(f"  labeled_anomalies.csv 줄 {n['rows']}, 채널 이름 {n['distinct_ids']} 가지, 두 번 나오는 이름 {n['duplicated_ids']}: {n['P-2_rows']}")
    for k, s in n["sets"].items():
        print(f"  {k}: 줄 {s['rows_all']} (점 {s['n_all']}), 쓴 줄 {s['rows_used']} (뺀 것 {s['dropped']}) -> 점 {s['n']} "
              f"(Anomaly Transformer 표 13 의 시험 {AT_TEST[k]}, 같음 {s['n'] == AT_TEST[k]})")
        print(f"     이상 점 {s['anom']}, AR {100 * s['AR']:.2f}%  (AT 표 13 {AT_AR[k]}, OmniAnomaly {100 * OMNI_AR[k]:.2f}% -> {round(OMNI_AR[k] * s['n'])} 점)")
        print(f"     구간 {s['nseg']}, 길이 가장 짧음 {s['min_len']} · 가운데 {s['median_len']} · 평균 {s['mean_len']:.1f} · 가장 김 {s['max_len']}")


def calc10_floor(ck):
    hr("셈 10. 실제 구간 길이로 센 점 보정 무작위 경보의 F1")
    for k, s in ck["nasa"]["sets"].items():
        print(f"  {k} (AR {100 * s['AR']:.2f}%)")
        for r, v in s["floor"].items():
            print(f"     r = {100 * float(r):.1f}%: F1 {v['F1']:.4f}  P {v['P']:.4f}  R {v['R']:.4f}  맞힌 구간 몫 {v['segments_hit']:.3f}")
        print(f"     같은 길이(평균 {s['mean_len']:.1f})로 둔 셈의 r = 1% F1: {s['floor_equal_len_r1']:.4f}")
        for m, v in AT_F1[k].items():
            q = AT_ALARM[k][m] / 100
            fl = 100 * floor_at(s["lens"], s["n"], q)
            print(f"     AT 표 1 {m:12s} {v:6.2f}  거꾸로 센 경보 몫 {100 * q:.2f}% 의 무작위 F1 {fl:6.2f}  차 {v - fl:+.2f}")


# ---------------------------------------------------------------- 그림
def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>']


def write(name, out):
    out.append("</svg>")
    (HERE / name).write_text("\n".join(out), encoding="utf-8")
    print("wrote", name)


def fig01(ck):
    ch = sorted(ck["nasa"]["channels"], key=lambda c: -c["max_frac"])
    W, H, x0, y0, w, h = 900, 430, 70, 60, 800, 300
    out = svg_open(W, H)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">NASA 82 채널: 가장 긴 이상 구간이 시험 자료에서 차지하는 몫</text>')
    out.append('<text x="20" y="42" fill="#555">내 셈 3. Telemanom 저장소의 labeled_anomalies.csv 로 셌다. 원문 2.3절: 「D-2 · M-1 · M-2 는 절반 넘게, 다른 열 남짓은 1/3 넘게」</text>')
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>')
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        y = y0 + h - v / 0.6 * h
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" stroke="#eee"/>')
        out.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    bw = w / len(ch)
    for i, c in enumerate(ch):
        y = y0 + h - c["max_frac"] / 0.6 * h
        col = "#c0392b" if c["id"] in ("D-2", "M-1", "M-2") else ("#2e86c1" if c["craft"] == "SMAP" else "#8e44ad")
        out.append(f'<rect x="{x0 + i * bw + 1:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" height="{y0 + h - y:.1f}" fill="{col}"/>')
    for v, lab in ((0.5, "1/2"), (1 / 3, "1/3")):
        y = y0 + h - v / 0.6 * h
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" stroke="#333" stroke-dasharray="5,4"/>')
        out.append(f'<text x="{x0 + w - 4}" y="{y - 4:.1f}" text-anchor="end">{lab}</text>')
    named = ck["nasa"]["named"]
    note = " · ".join(f'{k} {100 * named[k]["max_frac"]:.1f}%' for k in ("M-1", "M-2", "D-2"))
    out.append(f'<text x="{x0 + 60}" y="{y0 + 22}" fill="#c0392b">왼쪽 붉은 막대 셋: {note}</text>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 22}" text-anchor="middle">채널 82 개 (몫이 큰 순)</text>')
    ly = y0 + h + 48
    for i, (col, lab) in enumerate((("#2e86c1", "SMAP"), ("#8e44ad", "MSL"), ("#c0392b", "원문이 이름을 든 셋"))):
        out.append(f'<rect x="{x0 + i * 180}" y="{ly - 10}" width="12" height="12" fill="{col}"/>')
        out.append(f'<text x="{x0 + i * 180 + 18}" y="{ly}">{lab}</text>')
    write("fig01_nasa_longest_segment_share.svg", out)


def fig02(ck):
    W, H, x0, y0, w, h = 860, 470, 80, 60, 520, 330
    out = svg_open(W, H)
    rs = [0.001, 0.005, 0.01, 0.02, 0.05]
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">점 보정 아래 무작위 경보의 F1, SMAP · MSL 의 실제 구간 길이로</text>')
    out.append('<text x="20" y="42" fill="#555">내 셈 10. 원문 자료가 아니다. 점 = Anomaly Transformer 표 1 의 Ours (그 편의 r = 1%)</text>')
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>')
    lo, hi = 0.5, 1.0

    def Y(v):
        return y0 + h - (v - lo) / (hi - lo) * h

    def X(i):
        return x0 + 30 + i * (w - 60) / (len(rs) - 1)
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        out.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0 + w}" y2="{Y(v):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for i, r in enumerate(rs):
        out.append(f'<text x="{X(i):.1f}" y="{y0 + h + 18}" text-anchor="middle">{100 * r:g}%</text>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 38}" text-anchor="middle">경보 몫 r (시험 정상 점 가운데 경보가 난 몫)</text>')
    out.append(f'<text x="{x0 - 50}" y="{y0 + h / 2}" transform="rotate(-90 {x0 - 50} {y0 + h / 2})" text-anchor="middle">점 보정 F1</text>')
    cols = {"SMAP": "#2e86c1", "MSL": "#8e44ad"}
    for k, s in ck["nasa"]["sets"].items():
        pts = [(X(i), Y(s["floor"][str(r)]["F1"])) for i, r in enumerate(rs)]
        out.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (cols[k], " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)))
        for (a, b), r in zip(pts, rs):
            out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{cols[k]}"/>')
            if not (k == "SMAP" and r == 0.01):  # 이 자리는 AT 점과 겹쳐 범례에 적는다
                out.append(f'<text x="{a:.1f}" y="{b + 16:.1f}" text-anchor="middle" font-size="10" fill="{cols[k]}">{s["floor"][str(r)]["F1"]:.3f}</text>')
        ours = AT_F1[k]["Ours"] / 100
        out.append(f'<rect x="{X(2) - 5:.1f}" y="{Y(ours) - 5:.1f}" width="10" height="10" fill="none" stroke="{cols[k]}" stroke-width="2"/>')
        out.append(f'<text x="{X(2) - 10:.1f}" y="{Y(ours) + 4:.1f}" text-anchor="end" font-size="10" fill="{cols[k]}">AT {AT_F1[k]["Ours"]:.2f}</text>')
    lx = x0 + w + 20
    for i, k in enumerate(("SMAP", "MSL")):
        s = ck["nasa"]["sets"][k]
        y = y0 + 20 + i * 80
        out.append(f'<line x1="{lx}" y1="{y}" x2="{lx + 24}" y2="{y}" stroke="{cols[k]}" stroke-width="2"/>')
        out.append(f'<text x="{lx + 30}" y="{y + 4}">{k} 무작위 경보</text>')
        out.append(f'<text x="{lx + 30}" y="{y + 22}" fill="#555" font-size="11">구간 {s["nseg"]}, 길이 가운데 {s["median_len"]} · 평균 {s["mean_len"]:.0f}</text>')
        out.append(f'<text x="{lx + 30}" y="{y + 38}" fill="#555" font-size="11">AR {100 * s["AR"]:.2f}%, 시험 {s["n"]:,} 점</text>')
        out.append(f'<text x="{lx + 30}" y="{y + 54}" fill="#555" font-size="11">r = 1% 의 무작위 F1 {s["floor"]["0.01"]["F1"]:.3f}</text>')
    out.append(f'<rect x="{lx}" y="{y0 + 190}" width="10" height="10" fill="none" stroke="#333" stroke-width="2"/>')
    out.append(f'<text x="{lx + 30}" y="{y0 + 200}">AT 표 1 Ours (r = 1%)</text>')
    write("fig02_random_floor_real_lengths.svg", out)


def fig03(fig):
    W, H, x0, y0, w, h = 760, 380, 70, 60, 640, 250
    out = svg_open(W, H)
    out.append('<text x="20" y="24" font-size="14" font-weight="bold">원문 그림 10 을 벡터 좌표로 읽은 값: 야후 A1 의 가장 오른쪽 이상 라벨 위치</text>')
    out.append('<text x="20" y="42" fill="#555">내 셈 2. 칸 16 개(폭 6.25%), 막대 합 64. 점선 = 위치가 고르게 퍼졌을 때의 칸마다 수 4.0</text>')
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>')
    nb = fig["nbins"]
    tot = sum(round(b["count"]) for b in fig["bars"])
    for v in (0, 5, 10, 15, 20, 25, 30, 35):
        y = y0 + h - v / 35 * h
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" stroke="#eee"/>')
        out.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">{v}</text>')
    bw = w / nb
    for b in fig["bars"]:
        c = round(b["count"])
        y = y0 + h - b["count"] / 35 * h
        out.append(f'<rect x="{x0 + b["bin"] * bw + 1:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" height="{y0 + h - y:.1f}" fill="#5dade2"/>')
        out.append(f'<text x="{x0 + b["bin"] * bw + bw / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle">{c}</text>')
    ye = y0 + h - (tot / nb) / 35 * h
    out.append(f'<line x1="{x0}" y1="{ye:.1f}" x2="{x0 + w}" y2="{ye:.1f}" stroke="#c0392b" stroke-dasharray="5,4"/>')
    for i in range(0, nb + 1, 4):
        out.append(f'<text x="{x0 + i * bw:.1f}" y="{y0 + h + 18}" text-anchor="middle">{100 * i / nb:g}%</text>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 40}" text-anchor="middle">가장 오른쪽 이상 라벨의 자리 / 계열 길이</text>')
    write("fig03_fig10_rightmost_label_read.svg", out)


def main():
    fig = load("figures_wu_keogh.json", "read_figures.py")
    ck = load("checks_wu_keogh.json", "check_public_labels.py")
    calc1_table1()
    calc2_fig10(fig)
    calc3_density(ck)
    calc4_g1(ck)
    calc5_right_end(ck)
    calc6_smd311(ck)
    calc7_smd25(ck)
    calc8_nab(ck)
    calc9_sets(ck)
    calc10_floor(ck)
    print()
    fig01(ck)
    fig02(ck)
    fig03(fig)


if __name__ == "__main__":
    main()
