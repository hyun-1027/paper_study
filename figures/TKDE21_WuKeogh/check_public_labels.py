"""Wu · Keogh (IEEE TKDE 2021) 노트의 셈 3 ~ 10: 원문의 말을 공개 라벨 파일로 맞춰 본다.

표준 라이브러리만 쓴다.
    python check_public_labels.py <받은 파일을 둘 폴더>
폴더에 파일이 없으면 아래 주소에서 받는다(모두 공개 저장소의 원본 파일이다). 받은 자료는 저장소에 넣지 않는다.
결과는 이 폴더의 checks_wu_keogh.json 에 쓴다. make_figures.py 가 그 파일을 읽는다.

가정:
- MATLAB 의 한 줄 코드를 파이썬으로 옮겼다. diff(x) 의 i 째 값은 x(i+1) - x(i) 이고 경보는 뒤 점(i+1)에 둔다.
  movstd(x, k) 는 MATLAB 문서대로 k 가 짝수면 [i - k/2, i + k/2 - 1], 홀수면 [i - (k-1)/2, i + (k-1)/2] 창,
  양 끝은 창을 자르고, 표본 표준편차(N - 1)다.
- 「열 19」 는 MATLAB 의 1 부터 세는 번호로 읽어 파이썬 번호 18 이다.
- 무작위 경보의 F1 은 점마다 확률 r 로 독립 경보를 낸다고 두고 기댓값의 비로 센다(구간 길이 l 이 맞음이 될 확률 1 - (1 - r)^l).
"""
import ast
import csv
import json
import math
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

SRC = {
    "labeled_anomalies.csv": "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv",
    "smd_test_3-11.txt": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test/machine-3-11.txt",
    "smd_label_3-11.txt": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test_label/machine-3-11.txt",
    "smd_label_2-5.txt": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test_label/machine-2-5.txt",
    "nab_aisd.csv": "https://raw.githubusercontent.com/numenta/NAB/master/data/artificialWithAnomaly/art_increase_spike_density.csv",
    "nab_windows.json": "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json",
    "nab_labels.json": "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_labels.json",
}


def fetch(d):
    d.mkdir(parents=True, exist_ok=True)
    for name, url in SRC.items():
        p = d / name
        if not p.exists():
            urllib.request.urlretrieve(url, p)


def segments(lab):
    out, s = [], None
    for i, v in enumerate(lab):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(lab) - 1))
    return out


def movstd(x, k):
    n = len(x)
    lo = k // 2
    hi = k // 2 - 1 if k % 2 == 0 else k // 2
    out = []
    for i in range(n):
        w = x[max(0, i - lo):min(n, i + hi + 1)]
        mu = sum(w) / len(w)
        out.append(math.sqrt(sum((v - mu) ** 2 for v in w) / (len(w) - 1)) if len(w) > 1 else 0.0)
    return out


def random_floor(lens, n, r):
    """점 보정 아래 점마다 확률 r 의 무작위 경보: 기댓값의 비로 센 P · R · F1 과 맞힌 구간 몫."""
    a = sum(lens)
    tp = sum(l * (1 - (1 - r) ** l) for l in lens)
    fp = r * (n - a)
    p = tp / (tp + fp)
    rec = tp / a
    return {"F1": 2 * p * rec / (p + rec), "P": p, "R": rec,
            "segments_hit": sum(1 - (1 - r) ** l for l in lens) / len(lens)}


def nasa(d):
    rows = list(csv.DictReader(open(d / "labeled_anomalies.csv", encoding="utf-8")))
    ids = [r["chan_id"] for r in rows]
    out = {"rows": len(rows), "distinct_ids": len(set(ids)),
           "duplicated_ids": sorted({c for c in ids if ids.count(c) > 1})}
    out["P-2_rows"] = [(r["anomaly_sequences"], int(r["num_values"])) for r in rows if r["chan_id"] == "P-2"]
    per = []
    for r in rows:
        segs = ast.literal_eval(r["anomaly_sequences"])
        n = int(r["num_values"])
        lens = [b - a + 1 for a, b in segs]
        per.append({"id": r["chan_id"], "craft": r["spacecraft"], "n": n, "nseg": len(segs),
                    "max_seg": max(lens), "max_frac": max(lens) / n,
                    "anom_frac": sum(lens) / n, "right_end_frac": max(b for a, b in segs) / n,
                    "segs": segs})
    out["channels"] = per
    out["ge_half"] = [c["id"] for c in per if c["max_frac"] > 0.5]
    out["ge_third"] = [c["id"] for c in per if c["max_frac"] >= 1 / 3]
    out["named"] = {c["id"]: {k: c[k] for k in ("craft", "n", "max_seg", "max_frac", "segs")}
                    for c in per if c["id"] in ("D-2", "M-1", "M-2", "G-1")}
    ends = sorted(c["right_end_frac"] for c in per)
    out["right_end"] = {"n": len(ends), "ge_0.9": sum(e >= 0.9 for e in ends),
                        "ge_0.99": sum(e >= 0.99 for e in ends), "median": ends[len(ends) // 2]}
    sets = {}
    for craft, drop in (("SMAP", ("P-2",)), ("MSL", ())):
        sel = [c for c in per if c["craft"] == craft and c["id"] not in drop]
        allc = [c for c in per if c["craft"] == craft]
        lens = [b - a + 1 for c in sel for a, b in c["segs"]]
        n = sum(c["n"] for c in sel)
        a = sum(lens)
        floors = {str(r): random_floor(lens, n, r) for r in (0.001, 0.005, 0.01, 0.02, 0.05)}
        mean_l = a / len(lens)
        h = 1 - (1 - 0.01) ** mean_l
        p_eq = h * a / (h * a + 0.01 * (n - a))
        sets[craft] = {"rows_all": len(allc), "n_all": sum(c["n"] for c in allc),
                       "rows_used": len(sel), "dropped": list(drop), "n": n, "anom": a,
                       "AR": a / n, "nseg": len(lens), "mean_len": mean_l,
                       "median_len": sorted(lens)[len(lens) // 2], "min_len": min(lens), "max_len": max(lens),
                       "lens": sorted(lens), "floor": floors,
                       "floor_equal_len_r1": 2 * p_eq * h / (p_eq + h)}
    out["sets"] = sets
    return out


def smd(d):
    x = [float(l.split(",")[18]) for l in open(d / "smd_test_3-11.txt")]
    ncol = len(open(d / "smd_test_3-11.txt").readline().split(","))
    y = [int(l.strip()) for l in open(d / "smd_label_3-11.txt")]
    segs = segments(y)
    dx = [x[i + 1] - x[i] for i in range(len(x) - 1)]
    rules = {
        "diff(M19) > 0.1": [0] + [1 if v > 0.1 else 0 for v in dx],
        "movstd(M19,10) > 0.1": [1 if v > 0.1 else 0 for v in movstd(x, 10)],
        "M19 < 0.01": [1 if v < 0.01 else 0 for v in x],
    }
    res = {}
    for name, a in rules.items():
        hit = [any(a[i] for i in range(s, e + 1)) for s, e in segs]
        tp_pa = sum(e - s + 1 for (s, e), h in zip(segs, hit) if h)
        fp = sum(1 for i, v in enumerate(a) if v and not y[i])
        p = tp_pa / (tp_pa + fp) if tp_pa + fp else 0.0
        r = tp_pa / sum(y)
        res[name] = {"alarms": sum(a), "outside": fp, "segments_hit": sum(hit),
                     "missed": [list(s) for s, h in zip(segs, hit) if not h],
                     "pa_P": p, "pa_R": r, "pa_F1": 2 * p * r / (p + r) if p + r else 0.0}
    y2 = [int(l.strip()) for l in open(d / "smd_label_2-5.txt")]
    s2 = segments(y2)
    return {"3-11": {"n": len(x), "dims": ncol, "anom": sum(y),
                     "segments": [[s, e, e - s + 1] for s, e in segs], "rules": res},
            "2-5": {"n": len(y2), "nseg": len(s2), "anom": sum(y2), "first": s2[0][0], "last": s2[-1][1],
                    "span_frac": (s2[-1][1] - s2[0][0] + 1) / len(y2),
                    "seg_lens": [e - s + 1 for s, e in s2]}}


def nab(d):
    rows = list(csv.DictReader(open(d / "nab_aisd.csv", encoding="utf-8")))
    v = [float(r["value"]) for r in rows]
    t = [r["timestamp"] for r in rows]
    win = json.load(open(d / "nab_windows.json", encoding="utf-8"))
    lab = json.load(open(d / "nab_labels.json", encoding="utf-8"))
    key = "artificialWithAnomaly/art_increase_spike_density.csv"
    ms = movstd(v, 5)
    al = [i for i, s in enumerate(ms) if s > 10]
    inside = [i for i in al if any(a <= t[i] <= b for a, b in win[key])]
    taxi = "realKnownCause/nyc_taxi.csv"
    return {"aisd": {"n": len(v), "window": win[key], "label": lab[key], "alarms": len(al),
                     "inside_window": len(inside), "outside_at": [t[i] for i in al if i not in inside]},
            "nyc_taxi_labels": lab[taxi]}


def main():
    d = Path(sys.argv[1]).resolve()
    fetch(d)
    out = {"nasa": nasa(d), "smd": smd(d), "nab": nab(d)}
    for c in out["nasa"]["channels"]:
        del c["segs"]
    (HERE / "checks_wu_keogh.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", HERE / "checks_wu_keogh.json")


if __name__ == "__main__":
    main()
