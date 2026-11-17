"""Turn benchmark CSVs into the tables and graphs for the report.

    python analysis/plot_results.py            (reads results/strong.csv and results/weak.csv)

Outputs in results/: summary.md, time.png, speedup.png, efficiency.png, weak_scaling.png
Needs numpy and matplotlib (pip install numpy matplotlib).
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def load(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def group(rows, key):
    """(images, config) -> list of values of `key` over the measured runs."""
    g = defaultdict(list)
    for r in rows:
        g[(int(r["images"]), r["config"])].append(float(r[key]))
    return g


def mean_sd(v):
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)  # sample std dev


def karp_flatt(speedup, p):
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p)."""
    return (1 / speedup - 1 / p) / (1 - 1 / p) if p > 1 else float("nan")


def amdahl(p, f):
    return 1 / (f + (1 - f) / p)


def gustafson(p, f):
    return p - f * (p - 1)


def strong(rows, out):
    proc, total = group(rows, "proc_time"), group(rows, "total_time")
    batches = sorted({k[0] for k in proc})
    configs = [c for c in ["serial", "1", "2", "4"] if any((b, c) in proc for b in batches)]
    threads = [int(c) for c in configs if c != "serial"]

    out.append("## Strong scaling (fixed batch)\n")
    out.append("| Images | Mode | Proc. time mean (s) | SD | Total time mean (s) | SD | Speedup | Efficiency | Speedup incl. I/O | Karp-Flatt e |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    fractions = []
    sp, ef = {}, {}
    for b in batches:
        ts, _ = mean_sd(proc[(b, "serial")]) if (b, "serial") in proc else (None, None)
        tts, _ = mean_sd(total[(b, "serial")]) if (b, "serial") in total else (None, None)
        for c in configs:
            if (b, c) not in proc:
                continue
            m, s = mean_sd(proc[(b, c)])
            mt, st = mean_sd(total[(b, c)])
            p = 1 if c == "serial" else int(c)
            S = ts / m if ts else float("nan")
            E = S / p
            St = tts / mt if tts else float("nan")
            e = karp_flatt(S, p)
            if c != "serial" and p > 1 and b == batches[-1] and not np.isnan(e):
                fractions.append(e)  # estimate f from the largest (least noisy) batch
            if c != "serial":
                sp[(b, p)], ef[(b, p)] = S, E
            label = "Serial" if c == "serial" else f"OpenMP {c}T"
            out.append(f"| {b} | {label} | {m:.3f} | {s:.3f} | {mt:.3f} | {st:.3f} | {S:.2f} | {E:.2f} | {St:.2f} | {'' if np.isnan(e) else f'{e:.3f}'} |")
    f = float(np.mean(fractions)) if fractions else 0.0
    out.append(f"\nEstimated serial fraction f (mean Karp-Flatt, {batches[-1]}-image batch) = **{f:.3f}**. "
               f"Amdahl limit 1/f = {1 / f:.1f}x." if f > 0 else "")
    out.append("OpenMP with 1 thread vs serial shows the pure runtime overhead (fork/join, barriers).\n")

    # time
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(configs)
    for i, c in enumerate(configs):
        ms = [mean_sd(proc[(b, c)]) if (b, c) in proc else (0, 0) for b in batches]
        ax.bar(np.arange(len(batches)) + i * w, [m for m, _ in ms], w, yerr=[s for _, s in ms],
               capsize=3, label="Serial" if c == "serial" else f"OpenMP {c}T")
    ax.set_xticks(np.arange(len(batches)) + w * (len(configs) - 1) / 2, [f"{b} images" for b in batches])
    ax.set_ylabel("Processing time (s)")
    ax.set_title("Mean processing time (error bars = sample SD)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(RES, "time.png"), dpi=150); plt.close(fig)

    # speedup + efficiency
    ps = np.array(sorted(set(threads)))
    for name, data, ideal, ylabel in [("speedup", sp, ps, "Speedup (T_serial / T_parallel)"),
                                      ("efficiency", ef, np.ones_like(ps), "Efficiency (speedup / threads)")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ps, ideal, "k--", label="Ideal")
        if name == "speedup" and f > 0:
            ax.plot(ps, [amdahl(p, f) for p in ps], "k:", label=f"Amdahl, f={f:.3f}")
        for b in batches:
            ax.plot(ps, [data.get((b, p), np.nan) for p in ps], "o-", label=f"{b} images")
        ax.set_xticks(ps); ax.set_xlabel("OpenMP threads"); ax.set_ylabel(ylabel); ax.legend()
        ax.set_title(f"Strong scaling: {name}")
        fig.tight_layout(); fig.savefig(os.path.join(RES, f"{name}.png"), dpi=150); plt.close(fig)
    return f


def weak(rows, out, f):
    if not rows:
        return
    by_t = defaultdict(list)
    meta = {}
    for r in rows:
        p = int(r["threads"])
        by_t[p].append(float(r["proc_time"]))
        meta[p] = (int(r["images"]), float(r["megapixels"]))
    ps = sorted(by_t)
    t1 = np.mean(by_t[ps[0]])
    out.append("## Weak scaling (work grows with threads)\n")
    out.append("| Threads | Images | Megapixels | MP per thread | Proc. time mean (s) | SD | Weak efficiency T1/Tp | Scaled speedup | Gustafson prediction |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    scaled = []
    for p in ps:
        m, s = mean_sd(by_t[p])
        imgs, mp = meta[p]
        # scaled speedup: p times the work in (Tp / T1) of the time
        ss = p * (mp / meta[ps[0]][1] / p) * t1 / m if m else float("nan")
        scaled.append(ss)
        out.append(f"| {p} | {imgs} | {mp:.1f} | {mp / p:.1f} | {m:.3f} | {s:.3f} | {t1 / m:.2f} | {ss:.2f} | {gustafson(p, f):.2f} |")
    out.append("")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ps, ps, "k--", label="Ideal")
    ax.plot(ps, [gustafson(p, f) for p in ps], "k:", label=f"Gustafson, f={f:.3f}")
    ax.plot(ps, scaled, "o-", label="Measured scaled speedup")
    ax.set_xticks(ps); ax.set_xlabel("OpenMP threads"); ax.set_ylabel("Scaled speedup"); ax.legend()
    ax.set_title("Weak scaling (≈ equal pixels per thread)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "weak_scaling.png"), dpi=150); plt.close(fig)


def main():
    out = ["# Benchmark summary\n"]
    s_rows, w_rows = load("strong.csv"), load("weak.csv")
    if not s_rows and not w_rows:
        print("No results yet: run scripts/run_benchmarks.sh first.")
        return
    bad = sum(int(r["mismatched_images"]) for r in s_rows + w_rows)
    out.append(f"Images whose output differed from the serial reference: **{bad}**\n")
    f = strong(s_rows, out) if s_rows else 0.0
    weak(w_rows, out, f)
    with open(os.path.join(RES, "summary.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))
    print("\nGraphs written to", os.path.abspath(RES))


if __name__ == "__main__":
    main()
