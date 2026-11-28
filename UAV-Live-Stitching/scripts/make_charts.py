#!/usr/bin/env python3
"""Generate performance charts (PNG) from results/benchmark.csv.

Uses only pandas + Pillow (no matplotlib) so it runs on the bundled Python.
"""
import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
CSV = os.path.join(RESULTS, "benchmark.csv")


def load_font(size):
    for path in (r"C:\Windows\Fonts\arial.ttf",
                 r"C:\Windows\Fonts\segoeui.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_bars(title, xlabels, series, ylabel, filename, ymax=None):
    """series: dict name -> list of values (one per xlabel)."""
    n = len(xlabels)
    ns = len(series)
    W, H = 980, 560
    ml, mr, mt, mb = 90, 30, 90, 70          # margins
    plot_w = W - ml - mr
    plot_h = H - mt - mb
    baseline = mt + plot_h                    # y of the x-axis (bar bottoms)

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = load_font(22)
    f_axis = load_font(15)
    f_small = load_font(13)

    d.text((ml, 24), title, fill="black", font=f_title)

    if ymax is None:
        allv = [v for vals in series.values() for v in vals]
        ymax = max(allv) * 1.15
    if ymax <= 0:
        ymax = 1

    # grid + y labels
    for g in range(6):
        frac = g / 5.0
        y = baseline - plot_h * frac
        val = ymax * frac
        d.line([(ml, y), (W - mr, y)], fill=(225, 225, 225), width=1)
        d.text((ml - 52, y - 8), f"{val:.1f}", fill="black", font=f_axis)
    d.text((ml - 70, mt - 34), ylabel, fill="black", font=f_axis)

    group_w = plot_w / n
    bar_w = group_w * 0.8 / ns
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#FFC000", "#5B9BD5", "#A5A5A5"]

    for xi, xl in enumerate(xlabels):
        for si, (name, vals) in enumerate(series.items()):
            v = vals[xi]
            x0 = ml + xi * group_w + group_w * 0.1 + si * bar_w
            x1 = x0 + bar_w
            ytop = baseline - (v / ymax) * plot_h
            if ytop < mt:
                ytop = mt
            color = colors[si % len(colors)]
            d.rectangle([x0, ytop, x1, baseline], fill=color)
            d.text((x0 + 2, max(ytop - 16, mt - 16)), f"{v:.1f}",
                   fill=color, font=f_small)
        cx = ml + xi * group_w + group_w / 2
        d.text((cx - 14, baseline + 10), str(xl), fill="black", font=f_axis)

    # legend
    lx = ml
    for si, name in enumerate(series.keys()):
        color = colors[si % len(colors)]
        d.rectangle([lx, H - 34, lx + 16, H - 18], fill=color)
        d.text((lx + 20, H - 38), name, fill="black", font=f_axis)
        lx += 30 + d.textlength(name, font=f_axis)

    img.save(filename)
    print("wrote", filename)


def main():
    # Columns (benchmark_gemm): version,M,N,K,threads,median_ms,min_ms,max_ms,
    # gflops,speedup_vs_v0,thread_speedup,efficiency_pct,max_abs_diff_vs_v0
    df = pd.read_csv(CSV)
    sizes = sorted(df[df["version"] == "V0"]["M"].unique())
    v3 = df[df["version"] == "V3"]
    max_t = int(v3["threads"].max()) if len(v3) else 0

    def row(size, ver, threads=None):
        m = (df["M"] == size) & (df["version"] == ver)
        if threads is not None:
            m &= (df["threads"] == threads)
        r = df[m]
        return r.iloc[0] if len(r) else None

    def speedup(size, ver, threads=None):
        r = row(size, ver, threads)
        return float(r["speedup_vs_v0"]) if r is not None else 0.0

    series1 = {
        "V1 (i-k-j)": [speedup(s, "V1") for s in sizes],
        "V2 (+AVX2)": [speedup(s, "V2") for s in sizes],
        f"V3 (+OpenMP {max_t}t)": [speedup(s, "V3", max_t) for s in sizes],
    }
    draw_bars("GEMM speedup vs V0 (K=128, median of 20)",
              [str(s) for s in sizes], series1, "speedup (x)",
              os.path.join(RESULTS, "chart_speedup.png"))

    # Contribution of each single step (one technique per step).
    def step(size, a, b, tb=None):
        ra, rb = row(size, a), row(size, b, tb)
        if ra is None or rb is None:
            return 0.0
        return float(ra["median_ms"]) / float(rb["median_ms"])

    series_steps = {
        "V0->V1 (loop order)": [step(s, "V0", "V1") for s in sizes],
        "V1->V2 (AVX2)": [step(s, "V1", "V2") for s in sizes],
        f"V2->V3 (OpenMP {max_t}t)": [step(s, "V2", "V3", max_t) for s in sizes],
    }
    draw_bars("Per-step speedup (each step changes one technique)",
              [str(s) for s in sizes], series_steps, "speedup (x)",
              os.path.join(RESULTS, "chart_steps.png"))

    # Thread scaling: S_thread = T(V3,1t)/T(V3,Pt), E = S_thread/P.
    for size in (500, sizes[-1]):
        t = v3[v3["M"] == size].sort_values("threads")
        if t.empty:
            continue
        threads = list(t["threads"])
        series2 = {
            "speedup vs V3@1t": list(t["thread_speedup"]),
            "parallel efficiency (%)": list(t["efficiency_pct"]),
        }
        draw_bars(f"V3 thread scaling (M=N={size}, K=128)",
                  [f"{x}t" for x in threads], series2, "value",
                  os.path.join(RESULTS, f"chart_threads_{size}.png"), ymax=120)


if __name__ == "__main__":
    main()
