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
    df = pd.read_csv(CSV)
    sizes = [64, 128, 256, 500]

    def speedup(size, ver, threads=None):
        m = (df["M"] == size) & (df["version"] == ver)
        if threads is not None:
            m &= (df["threads"] == threads)
        r = df[m]
        return float(r.iloc[0]["speedup"]) if len(r) else 0.0

    series1 = {
        "V1 (i-k-j)": [speedup(s, "V1") for s in sizes],
        "V2 (AVX2)": [speedup(s, "V2") for s in sizes],
        "V3 (AVX2+OMP 8t)": [speedup(s, "V3", 8) for s in sizes],
    }
    draw_bars("GEMM speedup vs V0 baseline (K=128, 20 reps, median)",
              [str(s) for s in sizes], series1, "speedup (x)",
              os.path.join(RESULTS, "chart_speedup.png"))

    v3 = df[(df["M"] == 500) & (df["version"] == "V3")].sort_values("threads")
    threads = list(v3["threads"])
    med = list(v3["median_ms"])
    base = med[0] if med else 1.0
    scaling = [base / m for m in med]
    eff = [100.0 * scaling[i] / threads[i] for i in range(len(threads))]

    series2 = {
        "speedup vs V3@1t": scaling,
        "parallel efficiency (%)": eff,
    }
    draw_bars("V3 thread scaling (M=N=500, K=128)",
              [str(t) + "t" for t in threads], series2, "value",
              os.path.join(RESULTS, "chart_threads.png"), ymax=120)


if __name__ == "__main__":
    main()
