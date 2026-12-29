"""Draw the report figures (PNG) from the CSV files written by `pscan bench`."""
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "figures"

W, H = 1400, 950
INK, GRID = (20, 20, 20), (215, 215, 215)
COLOURS = [(0, 114, 178), (213, 94, 0), (0, 158, 115), (204, 121, 167),
           (230, 159, 0), (86, 180, 233), (0, 0, 0)]


def font(size):
    for name in ("times.ttf", "DejaVuSerif.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


F_AXIS, F_TICK = font(38), font(32)


def read_csv(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def canvas():
    img = Image.new("RGB", (W, H), "white")
    return img, ImageDraw.Draw(img)


def y_label(img, text):
    box = F_AXIS.getbbox(text)
    tmp = Image.new("RGB", (box[2] + 10, box[3] + 10), "white")
    ImageDraw.Draw(tmp).text((5, 0), text, font=F_AXIS, fill=INK)
    tmp = tmp.rotate(90, expand=True)
    img.paste(tmp, (8, (H - tmp.height) // 2 - 40))


def line_chart(path, xs, series, x_name, y_name, x_ticks, log_y=True):
    """series: list of (label, values). x values are plotted on a log2 axis."""
    img, d = canvas()
    left, right, top, bottom = 160, W - 40, 190, H - 120
    values = [v for _, vs in series for v in vs]
    if log_y:
        lo, hi = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
        ty = lambda v: bottom - (math.log10(v) - lo) / (hi - lo) * (bottom - top)
        y_ticks = [10 ** e for e in range(lo, hi + 1)]
    else:
        hi = max(values) * 1.1
        ty = lambda v: bottom - v / hi * (bottom - top)
        y_ticks = [hi * i / 5 for i in range(6)]
    x0, x1 = math.log2(xs[0]), math.log2(xs[-1])
    tx = lambda x: left + (math.log2(x) - x0) / (x1 - x0) * (right - left)

    for v in y_ticks:
        d.line([(left, ty(v)), (right, ty(v))], fill=GRID, width=2)
        d.text((left - 12, ty(v)), f"{v:g}" if log_y else f"{v:.1f}", font=F_TICK, fill=INK, anchor="rm")
    for x, label in x_ticks:
        d.line([(tx(x), bottom), (tx(x), bottom + 10)], fill=INK, width=2)
        d.text((tx(x), bottom + 18), label, font=F_TICK, fill=INK, anchor="ma")
    d.rectangle([left, top, right, bottom], outline=INK, width=2)

    for i, (label, vs) in enumerate(series):
        colour = COLOURS[i % len(COLOURS)]
        pts = [(tx(x), ty(v)) for x, v in zip(xs, vs)]
        d.line(pts, fill=colour, width=5)
        for px, py in pts:
            d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=colour)
        lx, ly = left + (i % 4) * 300, 40 + (i // 4) * 60
        d.line([(lx, ly), (lx + 60, ly)], fill=colour, width=8)
        d.text((lx + 74, ly), label, font=F_TICK, fill=INK, anchor="lm")

    d.text(((left + right) / 2, H - 40), x_name, font=F_AXIS, fill=INK, anchor="mm")
    y_label(img, y_name)
    img.save(path)


def bar_chart(path, groups, series, x_name, y_name):
    img, d = canvas()
    left, right, top, bottom = 160, W - 40, 130, H - 120
    hi = max(v for _, vs in series for v in vs) * 1.12
    ty = lambda v: bottom - v / hi * (bottom - top)
    for i in range(6):
        v = hi * i / 5
        d.line([(left, ty(v)), (right, ty(v))], fill=GRID, width=2)
        d.text((left - 12, ty(v)), f"{v:.1f}", font=F_TICK, fill=INK, anchor="rm")
    slot = (right - left) / len(groups)
    bar = slot * 0.75 / len(series)
    for g, name in enumerate(groups):
        x = left + g * slot + slot * 0.125
        for s, (_, vs) in enumerate(series):
            d.rectangle([x + s * bar, ty(vs[g]), x + (s + 1) * bar - 4, bottom], fill=COLOURS[s])
        d.text((left + g * slot + slot / 2, bottom + 18), name, font=F_TICK, fill=INK, anchor="ma")
    d.rectangle([left, top, right, bottom], outline=INK, width=2)
    for s, (label, _) in enumerate(series):
        lx = left + s * 300
        d.rectangle([lx, 40, lx + 50, 70], fill=COLOURS[s])
        d.text((lx + 64, 55), label, font=F_TICK, fill=INK, anchor="lm")
    d.text(((left + right) / 2, H - 40), x_name, font=F_AXIS, fill=INK, anchor="mm")
    y_label(img, y_name)
    img.save(path)


def tree_diagram(path):
    """Up-sweep and down-sweep of the 8-element example."""
    data = [3, 1, 7, 0, 4, 1, 6, 3]
    rows = [("input", list(data), [])]
    t = list(data)
    for s in (1, 2, 4):
        arrows = []
        for r in range(2 * s - 1, 8, 2 * s):
            arrows.append((r - s, r))
            t[r] += t[r - s]
        rows.append((f"up s={s}", list(t), arrows))
    t[7] = 0
    rows.append(("root=0", list(t), []))
    for s in (4, 2, 1):
        arrows = []
        for r in range(2 * s - 1, 8, 2 * s):
            left = t[r - s]
            t[r - s], t[r] = t[r], t[r] + left
            arrows += [(r, r - s), (r - s, r)]
        rows.append((f"down s={s}", list(t), arrows))

    img, d = canvas()
    cell_w, cell_h, step, x0, y0 = 130, 56, 116, 280, 30
    cx = lambda i: x0 + i * cell_w + cell_w // 2
    for k, (label, values, arrows) in enumerate(rows):
        y = y0 + k * step
        d.text((x0 - 30, y + cell_h // 2), label, font=F_TICK, fill=INK, anchor="rm")
        for src, dst in arrows:
            d.line([(cx(src), y - step + cell_h), (cx(dst), y)], fill=COLOURS[0], width=3)
            d.ellipse([cx(dst) - 6, y - 6, cx(dst) + 6, y + 6], fill=COLOURS[0])
        for i, v in enumerate(values):
            d.rectangle([x0 + i * cell_w + 8, y, x0 + (i + 1) * cell_w - 8, y + cell_h],
                        outline=INK, width=2, fill=(244, 244, 244))
            d.text((cx(i), y + cell_h // 2), str(v), font=F_TICK, fill=INK, anchor="mm")
    img.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tree_diagram(OUT / "blelloch_tree.png")

    rows = read_csv("scan_benchmark.csv")
    ns = [int(r["n"]) for r in rows]
    names = [("cpu", "CPU sequential"), ("hillis_steele", "Hillis-Steele"),
             ("blelloch_global", "Blelloch global"), ("linear", "Block, linear"),
             ("padded", "Block, padded"), ("skewed", "Block, skewed"), ("thrust", "Thrust")]
    ticks = [(n, f"2^{int(math.log2(n))}") for n in ns]
    line_chart(OUT / "scan_time.png", ns, [(lbl, [float(r[k]) for r in rows]) for k, lbl in names],
               "Number of elements", "Time (ms, log scale)", ticks)
    line_chart(OUT / "throughput.png", ns,
               [(lbl, [int(r["n"]) / float(r[k]) / 1e6 for r in rows]) for k, lbl in names],
               "Number of elements", "Throughput (G elements/s)", ticks, log_y=False)

    rows = read_csv("bank_stress.csv")
    bar_chart(OUT / "bank_stress.png", [r["block"] for r in rows],
              [(k.capitalize(), [float(r[k]) for r in rows]) for k in ("linear", "padded", "skewed")],
              "Block size (elements)", "Time (ms)")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
