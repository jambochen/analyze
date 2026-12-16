import base64
import csv
import re
import subprocess
from pathlib import Path

folder = Path(__file__).resolve().parent
tables = folder.parents[1] / "outputs/tables"


def read(name):
    with (tables / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


speeds = ("Bullet", "Blitz", "Classical")
samples = [r for r in read("temporal_prediction_sample") if r["game"] == "Lichess" and r["segment"] == "test"]
comparison = read("baseline_report_comparison")
cells = {}
cells["sample"] = "".join(
    f"<tr><td>{label}</td>"
    + "".join(f'<td>{sum(int(r[key]) for r in samples if r["speed"] == speed):,}</td>' for speed in speeds)
    + "</tr>"
    for label, key in (("實際對局", "games"), ("玩家觀測", "n"))
)
cells["games"] = f'{sum(int(r["games"]) for r in samples):,}'
cells["records"] = f'{sum(int(r["n"]) for r in samples):,}'

# 顏色沿用 baseline.typ 的慣例：區間整段在 0 以下為改善，整段在 0 以上為變差，其餘不明確。
# 灰色只給圖形；表格文字的灰對比不足，不明確的列維持墨色。
def verdict(row):
    lo, hi = float(row["lo"]), float(row["hi"])
    return "#3d7a56" if hi < 0 else "#a13927" if lo > 0 else "#7d8279"


def contrast(model, reference):
    return [next(r for r in comparison if (r["speed"], r["model"], r["vs"]) == (s, model, reference)) for s in speeds]


recent = contrast("recent", "baseline")
cells["ts"] = "".join(
    f'<tr><td>{r["speed"]}</td><td style="color:{verdict(r).replace("#7d8279", "inherit")}">{float(r["diff"])*1000:+.3f}</td>'
    f'<td style="color:{verdict(r).replace("#7d8279", "inherit")}">[{float(r["lo"])*1000:+.3f}, {float(r["hi"])*1000:+.3f}]</td></tr>'
    for r in contrast("trueskill", "recent")
).replace("-", "−")

# 情境取老手、後段模型：與海報比較的近況模型同為 aliases.recent，基準同為共同估計。
scenarios = [
    r for r in read("likelihood_selection_scenarios")
    if r["game"] == "Lichess" and r["fold"] == "Oct-Dec" and r["group"] == "established" and r["model"] in ("baseline", "recent")
]
cases = (("loss", "win", "W lost, B won"), ("win", "loss", "W won, B lost"), ("loss", "loss", "Both lost"), ("win", "win", "Both won"))
marks = []
description = []
for i, speed in enumerate(speeds):
    x0 = 161 + 93 * i
    marks.append(
        f'<text x="{x0}" y="16" text-anchor="middle" font-weight="bold">{speed}</text>'
        f'<path d="M{x0},26 V138" stroke="#696e64" stroke-dasharray="3 3"/>'
        f'<path d="M{x0 - 33},138 H{x0 + 33}" stroke="#696e64"/>'
        f'<g text-anchor="middle" font-size="15"><text x="{x0 - 33}" y="157">−5</text><text x="{x0}" y="157">0</text><text x="{x0 + 33}" y="157">+5</text></g>'
    )
    for j, (previous, opponent, _) in enumerate(cases):
        pair = {r["model"]: float(r["expected_score"]) for r in scenarios if r["speed"] == speed and r["previous"] == previous and r["opponent_previous"] == opponent}
        change = 100 * (pair["recent"] - pair["baseline"])
        color = "#35658A" if change > 0 else "#B56832" if change < 0 else "#696E64"
        y = 41 + 27 * j
        marks.append(f'<rect x="{min(x0, x0 + 6.6 * change):.2f}" y="{y - 8}" width="{abs(6.6 * change):.2f}" height="16" fill="{color}"/>')
        precision = 3 if 0 < abs(change) < 0.005 else 2 if abs(change) < 1 else 1
        label = f"{change:+.{precision}f}"
        label_x = x0 + (24 if change < 0 else -24)
        if abs(6.6 * change) < 1:
            label_x = x0 - 30
            marks.append(f'<circle cx="{x0 + 6.6 * change:.2f}" cy="{y}" r="2.5" fill="{color}"/>')
        marks.append(f'<text x="{label_x}" y="{y+5}" text-anchor="middle" font-size="{15 if precision > 1 else 16}" font-weight="bold" fill="{color}">{label}</text>')
        description.append(f"{speed}, {cases[j][2]}: {label} pp.")
for j, (_, _, label) in enumerate(cases):
    marks.append(f'<text x="{96 if j >= 2 else 106}" y="{46 + 27 * j}" text-anchor="end">{label}</text>')
cells["scenario_plot"] = (
    '<svg role="img" lang="en" aria-labelledby="scenario_plot-title scenario_plot-desc" viewBox="0 0 396 162"><title id="scenario_plot-title">Change in White\'s predicted score</title>'
    f'<desc id="scenario_plot-desc">Recent minus rating-only model, percentage points, established players. {" ".join(description)}</desc>'
    + "".join(marks) + "</svg>"
)

# 兩欄共用座標尺度，各自列出該次比較的基準誤差與相對變化。
marks = ['<rect y="104" width="1196" height="54" fill="#e8ecdf"/>']
for offset, rows in ((0, recent), (598, contrast("slope", "recent"))):
    marks.append(
        f'<g transform="translate({offset} 0)" text-anchor="middle" font-size="18">'
        '<g font-weight="700"><text x="14" y="29" text-anchor="start">Time control</text>'
        '<text x="260" y="29">Δ MSE</text>'
        '<text x="453" y="29">Base MSE</text><text x="548" y="29">Δ (%)</text></g>'
        '<path d="M260 42V214" stroke="#47534a" stroke-width="2" stroke-dasharray="5 4"/>'
        '<path d="M135 214H385" stroke="#47534a"/>'
    )
    for tick in (-1, -0.5, 0, 0.5, 1):
        x = 260 + 125 * tick
        marks.append(f'<path d="M{x} 214v6" stroke="#47534a"/><text x="{x}" y="241">{tick:g}</text>')
    for i, row in enumerate(rows):
        y = 76 + 55 * i
        x, lo, hi = (260 + 125000 * float(row[k]) for k in ("diff", "lo", "hi"))
        color = verdict(row)
        relative = -float(row["reduction_percent"])
        marks.append(
            f'<text x="14" y="{y+7}" text-anchor="start" font-size="21" font-weight="700">{row["speed"]}</text>'
            f'<path d="M{lo} {y}H{hi} M{lo} {y-7}v14 M{hi} {y-7}v14" stroke="{color}" stroke-width="3"/>'
            f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>'
            f'<text x="453" y="{y+7}" font-size="20">{float(row["reference_mean"]):.4f}</text>'
            f'<text x="548" y="{y+7}" font-weight="700" font-size="20">{relative:+.2f}%</text>'
        )
    marks.append("</g>")
cells["forest"] = (
    '<svg lang="en" viewBox="0 0 1196 248" role="img"><title>Paired differences in score MSE and 95% confidence intervals</title>'
    '<path d="M0 43H1196 M0 214H1196 M598 0V214" stroke="#b6b4a6"/>'
    + "".join(marks) + "</svg>"
)

# 式子交給 Typst 排版，與投影片用同一套數學字型；以 img 嵌入，避免多個 SVG 的 glyph id 相撞。
# 隱形的 Hg 撐出固定的行高，上下再留 0.3em 讓上下標不被裁掉；行內式子因此能以同一個 vertical-align 對齊基線。
def math(match):
    kind, source = match.groups()
    size = 15 if kind == "math" else 10.5
    document = (
        f'#set page(width: auto, height: auto, margin: (x: 0pt, y: {0.3 * size}pt), fill: none)\n'
        f'#set text(size: {size}pt, fill: rgb("#27332c"), font: "New Computer Modern", top-edge: "ascender", bottom-edge: "descender")\n'
        f'#box(width: 0pt, hide[Hg])${source}$'
    )
    svg = subprocess.run(["typst", "compile", "--format", "svg", "-", "-"], input=document.encode(), capture_output=True, check=True).stdout
    height = float(re.search(rb'height="([0-9.]+)pt"', svg).group(1)) / size
    uri = base64.b64encode(svg).decode()
    css = "math" if kind == "imath" else ""
    return f'<img class="{css}" style="height:{height:.3f}em" alt="{source.replace('"', "'")}" src="data:image/svg+xml;base64,{uri}">'


template = (folder / "poster.template.html").read_text()
template = re.sub(r"\{\{(math|imath):(.*?)\}\}", math, template)

for key, value in cells.items():
    template = template.replace("{{" + key + "}}", value)
(folder / "index.html").write_text(template)
