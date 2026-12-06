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
# 兩圖沿用相同橫軸；基準誤差與相對降幅直接標在圖右，不另列表。
for key, rows, label in (
    ("recent_plot", recent, "Recent − rating only"),
    ("player_plot", contrast("slope", "recent"), "Player effects − recent"),
):
    marks = []
    description = []
    for i, row in enumerate(rows):
        y = 48 + 36 * i
        mean, lo, hi = (float(row[k]) * 1000 for k in ("diff", "lo", "hi"))
        color = verdict(row)
        marks.append(
            f'<text x="76" y="{y + 5}" text-anchor="end">{row["speed"]}</text>'
            f'<path d="M{178 + 92 * lo:.2f},{y} H{178 + 92 * hi:.2f}" stroke="{color}" stroke-width="3"/>'
            f'<circle cx="{178 + 92 * mean:.2f}" cy="{y}" r="4.5" fill="{color}"/>'
        )
        if key == "recent_plot":
            marks.append(
                f'<text x="338" y="{y + 5}" text-anchor="end" font-size="14">{float(row["reference_mean"]):.4f}</text>'
                f'<text x="394" y="{y + 5}" text-anchor="end" font-size="14">−{float(row["reduction_percent"]):.2f}%</text>'
            )
        description.append(f'{row["speed"]}: {mean:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}].')
    header = (
        '<g fill="#624d3c" font-size="12" text-anchor="end"><text x="338" y="24">Base MSE</text>'
        '<text x="394" y="24">Rel. Δ</text></g>'
        if key == "recent_plot" else ""
    )
    cells[key] = (
        f'<svg role="img" lang="en" aria-labelledby="{key}-title {key}-desc" viewBox="0 0 396 160"><title id="{key}-title">{label}</title>'
        f'<desc id="{key}-desc">Difference in score MSE, units of 0.001. {" ".join(description)}</desc>'
        f'<text x="178" y="20" text-anchor="middle" font-weight="bold">{label}</text>'
        + header
        + '<path d="M178,30 V136" stroke="#696e64" stroke-dasharray="3 3"/>'
        '<path d="M86,136 H270" stroke="#696e64"/>'
        + "".join(marks)
        + '<g text-anchor="middle"><text x="86" y="155">−1</text>'
        '<text x="178" y="155">0</text><text x="270" y="155">+1</text></g></svg>'
    )

# 情境取老手、後段模型：與海報比較的近況模型同為 aliases.recent，基準同為共同估計。
scenarios = [
    r for r in read("likelihood_selection_scenarios")
    if r["game"] == "Lichess" and r["fold"] == "Oct-Dec" and r["group"] == "established" and r["model"] in ("baseline", "recent")
]
cases = (("loss", "win", "W lost, B won"), ("win", "loss", "W won, B lost"), ("loss", "loss", "Both lost"), ("win", "win", "Both won"))
marks = []
description = []
for i, speed in enumerate(speeds):
    x0 = 152 + 92 * i
    marks.append(
        f'<text x="{x0}" y="16" text-anchor="middle" font-weight="bold">{speed}</text>'
        f'<path d="M{x0},26 V118" stroke="#696e64" stroke-dasharray="3 3"/>'
        f'<path d="M{x0 - 30},118 H{x0 + 30}" stroke="#696e64"/>'
        f'<g text-anchor="middle" font-size="13"><text x="{x0 - 30}" y="134">−5</text><text x="{x0}" y="134">0</text><text x="{x0 + 30}" y="134">+5</text></g>'
    )
    for j, (previous, opponent, _) in enumerate(cases):
        pair = {r["model"]: float(r["expected_score"]) for r in scenarios if r["speed"] == speed and r["previous"] == previous and r["opponent_previous"] == opponent}
        change = 100 * (pair["recent"] - pair["baseline"])
        y = 40 + 22 * j
        marks.append(f'<rect x="{min(x0, x0 + 6 * change):.2f}" y="{y - 6}" width="{abs(6 * change):.2f}" height="12" fill="#283e35"/>')
        description.append(f"{speed}, {cases[j][2]}: {change:+.1f} pp.")
for j, (_, _, label) in enumerate(cases):
    marks.append(f'<text x="110" y="{45 + 22 * j}" text-anchor="end">{label}</text>')
cells["scenario_plot"] = (
    '<svg role="img" lang="en" aria-labelledby="scenario_plot-title scenario_plot-desc" viewBox="0 0 396 140"><title id="scenario_plot-title">Change in White\'s predicted score</title>'
    f'<desc id="scenario_plot-desc">Recent minus rating-only model, percentage points, established players. {" ".join(description)}</desc>'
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
