import csv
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
sample_rows = []
for speed in speeds:
    subset = [r for r in samples if r["speed"] == speed]
    games = sum(int(r["games"]) for r in subset)
    entries = sum(int(r["n"]) for r in subset)
    sample_rows.append(f"<tr><td>{speed}</td><td>{games:,}</td><td>{entries:,}</td></tr>")
cells["sample"] = "".join(sample_rows)
cells["games"] = f'{sum(int(r["games"]) for r in samples):,}'
cells["records"] = f'{sum(int(r["n"]) for r in samples):,}'

def contrast(model, reference):
    return [next(r for r in comparison if (r["speed"], r["model"], r["vs"]) == (s, model, reference)) for s in speeds]


recent = contrast("recent", "baseline")
cells["rows"] = "".join(
    f'<tr><td>{r["speed"]}</td><td>{float(r["reference_mean"]):.5f}</td>'
    f'<td>{float(r["mean"]):.5f}</td><td>{float(r["reduction_percent"]):.3f}%</td></tr>'
    for r in recent
)
cells["ts"] = "".join(
    f'<tr><td>{r["speed"]}</td><td>{float(r["diff"])*1000:+.3f}</td>'
    f'<td>[{float(r["lo"])*1000:+.3f}, {float(r["hi"])*1000:+.3f}]</td></tr>'
    for r in contrast("trueskill", "recent")
)
# 兩圖沿用相同橫軸，每個圖面可獨立換行。
for key, rows, label in (
    ("recent_plot", recent, "Recent − rating only"),
    ("player_plot", contrast("slope", "recent"), "Player effects − recent"),
):
    marks = []
    description = []
    for i, row in enumerate(rows):
        y = 48 + 28 * i
        mean, lo, hi = (float(row[key]) * 1000 for key in ("diff", "lo", "hi"))
        highlight = key == "player_plot" and row["speed"] == "Blitz"
        color = "#a13927" if highlight else "#283e35"
        if highlight:
            cells["blitz_ci"] = f"{mean:.3f} [{lo:.3f}, {hi:.3f}]".replace("-", "−")
        marks.append(
            f'<text x="62" y="{y + 4}" text-anchor="end">{row["speed"]}</text>'
            f'<path d="M{178 + 100 * lo:.2f},{y} H{178 + 100 * hi:.2f}" stroke="{color}" stroke-width="3"/>'
            f'<circle cx="{178 + 100 * mean:.2f}" cy="{y}" r="4.5" fill="{color}"/>'
        )
        description.append(f'{row["speed"]}: {mean:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}].')
    cells[key] = (
        f'<svg role="img" lang="en" aria-labelledby="{key}-title {key}-desc" viewBox="0 0 295 144"><title id="{key}-title">{label}</title>'
        f'<desc id="{key}-desc">Difference in score MSE, units of 0.001. {" ".join(description)}</desc>'
        f'<text x="146" y="20" text-anchor="middle" font-weight="bold">{label}</text>'
        '<path d="M178,30 V120" stroke="#696e64" stroke-dasharray="3 3"/>'
        '<path d="M78,120 H278" stroke="#696e64"/>'
        + "".join(marks)
        + '<g text-anchor="middle"><text x="78" y="139">−1</text>'
        '<text x="178" y="139">0</text><text x="278" y="139">+1</text></g></svg>'
    )

template = (folder / "poster.template.html").read_text()
for key, value in cells.items():
    template = template.replace("{{" + key + "}}", value)
(folder / "index.html").write_text(template)
