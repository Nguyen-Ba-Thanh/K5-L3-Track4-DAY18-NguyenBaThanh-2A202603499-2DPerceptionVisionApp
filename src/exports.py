"""Write additional interchange files and a standalone summary report."""
from html import escape
import json
from pathlib import Path


def dump_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def report(output: Path, summary: dict) -> None:
    rows = []
    for player, stats in summary["players"].items():
        mean = stats["mean_mps"]
        values = [f"Player {player}", f'{stats["distance_m"]:.2f} m',
                  f"{mean:.2f} m/s" if mean is not None else "N/A",
                  f'{stats["observed_s"]:.2f} s']
        rows.append("<tr>" + "".join(f"<td>{item}</td>" for item in values) + "</tr>")
    messages = "".join(f"<li>{escape(warning)}</li>" for warning in summary["warnings"])
    content = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Badminton Vision AI report</title>
<style>
body{{margin:3rem auto;max-width:52rem;padding:0 1rem;background:#111915;color:#eff7f1;font:17px system-ui}}
a{{color:#a6edb9}} table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;padding:.65rem;border-bottom:1px solid #546960}}
</style>
<h1>Badminton Vision AI</h1>
<p>{escape(summary["source"])} · {summary["frames"]} analyzed frames · {summary["shuttle_detected"]} shuttle detections</p>
<h2>Player movement estimates</h2>
<table><thead><tr><th>Player</th><th>Distance</th><th>Mean speed</th><th>Observed time</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p>Player distances cover valid consecutive ground-position estimates. Shuttle speed is measured in pixels per second.</p>
<ul>{messages}</ul>
<p><a href="analysis.json">Analysis data</a> · <a href="annotated.mp4">Annotated video</a></p>
</html>"""
    (output / "analysis_report.html").write_text(content, encoding="utf-8")
