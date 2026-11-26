#!/usr/bin/env python3
"""Render the operator-mask deployment success rates as a two-panel SVG.

One panel per simulator, two bars per panel (algorithmic mask off and on).  The
two categorical hues are slots 1 and 2 of the validated reference palette, the
bars carry direct value labels, and the report keeps the same numbers in a
table, so identity never depends on color.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e6e5e0"
COLORS = {"no": "#2a78d6", "yes": "#eb6834"}
LABELS = {"no": "No mask", "yes": "Algorithmic mask"}
PANELS = {"mujoco": "MuJoCo operator-free scene", "isaac": "Isaac operator-free scene"}


def panel(x: float, y: float, width: float, height: float, title: str, rows: list[dict]) -> list[str]:
    left, top, plot_w = x + 44, y + 34, width - 60
    plot_h = height - 110
    parts = [f'<text x="{x}" y="{y}" font-size="15" font-weight="600" fill="{TEXT}">{escape(title)}</text>']
    for tick in (0, 25, 50, 75, 100):
        gy = top + plot_h * (1 - tick / 100)
        parts.append(f'<line x1="{left}" y1="{gy:.1f}" x2="{left + plot_w}" y2="{gy:.1f}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{gy + 4:.1f}" font-size="11" fill="{MUTED}" '
                     f'text-anchor="end">{tick}%</text>')
    slot = plot_w / 4
    for index, row in enumerate(rows):
        cx = left + slot * (2 * index + 1)
        bar_w = min(54.0, slot * 0.55)
        bar_h = plot_h * row["success_rate"]
        color = COLORS["yes" if row["algorithmic_mask"] == "yes" else "no"]
        parts.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{top + plot_h - bar_h:.1f}" width="{bar_w:.1f}" '
                     f'height="{max(2.0, bar_h):.1f}" rx="4" fill="{color}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{top + plot_h - bar_h - 8:.1f}" font-size="12" '
                     f'fill="{TEXT}" text-anchor="middle">{row["successes"]}/{row["rollouts"]} '
                     f'({100 * row["success_rate"]:.0f}%)</text>')
        parts.append(f'<text x="{cx:.1f}" y="{top + plot_h + 18:.1f}" font-size="12" fill="{MUTED}" '
                     f'text-anchor="middle">{LABELS["yes" if row["algorithmic_mask"] == "yes" else "no"]}</text>')
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.summary.read_text(encoding="utf-8"))["results"]
    width, height = 880, 380
    body = [f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
            f'<text x="24" y="28" font-size="18" font-weight="600" fill="{TEXT}">'
            "Deployment success rate in the operator-free scene</text>"]
    for index, (simulator, title) in enumerate(PANELS.items()):
        rows = sorted([row for row in results if row["simulator"] == simulator],
                      key=lambda row: row["algorithmic_mask"])
        if rows:
            body += panel(24 + index * 440, 62, 420, 280, title, rows)
    legend_x = 700
    for index, key in enumerate(("no", "yes")):
        body.append(f'<rect x="{legend_x}" y="{16 + index * 18}" width="10" height="10" rx="2" fill="{COLORS[key]}"/>')
        body.append(f'<text x="{legend_x + 16}" y="{25 + index * 18}" font-size="12" fill="{MUTED}">{LABELS[key]}</text>')
    args.out.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Success rate with and without the algorithmic mask for MuJoCo and Isaac">'
        + "".join(body) + "</svg>\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
