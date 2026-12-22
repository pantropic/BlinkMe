"""HTML and JSON report exporters for BlinkMe score cards."""

from __future__ import annotations

import html
import json
from pathlib import Path

from blinkme.score.evaluate import PhotoScoreCard
from blinkme.settings import DISCLAIMER_TEXT

def export_json_report(card: PhotoScoreCard, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(card.to_dict(), indent=2), encoding="utf-8")
    return output_path

def export_html_report(card: PhotoScoreCard, output_path: Path, photo_name: str = "photo") -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ms in card.model_scores:
        rows.append(
            f"<tr>"
            f"<td>{html.escape(ms.model_name)} ({html.escape(ms.role_label)})</td>"
            f"<td>{ms.before_worst_prob*100:.1f}% ({'MATCH' if ms.before_match else 'No match'})</td>"
            f"<td>{ms.after_worst_prob*100:.1f}% ({'MATCH' if ms.after_match else 'No match'})</td>"
            f"<td>{ms.paired_cosine_shift_mean:+.4f}</td>"
            f"<td>{ms.n_refs} refs / ECE {ms.calibration_ece:.4f}</td>"
            f"</tr>"
        )
    rows_html = "\n".join(rows) if rows else "<tr><td colspan='5'>Not enough data</td></tr>"
    diff_text = f"{card.difficulty_score:.1f}/100" if card.difficulty_score is not None else "Not enough data"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BlinkMe Report — {html.escape(photo_name)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 820px; margin: 24px auto; padding: 0 16px; line-height: 1.5; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
  th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left; }}
  .note {{ background: #f4f4f6; padding: 10px 14px; border-left: 4px solid #555; }}
</style>
</head>
<body>
  <h1>BlinkMe Experimental Report</h1>
  <p><strong>Photo:</strong> {html.escape(photo_name)}</p>
  <p class="note"><strong>{html.escape(card.headline)}</strong></p>
  <p>{html.escape(DISCLAIMER_TEXT)}</p>
  <p><em>{html.escape(card.disclaimer)}</em></p>
  <ul>
    <li><strong>Headline difficulty (validation model):</strong> {diff_text}</li>
    <li><strong>Visible change (0–100):</strong> {card.visible_change_0_100:.1f}/100 (LPIPS={card.lpips_score:.4f}, SSIM={card.ssim_score:.4f})</li>
    <li><strong>Formula:</strong> <code>{html.escape(card.visible_change_formula)}</code></li>
    <li><strong>Max pixel change (L∞):</strong> {card.max_linf_pixel:.5f}</li>
    <li><strong>Compression check:</strong> {html.escape(card.jpeg_note)}</li>
    <li><strong>Second-opinion check:</strong> {html.escape(card.vision_ai_status)}</li>
  </ul>
  <table>
    <thead>
      <tr><th>Model</th><th>Before (Worst-Case)</th><th>After (Worst-Case)</th><th>Cosine Shift</th><th>Data / ECE</th></tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path
