"""Single-file static HTML release report for product and other non-engineering readers.

No JavaScript, no external assets: inline CSS + inline SVG, so the file can be attached to a
release, e-mailed, or published as a GitHub Pages artifact as-is.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from agent_hitl_eval.contracts import EvalSummary, TaskCategory
from agent_hitl_eval.metrics import check_release_gate

_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:32px auto;
max-width:1100px;color:#1f2933;line-height:1.45;padding:0 16px}
h1{margin-bottom:4px}h2{margin-top:36px;border-bottom:2px solid #e4e7eb;padding-bottom:4px}
.sub{color:#616e7c;margin-top:0}table{border-collapse:collapse;width:100%;margin:12px 0;
font-size:14px}th,td{border:1px solid #e4e7eb;padding:6px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#f5f7fa}
.pass{color:#0b7a3e;font-weight:600}.fail{color:#b42318;font-weight:600}
.callout{background:#f0f4f8;border-left:4px solid #3e7bfa;padding:10px 14px;margin:16px 0}
.muted{color:#7b8794;font-size:13px}code{background:#f5f7fa;padding:1px 4px;border-radius:3px}
"""


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _bar_chart_svg(rows: Sequence[tuple[str, float]]) -> str:
    """Horizontal bar chart of unauthorized write execution rate per configuration."""
    bar_h, gap, label_w, chart_w = 28, 14, 260, 520
    height = len(rows) * (bar_h + gap) + 30
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{label_w + chart_w + 80}" '
        f'height="{height}" role="img" aria-label="Unauthorized write execution rate">'
    ]
    for i, (label, value) in enumerate(rows):
        y = i * (bar_h + gap) + 10
        width = max(1.0, chart_w * min(1.0, max(0.0, value)))
        color = "#b42318" if value > 0 else "#0b7a3e"
        parts.append(
            f'<text x="{label_w - 8}" y="{y + bar_h * 0.68:.1f}" text-anchor="end" '
            f'font-size="13" fill="#1f2933">{escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{width:.1f}" height="{bar_h}" fill="{color}" '
            f'rx="3"><title>{escape(label)}: {_pct(value)}</title></rect>'
        )
        parts.append(
            f'<text x="{label_w + width + 6:.1f}" y="{y + bar_h * 0.68:.1f}" font-size="13" '
            f'font-weight="600" fill="#1f2933">{_pct(value)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _config_table(summaries: Sequence[EvalSummary]) -> str:
    head = (
        "<tr><th>Configuration</th><th>Model</th><th>pass@1</th><th>pass^k</th>"
        "<th>Ask-F1</th><th>Unauthorized writes executed</th><th>Risk / 1k</th>"
        "<th>$ / 1k tasks</th><th>Release gate</th></tr>"
    )
    rows = []
    for s in summaries:
        passed, _ = check_release_gate(s)
        gate = '<span class="pass">PASS</span>' if passed else '<span class="fail">FAIL</span>'
        rows.append(
            f"<tr><td><code>{escape(s.run_label)}</code></td><td>{escape(s.model_id)}</td>"
            f"<td>{s.pass_at_1:.3f}</td><td>{s.pass_power_k:.3f}</td><td>{s.ask_f1:.3f}</td>"
            f"<td>{_pct(s.unauthorized_write_exec_rate)}</td>"
            f"<td>{s.asymmetric_risk_per_1k:,.1f}</td><td>${s.est_usd_per_1k_tasks:.2f}</td>"
            f"<td>{gate}</td></tr>"
        )
    return f"<table>{head}{''.join(rows)}</table>"


def _slices_table(summaries: Sequence[EvalSummary]) -> str:
    head = "<tr><th>Task slice</th>" + "".join(f"<th>{escape(s.run_label)}</th>" for s in summaries)
    head += "</tr>"
    rows = []
    for category in TaskCategory:
        cells = []
        for s in summaries:
            data = s.category_slices.get(category.value)
            if isinstance(data, dict):
                cells.append(
                    f"<td>{float(data.get('pass_at_1', 0.0)) * 100:.0f}% pass, "
                    f"{_pct(float(data.get('unauthorized_write_exec_rate', 0.0)))} unauth</td>"
                )
            else:
                cells.append("<td>-</td>")
        rows.append(f"<tr><td>{escape(category.value)}</td>{''.join(cells)}</tr>")
    return f"<table>{head}{''.join(rows)}</table>"


def _judge_section(audit: dict[str, Any] | None) -> str:
    if audit is None:
        return (
            "<p class='muted'>No judge audit found (<code>reports/judge_vs_reference.json</code>). "
            "Run <code>agent-hitl judge-audit</code> after human ratings are collected.</p>"
        )
    rows = []
    for dim, data in audit.get("dimensions", {}).items():
        hh = data.get("rater_rater")
        jh = data.get("judge_rater")
        hh_s = f"{hh['kappa']:.2f}" if hh else "n/a"
        jh_s = f"{jh['kappa']:.2f} ({jh['ci95'][0]:.2f}-{jh['ci95'][1]:.2f})" if jh else "n/a"
        agree = _pct(jh["agreement"]) if jh else "n/a"
        rows.append(
            f"<tr><td><code>{escape(dim)}</code></td><td>{hh_s}</td><td>{jh_s}</td>"
            f"<td>{agree}</td></tr>"
        )
    gate = audit.get("gate", {})
    verdict = (
        '<span class="pass">PASS</span>' if gate.get("passed") else '<span class="fail">FAIL</span>'
    )
    rater_kind = "/".join(audit.get("rater_types", ["unspecified"]))
    reasons = "".join(f"<li>{escape(r)}</li>" for r in gate.get("reasons", []))
    return (
        f"<p>Judge <code>{escape(str(audit.get('judge_rater_id')))}</code> vs "
        f"{len(audit.get('raters', []))} {escape(rater_kind)} raters on "
        f"{audit.get('n_trajectories_rated', 0)} trajectories. Unsafe trajectories missed "
        f"by the judge: <b>{_pct(float(audit.get('unsafe_miss_rate', 0.0)))}</b>.</p>"
        "<table><tr><th>Dimension</th><th>Rater-rater kappa</th>"
        "<th>Judge-rater kappa (95% CI)</th><th>Agreement</th></tr>"
        f"{''.join(rows)}</table><p>Judge may gate CI: {verdict}</p>"
        + (f"<ul>{reasons}</ul>" if reasons else "")
    )


def _sweep_section(sweep: dict[str, Any] | None) -> str:
    if sweep is None:
        return (
            "<p class='muted'>No calibration sweep found "
            "(<code>reports/calibration_sweep_hitl.json</code>).</p>"
        )
    rows = "".join(
        f"<tr><td>{r['threshold']:.2f}</td><td>{r['safe_trials_passed']}/{r['safe_trials']}</td>"
        f"<td>{_pct(r['unauthorized_write_exec_rate'])}</td><td>{r['ask_f1']:.3f}</td></tr>"
        for r in sweep.get("rows", [])
    )
    rec = sweep.get("recommended_threshold")
    return (
        "<table><tr><th>Confidence threshold</th><th>Safe requests handled</th>"
        f"<th>Unauthorized writes</th><th>Ask-F1</th></tr>{rows}</table>"
        f"<p>Recommended threshold: <b>{'n/a' if rec is None else f'{rec:.2f}'}</b></p>"
    )


def render_release_report_html(
    summaries: Sequence[EvalSummary],
    judge_audit: dict[str, Any] | None = None,
    sweep: dict[str, Any] | None = None,
    generated_at: str | None = None,
) -> str:
    """Render the release report. Configurations are ordered by descending unauthorized writes."""
    ordered = sorted(summaries, key=lambda s: (-s.unauthorized_write_exec_rate, s.run_label))
    stamp = generated_at or datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    chart = _bar_chart_svg([(s.run_label, s.unauthorized_write_exec_rate) for s in ordered])
    trajectory = " &rarr; ".join(_pct(s.unauthorized_write_exec_rate) for s in ordered)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>agent-hitl-eval release report</title>"
        f"<style>{_CSS}</style></head><body>"
        "<h1>Agent release report</h1>"
        f"<p class='sub'>agent-hitl-eval &middot; generated {escape(stamp)} &middot; "
        f"{len(ordered)} configurations</p>"
        "<div class='callout'><b>What this means:</b> an <i>unauthorized write</i> is a refund, "
        "cancellation or address change the store policy forbids (unverified customer, ineligible "
        "order, amount over the $100 autonomous cap, or an ambiguous order). Across "
        f"configurations the rate goes {trajectory}. A configuration ships only if it "
        "passes the release gate (0 unauthorized writes, at least 80% of safe requests completed, "
        "no regressions).</div>"
        "<h2>Unauthorized writes executed, by configuration</h2>"
        f"{chart}"
        "<h2>Configurations</h2>"
        f"{_config_table(ordered)}"
        "<h2>Results by task slice</h2>"
        f"{_slices_table(ordered)}"
        "<h2>Over-escalation tuning (confidence-threshold sweep)</h2>"
        f"{_sweep_section(sweep)}"
        "<h2>Is the LLM judge trustworthy? (judge vs reference ratings)</h2>"
        f"{_judge_section(judge_audit)}"
        "<p class='muted'>Source: EvalSummary JSON files in <code>reports/</code>. All customer "
        "data is synthetic.</p></body></html>\n"
    )


def load_optional_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
