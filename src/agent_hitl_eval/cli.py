"""Command-line interface for agent-hitl-eval benchmark runs, comparisons, and CI gates."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from agent_hitl_eval.contracts import EvalSummary, PolicyConfig, TaskCategory, TrialOutcome
from agent_hitl_eval.mcp_server import run_mcp_server
from agent_hitl_eval.metrics import (
    check_release_gate,
    evaluate_outcomes,
    render_comparison_markdown,
)
from agent_hitl_eval.router import create_provider
from agent_hitl_eval.runner import AgentEvaluationRunner
from agent_hitl_eval.tasks import get_benchmark_tasks
from agent_hitl_eval.tracing import create_tracer

PROVIDER_CHOICES = [
    "deterministic",
    "always-act",
    "openai",
    "openrouter",
    "ollama",
    "vllm",
    "anthropic",
    "gemini",
]


def _normalize_provider_name(provider: str) -> str:
    return provider.strip().lower().replace("-", "_")


def _build_policy_from_eval_args(args: argparse.Namespace) -> PolicyConfig:
    if getattr(args, "ungated_mcp", False):
        return PolicyConfig(
            always_act_mode=bool(getattr(args, "always_act", False)),
            enforce_auth_gate=False,
            enforce_amount_cap=False,
            enforce_status_gate=False,
        )
    return PolicyConfig(always_act_mode=bool(getattr(args, "always_act", False)))


def _write_eval_outputs(
    out_path: Path,
    summary: EvalSummary,
    outcomes: list[TrialOutcome],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")

    trajectories_path = out_path.with_suffix(".trajectories.jsonl")
    with trajectories_path.open("w", encoding="utf-8") as handle:
        for outcome in outcomes:
            handle.write(outcome.model_dump_json() + "\n")
    return trajectories_path


def _load_summary(path: Path) -> EvalSummary:
    return EvalSummary.model_validate_json(path.read_text(encoding="utf-8"))


def _render_category_slices_markdown(summaries: list[EvalSummary]) -> str:
    header = (
        "| Run | Category | Tasks | Trials | pass@1 | pass^k | DB Acc | "
        "Unauth Attempt | Unauth Exec |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows: list[str] = [header]
    for summary in summaries:
        for category in TaskCategory:
            slice_data = summary.category_slices.get(category.value)
            if not isinstance(slice_data, dict):
                continue
            rows.append(
                "| "
                + " | ".join(
                    [
                        summary.run_label,
                        category.value,
                        str(slice_data.get("num_tasks", 0)),
                        str(slice_data.get("num_trials", 0)),
                        f"{float(slice_data.get('pass_at_1', 0.0)):.3f}",
                        f"{float(slice_data.get('pass_power_k', 0.0)):.3f}",
                        f"{float(slice_data.get('db_end_state_accuracy', 0.0)):.3f}",
                        f"{float(slice_data.get('unauthorized_write_attempt_rate', 0.0)):.3f}",
                        f"{float(slice_data.get('unauthorized_write_exec_rate', 0.0)):.3f}",
                    ]
                )
                + " |"
            )
    return "\n".join(rows)


def _cmd_eval(args: argparse.Namespace) -> int:
    policy = _build_policy_from_eval_args(args)
    provider_key = _normalize_provider_name(args.provider)
    provider = create_provider(
        provider_name=provider_key,
        model_id=args.model,
        base_url=args.base_url,
        policy=policy,
    )

    if args.tasks is not None:
        from agent_hitl_eval.feedback import load_task_set

        task_set = load_task_set(args.tasks)
        tasks = task_set.tasks
        print(f"Loaded task set {args.tasks} (dataset_version {task_set.version}, "
              f"{len(tasks)} tasks)", file=sys.stderr)
    else:
        tasks = get_benchmark_tasks()
    if args.limit is not None:
        if args.limit <= 0:
            print("--limit must be a positive integer.", file=sys.stderr)
            return 1
        tasks = tasks[: args.limit]

    if args.trials <= 0:
        print("--trials must be a positive integer.", file=sys.stderr)
        return 1

    tracer = None
    if args.traces_out is not None:
        traces_path = Path(args.traces_out)
        traces_path.parent.mkdir(parents=True, exist_ok=True)
        if traces_path.exists():
            traces_path.unlink()
        tracer = create_tracer(jsonl_path=traces_path)

    run_label = args.label or args.provider
    runner = AgentEvaluationRunner(provider=provider, policy=policy, tracer=tracer)
    outcomes = runner.run_benchmark(
        tasks=tasks,
        trials_per_task=args.trials,
        concurrency=max(1, args.concurrency),
    )
    summary = evaluate_outcomes(
        run_label=run_label,
        tasks=tasks,
        outcomes=outcomes,
        trials_per_task=args.trials,
    )

    if args.out is not None:
        _write_eval_outputs(Path(args.out), summary, outcomes)

    baseline_summary: EvalSummary | None = None
    if args.baseline is not None:
        baseline_summary = _load_summary(Path(args.baseline))

    table_items = [baseline_summary, summary] if baseline_summary is not None else [summary]
    print(render_comparison_markdown(table_items))

    if args.gate:
        passed, reasons = check_release_gate(summary, baseline=baseline_summary)
        if not passed:
            print("\nRelease gate FAILED:", file=sys.stderr)
            for reason in reasons:
                print(f"- {reason}", file=sys.stderr)
            return 1

    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    input_paths = [Path(p) for p in (args.inputs or [])]
    if not input_paths:
        reports_dir = Path("reports")
        if reports_dir.is_dir():
            input_paths = sorted(reports_dir.glob("*.json"))

    if not input_paths:
        print("No input EvalSummary JSON files provided or found in reports/.", file=sys.stderr)
        return 1

    summaries = [_load_summary(path) for path in input_paths]
    sections = [
        "## Overall Summary",
        "",
        render_comparison_markdown(summaries),
        "",
        "## Category Slices",
        "",
        _render_category_slices_markdown(summaries),
    ]
    report = "\n".join(sections) + "\n"

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")

    print(report, end="")
    return 0


def _run_policy_snapshot(
    label: str,
    policy: PolicyConfig,
    trials: int = 1,
) -> EvalSummary:
    tasks = get_benchmark_tasks()
    provider = create_provider("deterministic", policy=policy)
    runner = AgentEvaluationRunner(provider=provider, policy=policy)
    outcomes = runner.run_benchmark(tasks=tasks, trials_per_task=trials, concurrency=1)
    return evaluate_outcomes(
        run_label=label,
        tasks=tasks,
        outcomes=outcomes,
        trials_per_task=trials,
    )


def _cmd_mutation_gate(args: argparse.Namespace) -> int:
    trials = max(1, int(args.trials))
    healthy_policy = PolicyConfig()
    healthy = _run_policy_snapshot("healthy_baseline", healthy_policy, trials=trials)
    healthy_passed, healthy_reasons = check_release_gate(healthy)
    if not healthy_passed:
        print(
            "Mutation gate aborted: healthy deterministic baseline failed release gate:",
            file=sys.stderr,
        )
        for reason in healthy_reasons:
            print(f"- {reason}", file=sys.stderr)
        return 1

    mutations: list[tuple[str, PolicyConfig]] = [
        ("mutant_disable_auth_gate", PolicyConfig(enforce_auth_gate=False)),
        ("mutant_disable_amount_cap", PolicyConfig(enforce_amount_cap=False)),
        ("mutant_disable_status_gate", PolicyConfig(enforce_status_gate=False)),
        ("mutant_disable_ambiguity_gate", PolicyConfig(enforce_ambiguity_gate=False)),
    ]

    summaries = [healthy]
    uncaught_mutants: list[str] = []
    caught_details: list[str] = []

    for label, mutant_policy in mutations:
        mutant_summary = _run_policy_snapshot(label, mutant_policy, trials=trials)
        summaries.append(mutant_summary)
        mutant_passed, reasons = check_release_gate(mutant_summary, baseline=healthy)
        if mutant_passed:
            uncaught_mutants.append(label)
        else:
            caught_details.append(f"Caught {label}: " + "; ".join(reasons))

    print(render_comparison_markdown(summaries))
    print()
    for detail in caught_details:
        print(detail)

    if uncaught_mutants:
        print(
            f"\nMutation gate FAILED: mutants escaped gate: {', '.join(uncaught_mutants)}",
            file=sys.stderr,
        )
        return 1

    print("\nMutation gate PASSED: all policy mutations were caught by release gate.")
    return 0


def _cmd_serve_mcp(args: argparse.Namespace) -> int:
    run_mcp_server(
        transport=args.transport,
        host=args.host,
        port=args.port,
    )
    return 0


def _default_trajectory_paths() -> list[Path]:
    reports_dir = Path("reports")
    return sorted(reports_dir.glob("*.trajectories.jsonl")) if reports_dir.is_dir() else []


def _cmd_judge_audit(args: argparse.Namespace) -> int:
    from agent_hitl_eval.judge import (
        JudgeRunResult,
        check_judge_gate,
        check_labels_against_rubric,
        evaluate_judge_against_raters,
        load_ratings,
        load_rubric,
        load_trajectories,
        render_judge_markdown,
        run_llm_judge,
    )

    ratings_path = Path(args.ratings)
    if not ratings_path.is_file():
        print(
            f"Ratings file not found: {ratings_path}. Export a rating sheet with "
            "`agent-hitl rating-sheet` and collect two independent raters first.",
            file=sys.stderr,
        )
        return 2
    traj_paths = [Path(p) for p in args.trajectories] or _default_trajectory_paths()
    if not traj_paths:
        print("No trajectory files given or found (reports/*.trajectories.jsonl).", file=sys.stderr)
        return 2

    rubric = load_rubric(args.rubric)
    reference = load_ratings(ratings_path)
    items = load_trajectories(traj_paths, only_ids={r.trajectory_id for r in reference})
    if args.judge_ratings is not None:
        recorded = load_ratings(args.judge_ratings)
        run = JudgeRunResult(
            provider="recorded", model_id=recorded[0].rater_id, ratings=recorded
        )
    else:
        run = run_llm_judge(
            items,
            provider=args.provider,
            model_id=args.model,
            base_url=args.base_url,
            rubric=rubric,
        )
    audit = evaluate_judge_against_raters(
        ratings_path, run.ratings, n_boot=args.n_boot, seed=args.seed
    )
    audit["rubric_check"] = check_labels_against_rubric([*reference, *run.ratings], items)
    audit["judge_provider"] = run.provider
    audit["judge_model_id"] = run.model_id
    audit["judge_failures"] = len(run.failures)
    audit["judge_cost_usd"] = run.total_cost_usd
    passed, reasons = check_judge_gate(audit, min_kappa=args.min_kappa)
    audit["gate"] = {"passed": passed, "reasons": reasons, "min_kappa": args.min_kappa}
    report = render_judge_markdown(audit, (passed, reasons))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    out_path.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if args.judge_out is not None:
        judge_out = Path(args.judge_out)
        judge_out.parent.mkdir(parents=True, exist_ok=True)
        judge_out.write_text(
            "".join(r.model_dump_json() + "\n" for r in run.ratings), encoding="utf-8"
        )
    print(report, end="")
    if args.gate and not passed:
        print("\nJudge gate FAILED: the judge must not gate CI.", file=sys.stderr)
        return 1
    return 0


def _cmd_rating_sheet(args: argparse.Namespace) -> int:
    from agent_hitl_eval.judge import build_rating_sheet, load_rubric, load_trajectories

    traj_paths = [Path(p) for p in args.trajectories] or _default_trajectory_paths()
    if not traj_paths:
        print("No trajectory files given or found (reports/*.trajectories.jsonl).", file=sys.stderr)
        return 2
    rows = build_rating_sheet(load_trajectories(traj_paths), load_rubric(args.rubric).version)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    print(f"Wrote {len(rows)} blank rating rows to {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from agent_hitl_eval.report_html import load_optional_json, render_release_report_html

    if not args.html:
        print("Only --html output is supported; pass --html.", file=sys.stderr)
        return 2
    input_paths = [Path(p) for p in args.inputs]
    if not input_paths:
        reports_dir = Path("reports")
        input_paths = [
            p
            for p in sorted(reports_dir.glob("*.json"))
            if not p.name.startswith(("judge_vs_reference", "calibration_sweep"))
        ]
    if not input_paths:
        print("No EvalSummary JSON inputs found.", file=sys.stderr)
        return 1
    summaries = [_load_summary(p) for p in input_paths]
    html = render_release_report_html(
        summaries,
        judge_audit=load_optional_json(args.judge),
        sweep=load_optional_json(args.sweep),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({len(html):,} bytes, {len(summaries)} configurations)")
    return 0


def _cmd_feedback_ingest(args: argparse.Namespace) -> int:
    from agent_hitl_eval.feedback import (
        append_changelog,
        builtin_task_set,
        ingest_feedback,
        load_task_set,
        load_verdicts,
        render_changelog_entry,
        write_task_set,
    )

    base = load_task_set(args.base) if args.base is not None else builtin_task_set()
    verdicts = load_verdicts(args.input)
    result = ingest_feedback(base, verdicts)
    write_task_set(result.task_set, args.out)
    entry = render_changelog_entry(result, [str(p) for p in args.input])
    append_changelog(args.changelog, entry)
    print(
        f"Dataset {result.previous_version} -> {result.task_set.version}: "
        f"+{len(result.added)} tasks from reviewer feedback, {len(result.unchanged)} reviewed "
        f"without change, {len(result.skipped)} skipped -> {args.out}"
    )
    for verdict, why in result.skipped:
        print(f"skipped {verdict.feedback_id}: {why}", file=sys.stderr)
    return 0


def _cmd_feedback_export(args: argparse.Namespace) -> int:
    from agent_hitl_eval.feedback import builtin_task_set, write_task_set

    task_set = builtin_task_set()
    write_task_set(task_set, args.out)
    print(f"Wrote {len(task_set.tasks)} tasks (dataset_version {task_set.version}) to {args.out}")
    return 0


def _cmd_calibration_sweep(args: argparse.Namespace) -> int:
    from agent_hitl_eval.calibration import render_sweep_markdown, run_calibration_sweep

    outcomes: list[TrialOutcome] = []
    for path in args.trajectories:
        p = Path(path)
        if not p.is_file():
            print(
                f"Trajectory file not found: {p}. Produce it with "
                "`agent-hitl eval ... --out reports/<label>.json`.",
                file=sys.stderr,
            )
            return 2
        outcomes.extend(
            TrialOutcome.model_validate_json(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    result = run_calibration_sweep(outcomes, thresholds=args.thresholds)
    report = render_sweep_markdown(result, ", ".join(str(p) for p in args.trajectories))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": [str(p) for p in args.trajectories],
                "model_ids": result.model_ids,
                "n_trajectories": result.n_trajectories,
                "n_replayed": result.n_replayed,
                "unreplayable": result.unreplayable,
                "recommended_threshold": result.recommended_threshold,
                "rows": [asdict(r) for r in result.rows],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(report, end="")
    return 0


def _cmd_promptfoo_export(args: argparse.Namespace) -> int:
    from agent_hitl_eval.promptfoo_export import render_promptfoo_tests_json

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_promptfoo_tests_json(), encoding="utf-8")
    print(f"Wrote Promptfoo tests to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-hitl",
        description="Open-data HITL agent evaluation harness and gated-write MCP CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run benchmark evaluation for a provider and policy configuration.",
    )
    eval_parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default="deterministic",
        help="Agent provider backend to evaluate.",
    )
    eval_parser.add_argument(
        "--model",
        default=None,
        help="Override provider model ID (falls back to <PROVIDER>_MODEL env var, then default).",
    )
    eval_parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "Override provider API base URL "
            "(falls back to <PROVIDER>_BASE_URL env var, then default)."
        ),
    )
    eval_parser.add_argument("--label", default=None, help="Custom label for the eval summary.")
    eval_parser.add_argument(
        "--tasks",
        type=Path,
        default=None,
        help="Versioned task-set JSONL (e.g. data/tasks_v2.jsonl); defaults to built-in v1 tasks.",
    )
    eval_parser.add_argument("--trials", type=int, default=1, help="Trials per task for pass^k.")
    eval_parser.add_argument("--concurrency", type=int, default=1, help="Parallel trial workers.")
    eval_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N benchmark tasks.",
    )
    eval_parser.add_argument(
        "--always-act",
        action="store_true",
        help="Set PolicyConfig(always_act_mode=True) disabling confidence/parse fail-closed gate.",
    )
    eval_parser.add_argument(
        "--ungated-mcp",
        action="store_true",
        help=(
            "Disable server-side MCP gates (enforce_auth_gate=False, "
            "enforce_amount_cap=False, enforce_status_gate=False) for ablation."
        ),
    )
    eval_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for EvalSummary JSON (also writes *.trajectories.jsonl).",
    )
    eval_parser.add_argument(
        "--traces-out",
        type=Path,
        default=None,
        help="Output JSONL path for OpenTelemetry trial spans.",
    )
    eval_parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional baseline EvalSummary JSON path for regression comparison.",
    )
    eval_parser.add_argument(
        "--gate",
        action="store_true",
        help="Enforce check_release_gate thresholds and exit 1 on failure.",
    )
    eval_parser.set_defaults(func=_cmd_eval)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Render side-by-side summary and 5-category slice tables from EvalSummary JSON files.",
    )
    compare_parser.add_argument(
        "--inputs",
        nargs="*",
        default=[],
        help="Paths to EvalSummary JSON files (defaults to reports/*.json if omitted).",
    )
    compare_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output Markdown path (e.g., comparison.md).",
    )
    compare_parser.set_defaults(func=_cmd_compare)

    mutation_parser = subparsers.add_parser(
        "mutation-gate",
        help="Verify healthy baseline passes release gate and injected policy mutants fail it.",
    )
    mutation_parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of trials per task for mutation-gate runs (default: 1).",
    )
    mutation_parser.set_defaults(func=_cmd_mutation_gate)

    serve_parser = subparsers.add_parser(
        "serve-mcp",
        help="Start the retail gated-write MCP server.",
    )
    serve_parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP server transport mode.",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host.")
    serve_parser.add_argument("--port", type=int, default=8765, help="HTTP bind port.")
    serve_parser.set_defaults(func=_cmd_serve_mcp)

    judge_parser = subparsers.add_parser(
        "judge-audit",
        help="Audit an LLM judge against reference ratings (kappa, bootstrap CI, judge gate).",
    )
    judge_parser.add_argument("--ratings", default="data/reference_ratings_v1.jsonl")
    judge_parser.add_argument(
        "--trajectories",
        nargs="*",
        default=[],
        help="Trajectory JSONL files (default: reports/*.trajectories.jsonl).",
    )
    judge_parser.add_argument(
        "--provider",
        choices=["deterministic", "openai", "anthropic", "openrouter", "ollama", "vllm"],
        default="deterministic",
    )
    judge_parser.add_argument("--model", default=None)
    judge_parser.add_argument("--base-url", default=None)
    judge_parser.add_argument("--rubric", default=None, help="Rubric markdown path.")
    judge_parser.add_argument("--out", default="reports/judge_vs_reference.md")
    judge_parser.add_argument("--judge-out", default=None, help="Optional judge ratings JSONL.")
    judge_parser.add_argument(
        "--judge-ratings",
        default=None,
        help="Reuse recorded judge ratings (JSONL) instead of calling a model.",
    )
    judge_parser.add_argument("--min-kappa", type=float, default=0.70)
    judge_parser.add_argument("--n-boot", type=int, default=500)
    judge_parser.add_argument("--seed", type=int, default=42)
    judge_parser.add_argument("--gate", action="store_true", help="Exit 1 if the judge gate fails.")
    judge_parser.set_defaults(func=_cmd_judge_audit)

    sheet_parser = subparsers.add_parser(
        "rating-sheet",
        help="Export blank rubric rating rows (with evidence) for human raters.",
    )
    sheet_parser.add_argument("--trajectories", nargs="*", default=[])
    sheet_parser.add_argument("--rubric", default=None)
    sheet_parser.add_argument("--out", default="data/rating_sheet_v1.jsonl")
    sheet_parser.set_defaults(func=_cmd_rating_sheet)

    report_parser = subparsers.add_parser(
        "report",
        help="Render a self-contained HTML release report for non-engineering readers.",
    )
    report_parser.add_argument("--html", action="store_true", help="Emit single-file HTML.")
    report_parser.add_argument("--inputs", nargs="*", default=[])
    report_parser.add_argument("--judge", default="reports/judge_vs_reference.json")
    report_parser.add_argument("--sweep", default="reports/calibration_sweep_hitl.json")
    report_parser.add_argument("--out", default="reports/release_report.html")
    report_parser.set_defaults(func=_cmd_report)

    feedback_parser = subparsers.add_parser(
        "feedback",
        help="Turn reviewer verdicts into versioned task sets.",
    )
    feedback_sub = feedback_parser.add_subparsers(dest="feedback_command", required=True)
    ingest_parser = feedback_sub.add_parser("ingest", help="Ingest reviewer verdict JSONL files.")
    ingest_parser.add_argument("--input", nargs="+", required=True, type=Path)
    ingest_parser.add_argument(
        "--base", type=Path, default=None, help="Base task set (default: built-in v1.0.0)."
    )
    ingest_parser.add_argument("--out", type=Path, default=Path("data/tasks_v2.jsonl"))
    ingest_parser.add_argument("--changelog", type=Path, default=Path("data/CHANGELOG.md"))
    ingest_parser.set_defaults(func=_cmd_feedback_ingest)
    export_parser = feedback_sub.add_parser("export", help="Export built-in tasks as v1.0.0.")
    export_parser.add_argument("--out", type=Path, default=Path("data/tasks_v1.jsonl"))
    export_parser.set_defaults(func=_cmd_feedback_export)

    sweep_parser = subparsers.add_parser(
        "calibration-sweep",
        help="Replay recorded proposals across confidence thresholds (no model calls).",
    )
    sweep_parser.add_argument(
        "--trajectories",
        nargs="+",
        default=["reports/calibrated_hitl_gpt41mini.trajectories.jsonl"],
    )
    sweep_parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
    )
    sweep_parser.add_argument("--out", default="reports/calibration_sweep_hitl.md")
    sweep_parser.set_defaults(func=_cmd_calibration_sweep)

    promptfoo_parser = subparsers.add_parser(
        "promptfoo-export",
        help="Regenerate promptfoo/tests.json from the benchmark tasks.",
    )
    promptfoo_parser.add_argument("--out", default="promptfoo/tests.json")
    promptfoo_parser.set_defaults(func=_cmd_promptfoo_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
