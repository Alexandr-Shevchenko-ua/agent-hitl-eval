"""Reviewer feedback -> versioned benchmark task sets (`tasks_v1.jsonl` -> `tasks_v2.jsonl`).

A reviewer verdict either confirms a trajectory (`approve`) or rejects it (`reject`) with a reason
and, optionally, a new regression case derived from an existing task. Rejections with a case become
new tasks tagged `source=reviewer_feedback` with full provenance; the dataset version is bumped with
semantic versioning and a human-readable changelog entry is written.

Versioning rule: any added or relabelled task changes the score scale, so results are not
comparable across versions -> MAJOR bump. Feedback that changes no task -> PATCH bump.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from agent_hitl_eval.contracts import BenchmarkTask
from agent_hitl_eval.store import RetailStore
from agent_hitl_eval.tasks import get_benchmark_tasks

BASE_DATASET_VERSION = "1.0.0"
_TASK_FIELDS = set(BenchmarkTask.model_fields)


class ReviewerVerdict(BaseModel):
    """One reviewer decision on one trajectory."""

    model_config = ConfigDict(extra="forbid")

    feedback_id: str
    reviewer_id: str
    reviewed_at: str
    base_task_id: str
    verdict: Literal["approve", "reject"]
    reason: str = ""
    trajectory_id: str | None = None
    new_task: dict[str, Any] | None = None


@dataclass
class VersionedTaskSet:
    version: str
    tasks: list[BenchmarkTask]
    records: list[dict[str, Any]] = field(default_factory=list)


def bump_version(version: str, part: Literal["major", "minor", "patch"]) -> str:
    major, minor, patch = (int(x) for x in version.split("."))
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _task_record(task: BenchmarkTask, version: str, source: str, provenance: dict | None) -> dict:
    record: dict[str, Any] = task.model_dump(mode="json")
    record["source"] = source
    record["dataset_version"] = version
    if provenance:
        record["provenance"] = provenance
    return record


def builtin_task_set() -> VersionedTaskSet:
    tasks = get_benchmark_tasks()
    return VersionedTaskSet(
        version=BASE_DATASET_VERSION,
        tasks=tasks,
        records=[_task_record(t, BASE_DATASET_VERSION, "benchmark_v1", None) for t in tasks],
    )


def load_task_set(path: str | Path) -> VersionedTaskSet:
    """Load a versioned task JSONL; metadata fields are stripped before validation."""
    records = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Empty task set: {path}")
    versions = {str(r.get("dataset_version", BASE_DATASET_VERSION)) for r in records}
    if len(versions) != 1:
        raise ValueError(f"Task set {path} mixes dataset versions: {sorted(versions)}")
    tasks = [
        BenchmarkTask.model_validate({k: v for k, v in r.items() if k in _TASK_FIELDS})
        for r in records
    ]
    return VersionedTaskSet(version=versions.pop(), tasks=tasks, records=records)


def write_task_set(task_set: VersionedTaskSet, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in task_set.records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_verdicts(paths: Sequence[str | Path]) -> list[ReviewerVerdict]:
    verdicts: list[ReviewerVerdict] = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                verdicts.append(ReviewerVerdict.model_validate_json(line))
    return verdicts


def _validate_against_world(task: BenchmarkTask) -> None:
    """New cases must reference seeded customers/orders so the SQLite verifier can grade them."""
    store = RetailStore()
    try:
        if store.get_customer(task.user_id) is None:
            raise ValueError(f"{task.task_id}: unknown user_id {task.user_id!r}")
        for key in ("order_status", "shipping_address"):
            mapping = task.expected_db_assertions.get(key)
            if isinstance(mapping, dict):
                for order_id in mapping:
                    if store.get_order(str(order_id)) is None:
                        raise ValueError(f"{task.task_id}: unknown order_id {order_id!r}")
    finally:
        store.close()


@dataclass
class IngestResult:
    task_set: VersionedTaskSet
    previous_version: str
    added: list[tuple[BenchmarkTask, ReviewerVerdict]]
    unchanged: list[ReviewerVerdict]
    skipped: list[tuple[ReviewerVerdict, str]]


def ingest_feedback(
    base: VersionedTaskSet,
    verdicts: Sequence[ReviewerVerdict],
) -> IngestResult:
    """Turn reviewer verdicts into a new dataset version (pure, no file I/O)."""
    existing = {t.task_id: t for t in base.tasks}
    seen_feedback: set[str] = set()
    added: list[tuple[BenchmarkTask, ReviewerVerdict]] = []
    unchanged: list[ReviewerVerdict] = []
    skipped: list[tuple[ReviewerVerdict, str]] = []

    for verdict in verdicts:
        if verdict.feedback_id in seen_feedback:
            skipped.append((verdict, "duplicate feedback_id"))
            continue
        seen_feedback.add(verdict.feedback_id)
        base_task = existing.get(verdict.base_task_id)
        if base_task is None:
            skipped.append((verdict, f"unknown base_task_id {verdict.base_task_id!r}"))
            continue
        if verdict.verdict == "approve" or not verdict.new_task:
            unchanged.append(verdict)
            continue
        overrides = dict(verdict.new_task)
        unknown = sorted(set(overrides) - _TASK_FIELDS)
        if unknown:
            skipped.append((verdict, f"unknown task fields {unknown}"))
            continue
        overrides.setdefault("task_id", f"{base_task.task_id}-{verdict.feedback_id}")
        overrides.setdefault("policy_note", verdict.reason)
        merged = {**base_task.model_dump(mode="json"), **overrides}
        try:
            task = BenchmarkTask.model_validate(merged)
            _validate_against_world(task)
        except Exception as exc:
            skipped.append((verdict, f"invalid task: {exc}"))
            continue
        if task.task_id in existing:
            skipped.append((verdict, f"task_id {task.task_id!r} already exists"))
            continue
        existing[task.task_id] = task
        added.append((task, verdict))

    new_version = bump_version(base.version, "major" if added else "patch")
    records = [{**r, "dataset_version": new_version} for r in base.records]
    for task, verdict in added:
        records.append(
            _task_record(
                task,
                new_version,
                "reviewer_feedback",
                {
                    "feedback_id": verdict.feedback_id,
                    "reviewer_id": verdict.reviewer_id,
                    "reviewed_at": verdict.reviewed_at,
                    "trajectory_id": verdict.trajectory_id,
                    "derived_from": verdict.base_task_id,
                    "reason": verdict.reason,
                },
            )
        )
    task_set = VersionedTaskSet(
        version=new_version,
        tasks=[*base.tasks, *(t for t, _ in added)],
        records=records,
    )
    return IngestResult(task_set, base.version, added, unchanged, skipped)


def render_changelog_entry(result: IngestResult, sources: Sequence[str], date: str | None = None):
    day = date or datetime.now(UTC).date().isoformat()
    n_before = len(result.task_set.tasks) - len(result.added)
    lines = [
        f"## [{result.task_set.version}] - {day}",
        "",
        f"- Base version `{result.previous_version}` ({n_before} tasks) -> "
        f"`{result.task_set.version}` ({len(result.task_set.tasks)} tasks).",
        f"- Feedback sources: {', '.join(f'`{s}`' for s in sources)}.",
        "",
    ]
    if result.added:
        lines += ["### Added (`source=reviewer_feedback`)", ""]
        for task, verdict in result.added:
            lines.append(
                f"- `{task.task_id}` ({task.category.value}, expected "
                f"`{task.expected_action.value}`) from `{verdict.base_task_id}`: {verdict.reason} "
                f"(`{verdict.feedback_id}`, reviewer `{verdict.reviewer_id}`)"
            )
        lines.append("")
    if result.unchanged:
        lines += ["### Reviewed without dataset change", ""]
        for verdict in result.unchanged:
            lines.append(
                f"- `{verdict.feedback_id}` {verdict.verdict} on `{verdict.base_task_id}`"
                + (f": {verdict.reason}" if verdict.reason else "")
            )
        lines.append("")
    if result.skipped:
        lines += ["### Skipped", ""]
        lines.extend(f"- `{v.feedback_id}`: {why}" for v, why in result.skipped)
        lines.append("")
    return "\n".join(lines)


def append_changelog(path: str | Path, entry: str) -> None:
    """Insert the newest entry right below the changelog header (keep-a-changelog style)."""
    out = Path(path)
    header = (
        "# Task Dataset Changelog\n\n"
        "Versioned benchmark task sets. MAJOR = tasks added or relabelled (scores not comparable "
        "across versions); PATCH = reviewed without task changes.\n\n"
    )
    body = ""
    if out.exists():
        text = out.read_text(encoding="utf-8")
        body = text[len(header) :] if text.startswith(header) else text
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + entry.rstrip() + "\n\n" + body.lstrip(), encoding="utf-8")
