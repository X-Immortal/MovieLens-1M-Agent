"""Move the original runtime layout into datasets, experiments, jobs and state."""
from __future__ import annotations

from pathlib import Path

from versions import RUNTIME, Selection, VersionStore, read_json, write_json


def move(source: Path, target: Path) -> None:
    if not source.exists():
        return
    if target.exists():
        raise FileExistsError(f"迁移目标已存在：{target}；原文件保留在 {source}。")
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)


def migrate(root: Path = RUNTIME) -> None:
    store = VersionStore(root)
    archive = root / "archive" / "layout-v1"
    # Interrupted migrations retain the source indices until selection is saved.
    selection_path = root / "state" / "selection.json"
    if selection_path.is_file():
        selection = store.selection()
    else:
        clean = root / "latest_report.json"
        experiment = root / "latest_experiment.json"
        selection = Selection(read_json(clean).get("task_id") if clean.is_file() else None,
                              read_json(experiment).get("experiment_id") if experiment.is_file() else None)

    for run in sorted((root / "runs").glob("*")):
        if run.is_dir():
            move(run, root / "jobs" / run.name)
    if (root / "runs").is_dir():
        (root / "runs").rmdir()

    for report_path in (root / "jobs").glob("*/report.json"):
        report = read_json(report_path)
        if report.get("status") != "completed" or "cleaning" not in report:
            continue
        task_id = report["task_id"]
        dataset = store.report_path("clean", task_id).parent
        job = report_path.parent
        for table, details in report["cleaning"].items():
            source = job / "clean" / f"{table}.dat"
            move(source, dataset / f"{table}.dat")
            details["clean_file"] = str(dataset / f"{table}.dat")
            for suffix, field in (("rejected.jsonl", "reject_file"), ("conflicts.jsonl", "conflict_file"),
                                  ("duplicates.dat", "duplicate_file")):
                target = dataset / "rejected" / f"{table}.{suffix}"
                move(job / "clean" / f"{table}.{suffix}", target)
                details[field] = str(target)
        for name in ("clean", "quality_before", "quality_after", "quality_scores", "score_input.tsv"):
            move(job / name, job / "work" / name)
        report["execution"]["task_dir"] = str(job)
        report["execution"]["logs"] = str(job / "logs")
        write_json(store.report_path("clean", task_id), report)
        move(report_path, archive / f"clean-{task_id}.json")

    for report_path in (root / "experiments").glob("*/report.json"):
        directory = report_path.parent
        report = read_json(report_path)
        if report.get("status") != "completed":
            continue
        changed = False
        for pattern, folder in (("*.joblib", "models"), ("*.csv", "tables")):
            for path in directory.glob(pattern):
                move(path, directory / folder / path.name)
                changed = True
        for item in report["classifiers"]["models"].values():
            item["model_file"] = "models/" + Path(item["model_file"]).name
        for item in report["analysis"]["clusters"].values():
            item["assignments_file"] = "tables/" + Path(item["assignments_file"]).name
        for item in report["analysis"]["projections"].values():
            item["coordinates_file"] = "tables/" + Path(item["coordinates_file"]).name
        # Also finish a migration interrupted after files moved but before report replacement.
        if changed or report != read_json(report_path):
            backup = archive / f"experiment-{directory.name}.json"
            if not backup.exists():
                write_json(backup, read_json(report_path))
            write_json(report_path, report)
        move(directory / "status.json", root / "jobs" / directory.name / "status.json")

    if not selection_path.exists():
        if selection.clean_task_id:
            store.clean(selection.clean_task_id)
        if selection.experiment_id:
            store.experiment(selection.experiment_id)
        write_json(selection_path, selection.to_dict())
    for name in ("latest_report.json", "latest_experiment.json"):
        move(root / name, archive / name)
    for path in root.glob("regression-*"):
        move(path, root / "archive" / path.name)
    (root / ".gitkeep").unlink(missing_ok=True)


if __name__ == "__main__":
    migrate()
