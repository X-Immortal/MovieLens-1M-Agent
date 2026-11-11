"""Version summaries and immutable download links for the analysis workspace."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from versions import Selection, VersionError, VersionStore


def created_at(identifier: str) -> str | None:
    try:
        return datetime.strptime(identifier.split("-")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).isoformat()
    except ValueError:
        return None


def clean_summary(report: dict) -> dict:
    return {"task_id": report["task_id"], "created_at": created_at(report["task_id"]),
            "data_version": report["cleaned_data_version"],
            "ratings": report["quality"]["summaries"]["after"]["ratings"]["total"],
            "boundaries": {key: report["boundaries"][key] for key in ("T1", "T2")},
            "split_counts": report["time_split"]["after"]}


def experiment_summary(report: dict) -> dict:
    return {"experiment_id": report["experiment_id"], "created_at": created_at(report["experiment_id"]),
            "source_task_id": report["source_task_id"], "data_version": report["cleaned_data_version"],
            "components": report["components"],
            "clusters": {name: item["n_clusters"] for name, item in report["analysis"]["clusters"].items()}}


def overview(store: VersionStore) -> dict:
    selection = store.selection()
    catalog = {"clean": [], "experiment": []}
    selected = {"clean": None, "experiment": None}
    for kind, identifier, summarise in (("clean", selection.clean_task_id, clean_summary),
                                        ("experiment", selection.experiment_id, experiment_summary)):
        for report in store.reports(kind):
            try:
                item = summarise(report)
                item_id = report["task_id" if kind == "clean" else "experiment_id"]
                item.update(available=True, error=None)
                try:
                    store.clean(item_id) if kind == "clean" else store.experiment(item_id)
                except VersionError as exc:
                    item.update(available=False, error=str(exc))
                catalog[kind].append(item)
                if item_id == identifier:
                    selected[kind] = item
            except KeyError:
                continue
    errors = []
    for kind, identifier, label in (("clean", selection.clean_task_id, "清洗数据"),
                                     ("experiment", selection.experiment_id, "分析实验")):
        if identifier and not selected[kind]:
            errors.append(f"所选{label}的报告已缺失，请重新选择。")
        elif selected[kind] and not selected[kind]["available"]:
            errors.append(selected[kind]["error"])
    return {"selection": selection.to_dict(), "versions": catalog,
            "quality": selected["clean"], "experiment": selected["experiment"],
            "model_ready": bool(selected["experiment"] and selected["experiment"]["available"]),
            "version_errors": errors}


def artifacts(store: VersionStore, selection: Selection) -> list[dict]:
    rows = []

    def add(kind: str, identifier: str, key: str, label: str, path: Path):
        if path.is_file() and path.resolve().is_relative_to(store.root.resolve()):
            rows.append({"id": key, "label": label, "filename": path.name,
                         "size": path.stat().st_size, "path": path,
                         "url": f"/api/artifacts/{kind}/{identifier}/{key}"})

    if selection.clean_task_id:
        try:
            report = store.clean(selection.clean_task_id)
            add("clean", report["task_id"], "hadoop-report", "清洗报告",
                store.report_path("clean", report["task_id"]))
            for name, label in (("users", "用户清洗数据"), ("movies", "电影清洗数据"), ("ratings", "评分清洗数据")):
                add("clean", report["task_id"], f"clean-{name}", label,
                    store.artifact_path(report["cleaning"][name]["clean_file"]))
        except VersionError:
            pass
    if selection.experiment_id:
        try:
            report, directory = store.experiment(selection.experiment_id)
            add("experiment", report["experiment_id"], "experiment-report", "实验报告", directory / "report.json")
            if report["source_task_id"] != selection.clean_task_id:
                add("experiment", report["experiment_id"], "source-report", "实验训练来源报告",
                    store.report_path("clean", report["source_task_id"]))
            for filename, label in (("user_profiles.csv", "用户画像"), ("kmeans_assignments.csv", "K-Means 用户分群"),
                                    ("agglomerative_assignments.csv", "层次聚类用户分群"),
                                    ("pca_coordinates.csv", "PCA 坐标"), ("truncated_svd_coordinates.csv", "SVD 坐标")):
                add("experiment", report["experiment_id"], filename, label, directory / "tables" / filename)
        except VersionError:
            pass
    return rows


def public_artifacts(store: VersionStore, selection: Selection) -> list[dict]:
    return [{key: value for key, value in row.items() if key != "path"} for row in artifacts(store, selection)]
