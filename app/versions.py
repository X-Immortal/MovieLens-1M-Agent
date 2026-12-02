"""Persist version selections and resolve immutable clean/experiment reports."""
from __future__ import annotations

import fcntl
import json
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

RUNTIME = Path(os.environ.get("RUNTIME_DIR", "/runtime"))
VersionKind = Literal["clean", "experiment", "graph"]


class VersionError(ValueError):
    pass


@dataclass(frozen=True)
class Selection:
    clean_task_id: str | None = None
    experiment_id: str | None = None
    graph_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    """Replace one JSON file atomically for readers in other worker processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class VersionStore:
    def __init__(self, root: Path = RUNTIME):
        self.root = root

    def report_path(self, kind: VersionKind, identifier: str) -> Path:
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identifier):
            raise VersionError("版本编号无效。")
        folder = {"clean": "datasets", "experiment": "experiments", "graph": "graphs"}[kind]
        return self.artifact_path(str(self.root / folder / identifier / "report.json"))

    def artifact_path(self, value: str) -> Path:
        path = Path(value)
        if value.startswith("/runtime/"):
            path = self.root / value.removeprefix("/runtime/")
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise VersionError("结果文件不在运行目录内。")
        return path

    @contextmanager
    def _locked(self):
        (self.root / "state").mkdir(parents=True, exist_ok=True)
        with (self.root / "state" / "versions.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def selection(self) -> Selection:
        path = self.root / "state" / "selection.json"
        if path.is_file():
            return Selection(**read_json(path))
        return Selection()

    def _report(self, kind: VersionKind, identifier: str) -> tuple[dict, Path]:
        path = self.report_path(kind, identifier)
        try:
            report = read_json(path)
        except (OSError, ValueError) as exc:
            raise VersionError("版本报告缺失或无法读取，请选择其他版本。") from exc
        field = {"clean": "task_id", "experiment": "experiment_id", "graph": "graph_id"}[kind]
        if report.get("status") != "completed" or report.get(field) != identifier:
            raise VersionError("所选版本尚未完成或报告编号不一致。")
        return report, path.parent

    def clean(self, task_id: str | None = None) -> dict:
        task_id = task_id if task_id is not None else self.selection().clean_task_id
        if task_id is None:
            raise VersionError("尚无清洗数据，请先执行 Hadoop 清洗。")
        report, directory = self._report("clean", task_id)
        try:
            for table in ("users", "movies", "ratings"):
                path = self.artifact_path(report["cleaning"][table]["clean_file"])
                if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
                    raise VersionError(f"所选清洗版本缺少自身的 {table}.dat 文件。")
            if not report["boundaries"]["T1_epoch"] or not report["boundaries"]["T2_epoch"]:
                raise VersionError("清洗报告没有登记 T1/T2。")
            if not report.get("cleaned_data_version") or not report.get("rule_version"):
                raise VersionError("清洗报告没有登记数据版本或规则版本。")
        except KeyError as exc:
            raise VersionError("清洗报告缺少数据版本、时间边界或文件信息。") from exc
        return report

    def experiment(self, experiment_id: str | None = None) -> tuple[dict, Path]:
        experiment_id = experiment_id if experiment_id is not None else self.selection().experiment_id
        if experiment_id is None:
            raise VersionError("尚未训练迭代二模型。请先运行实验训练。")
        report, directory = self._report("experiment", experiment_id)
        try:
            source = self.clean(report["source_task_id"])
            if any(report[key] != source[key] for key in ("cleaned_data_version", "rule_version", "boundaries")):
                raise VersionError("实验与其原始清洗报告的版本、规则或 T1/T2 不一致。")
            files = [f"tables/{name}.csv" for name in (
                "user_profiles", "user_snapshot_t1", "movie_snapshot_t1", "pair_snapshot_t1")]
            files += [item["model_file"] for item in report["classifiers"]["models"].values()]
            files += [item["assignments_file"] for item in report["analysis"]["clusters"].values()]
            for name, item in report["analysis"]["projections"].items():
                files.extend([item["coordinates_file"], f"models/{name}.joblib"])
            for name in files:
                path = directory / name
                if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
                    raise VersionError("实验文件不完整，请选择其他实验或重新训练。")
        except KeyError as exc:
            raise VersionError("实验报告缺少训练来源或模型文件信息。") from exc
        return report, directory

    def graph(self, graph_id: str | None = None) -> tuple[dict, Path]:
        graph_id = graph_id if graph_id is not None else self.selection().graph_id
        if graph_id is None:
            raise VersionError("尚未构建或选择知识图谱，请先在“分析资料”中构建图谱。")
        report, directory = self._report("graph", graph_id)
        try:
            source = report["source"]
            clean = self.clean(source["clean_task_id"])
            experiment, _ = self.experiment(source["experiment_id"])
            if (experiment["source_task_id"] != clean["task_id"]
                    or source["cleaned_data_version"] != clean["cleaned_data_version"]
                    or source["T1_epoch"] != clean["boundaries"]["T1_epoch"]
                    or source["T2"] != clean["boundaries"]["T2"]):
                raise VersionError("知识图谱与其来源清洗数据、实验或时间边界不一致。")
            for name in ("users.csv", "movies.csv", "genres.csv", "ratings.csv", "movie_genres.csv", "similar.csv"):
                path = directory / name
                if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
                    raise VersionError("知识图谱文件不完整，请重新构建或选择其他图谱。")
            if not report.get("validation", {}).get("ok", False):
                raise VersionError("知识图谱校验未通过，不能运行推荐、图挖掘与链接分析。")
        except KeyError as exc:
            raise VersionError("知识图谱报告缺少来源、校验或文件信息。") from exc
        return report, directory

    def choose(self, kind: VersionKind, identifier: str) -> Selection:
        self.report_path(kind, identifier)
        if kind == "clean":
            self.clean(identifier)
            field = "clean_task_id"
        elif kind == "experiment":
            self.experiment(identifier)
            field = "experiment_id"
        elif kind == "graph":
            self.graph(identifier)
            field = "graph_id"
        else:
            raise VersionError("请选择清洗数据、分析实验或知识图谱。")
        with self._locked():
            selection = replace(self.selection(), **{field: identifier})
            write_json(self.root / "state" / "selection.json", selection.to_dict())
        return selection

    def publish(self, kind: VersionKind, report: dict) -> None:
        """Register a completed run; select it only if that kind has no selection."""
        if report.get("status") != "completed":
            raise VersionError("只能登记已完成的清洗、实验或图谱。")
        field = {"clean": "task_id", "experiment": "experiment_id", "graph": "graph_id"}[kind]
        identifier = report[field]
        with self._locked():
            selection = self.selection()
            path = self.report_path(kind, identifier)
            if path.exists():
                raise VersionError("该版本已经登记，请使用新的任务编号。")
            write_json(path, report)
            if kind == "clean":
                if selection.clean_task_id is None:
                    selection = replace(selection, clean_task_id=identifier)
            elif kind == "experiment":
                if selection.experiment_id is None:
                    selection = replace(selection, experiment_id=identifier)
            elif selection.graph_id is None and report.get("validation", {}).get("ok", False):
                selection = replace(selection, graph_id=identifier)
            write_json(self.root / "state" / "selection.json", selection.to_dict())

    def reports(self, kind: VersionKind) -> list[dict]:
        folder = {"clean": "datasets", "experiment": "experiments", "graph": "graphs"}[kind]
        reports = []
        for path in sorted((self.root / folder).glob("*/report.json"), reverse=True):
            try:
                report, _ = self._report(kind, path.parent.name)
                reports.append(report)
            except VersionError:
                continue
        return reports


STORE = VersionStore()
