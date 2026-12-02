"""Check version isolation, request snapshots, downloads and runtime migration."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import ml_experiment
import ml_tools
import pipeline
import web_server
from agent import MovieLensAgent
from migrate_runtime import migrate
from test_agent import ScriptedClient, call, calling, saying
from versions import VersionError, VersionStore, read_json, write_json
from workspace import overview


def clean_fixture(store, identifier):
    folder = store.report_path("clean", identifier).parent
    folder.mkdir(parents=True)
    cleaning = {}
    for name, content in (("users", "1::M::18::4::10000\n"), ("movies", "1::Test (2000)::Drama\n"),
                          ("ratings", "1::1::5::100\n")):
        path = folder / f"{name}.dat"
        path.write_text(content)
        cleaning[name] = {"clean_file": str(path)}
    report = {"status": "completed", "task_id": identifier, "cleaned_data_version": f"clean-{identifier}",
              "rule_version": "default-v1", "boundaries": {"T1_epoch": 100, "T2_epoch": 200, "T1": "a", "T2": "b"},
              "cleaning": cleaning, "quality": {"summaries": {"after": {name: {"total": 1} for name in cleaning}}},
              "time_split": {"after": {"train": 1, "validation": 0, "test": 0}}}
    store.publish("clean", report)
    return report


def experiment_fixture(store, identifier, source, score=0.75):
    folder = store.report_path("experiment", identifier).parent
    models = {name: {"model_file": f"models/{name}.joblib", "test": {"f1": score}}
              for name in ("logistic_regression", "decision_tree")}
    clusters = {name: {"assignments_file": f"tables/{name}_assignments.csv", "n_clusters": 4, "silhouette": 0.1}
                for name in ("kmeans", "agglomerative")}
    projections = {name: {"coordinates_file": f"tables/{name}_coordinates.csv", "components": 2}
                   for name in ("pca", "truncated_svd")}
    files = [f"tables/{name}.csv" for name in ("user_profiles", "user_snapshot_t1", "movie_snapshot_t1", "pair_snapshot_t1")]
    files += [item["model_file"] for item in models.values()]
    files += [item["assignments_file"] for item in clusters.values()]
    for name, item in projections.items():
        files += [item["coordinates_file"], f"models/{name}.joblib"]
    for name in files:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test artifact")
    report = {"status": "completed", "experiment_id": identifier, "source_task_id": source["task_id"],
              **{key: source[key] for key in ("cleaned_data_version", "rule_version", "boundaries")},
              "components": 2, "classifiers": {"models": models, "split_counts": source["time_split"]["after"],
                                               "feature_columns": []},
              "analysis": {"clusters": clusters, "projections": projections}}
    store.publish("experiment", report)
    return report


def graph_fixture(store, identifier, clean, exp, *, validation_ok=True, min_support=5):
    folder = store.report_path("graph", identifier).parent
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("users.csv", "movies.csv", "genres.csv", "ratings.csv", "movie_genres.csv", "similar.csv"):
        (folder / name).write_text("col\n1\n", encoding="utf-8")
    report = {
        "status": "completed",
        "graph_id": identifier,
        "built_at": "2026-12-02T00:00:00Z",
        "source": {
            "clean_task_id": clean["task_id"],
            "cleaned_data_version": clean["cleaned_data_version"],
            "rule_version": clean["rule_version"],
            "experiment_id": exp["experiment_id"],
            "T1": clean["boundaries"]["T1"],
            "T1_epoch": clean["boundaries"]["T1_epoch"],
            "T2": clean["boundaries"]["T2"],
        },
        "config": {"high_rating": 4, "min_support": min_support, "top_k": 20, "similarity": "jaccard"},
        "counts": {"nodes": 10, "edges": 20},
        "coverage": {"movies_with_genre": 1.0},
        "validation": {"ok": validation_ok, "checks": [{"name": "test", "ok": validation_ok, "detail": "ok"}]},
    }
    store.publish("graph", report)
    return report


class VersionFixture(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.store = VersionStore(self.root)
        self.clean_a = clean_fixture(self.store, "20260101T000000Z-aaaaaaaa")
        self.exp_a = experiment_fixture(self.store, "20260102T000000Z-aaaaaaaa", self.clean_a)


class VersionTests(VersionFixture):
    def test_new_clean_and_training_preserve_selection_and_old_results(self):
        before = self.store.selection()
        clean_b = clean_fixture(self.store, "20260201T000000Z-bbbbbbbb")
        exp_b = experiment_fixture(self.store, "20260202T000000Z-bbbbbbbb", clean_b, 0.85)
        self.assertEqual(self.store.selection(), before)
        self.store.choose("clean", clean_b["task_id"])
        with patch.object(ml_tools, "STORE", self.store):
            old = ml_tools.execute_tool("decision_tree", {"mode": "metrics"}, selection=self.store.selection())
            self.assertEqual(old["data_version"], self.clean_a["cleaned_data_version"])
            self.assertEqual(old["test"]["f1"], 0.75)
            self.store.choose("experiment", exp_b["experiment_id"])
            new = ml_tools.execute_tool("decision_tree", {"mode": "metrics"}, selection=self.store.selection())
            self.assertEqual(new["test"]["f1"], 0.85)
            self.store.choose("experiment", self.exp_a["experiment_id"])
            self.assertTrue(overview(self.store)["model_ready"])
        self.assertEqual(VersionStore(self.root).selection().clean_task_id, clean_b["task_id"])

    def test_classifier_reads_its_own_clean_tables(self):
        clean_b = clean_fixture(self.store, "clean-b")
        self.store.choose("clean", clean_b["task_id"])
        ml_tools._reference_tables.cache_clear()
        with patch.object(ml_tools, "STORE", self.store), patch.object(ml_tools, "read_clean", return_value=(None, "users", "movies")) as read:
            self.assertEqual(ml_tools._reference_tables(self.exp_a["source_task_id"]), ("users", "movies"))
            self.assertEqual(read.call_args.args[0]["task_id"], self.clean_a["task_id"])
        ml_tools._reference_tables.cache_clear()

    def test_invalid_selection_preserves_previous_state(self):
        before = self.store.selection()
        for identifier in ("../outside", "/etc/passwd", "missing", None):
            with self.subTest(identifier=identifier), self.assertRaises(VersionError):
                self.store.choose("clean", identifier)
        damaged = copy.deepcopy(self.exp_a)
        damaged["boundaries"]["T1_epoch"] = 1
        write_json(self.store.report_path("experiment", damaged["experiment_id"]), damaged)
        with self.assertRaisesRegex(VersionError, "不一致"):
            self.store.choose("experiment", damaged["experiment_id"])
        self.assertEqual(self.store.selection(), before)
        self.assertFalse(overview(self.store)["model_ready"])

    def test_missing_files_are_visible_but_not_selectable(self):
        path = self.store.report_path("experiment", self.exp_a["experiment_id"]).parent / "models/decision_tree.joblib"
        path.unlink()
        view = overview(self.store)
        self.assertFalse(view["versions"]["experiment"][0]["available"])
        self.assertTrue(view["version_errors"])
        with self.assertRaisesRegex(VersionError, "不完整"):
            self.store.choose("experiment", self.exp_a["experiment_id"])
        # A missing selected artifact must not prevent the UI from starting again.
        migrate(self.root)

    def test_agent_keeps_request_selection_through_multiple_tool_rounds(self):
        original = self.store.selection()
        clean_b = clean_fixture(self.store, "clean-b")
        exp_b = experiment_fixture(self.store, "exp-b", clean_b, 0.9)
        client = ScriptedClient(calling(call("decision_tree", {"mode": "metrics"})),
                                calling(call("logistic_regression", {"mode": "metrics"}, "next")), saying("完成"))
        execute = ml_tools.execute_tool
        def switch_during_query(name, arguments, **kwargs):
            self.store.choose("experiment", exp_b["experiment_id"])
            return execute(name, arguments, **kwargs)
        with patch.object(ml_tools, "STORE", self.store), patch("agent.execute_tool", side_effect=switch_during_query):
            result = MovieLensAgent(client).run("比较两个模型", selection=original)
        self.assertEqual({item["experiment_id"] for item in result["results"]}, {self.exp_a["experiment_id"]})
        self.assertIn(original.experiment_id, client.requests[0][0][0]["content"])

    def test_training_uses_explicit_source_and_preserves_current_experiment(self):
        clean_b = clean_fixture(self.store, "clean-b")
        original = self.store.selection()
        def change_selection(*args):
            self.store.choose("clean", clean_b["task_id"])
            return self.exp_a["classifiers"]
        with patch.object(ml_experiment, "STORE", self.store), patch.object(ml_experiment, "RUNTIME", self.root), \
             patch.object(ml_experiment, "read_clean", return_value=(None, None, None)) as read, \
             patch.object(ml_experiment, "split_ratings", return_value=(None, None, None)), \
             patch.object(ml_experiment, "train_classifiers", side_effect=change_selection), \
             patch.object(ml_experiment, "train_segments", return_value=self.exp_a["analysis"]):
            result = ml_experiment.run_experiment(clean_task_id=self.clean_a["task_id"])
        self.assertEqual(read.call_args.args[0]["task_id"], self.clean_a["task_id"])
        self.assertEqual(result["source_task_id"], self.clean_a["task_id"])
        self.assertEqual(self.store.selection().experiment_id, original.experiment_id)

    def test_legacy_migration_preserves_files_and_repeated_startup(self):
        clean_id, exp_id = self.clean_a["task_id"], self.exp_a["experiment_id"]
        dataset = self.store.report_path("clean", clean_id).parent
        experiment = self.store.report_path("experiment", exp_id).parent
        legacy = self.root / "runs" / clean_id
        legacy.parent.mkdir()
        dataset.rename(legacy)
        (legacy / "clean").mkdir()
        report = read_json(legacy / "report.json")
        for table, item in report["cleaning"].items():
            path = legacy / "clean" / f"{table}.dat"
            (legacy / f"{table}.dat").rename(path)
            item["clean_file"] = str(path)
        report["execution"] = {"task_dir": str(legacy), "logs": str(legacy / "logs")}
        write_json(legacy / "report.json", report)
        write_json(self.root / "latest_report.json", report)
        for directory in (experiment / "models", experiment / "tables"):
            for path in directory.iterdir():
                path.rename(experiment / path.name)
            directory.rmdir()
        original = read_json(experiment / "report.json")
        for group, field in ((original["classifiers"]["models"], "model_file"),
                             (original["analysis"]["clusters"], "assignments_file"),
                             (original["analysis"]["projections"], "coordinates_file")):
            for item in group.values():
                item[field] = Path(item[field]).name
        write_json(experiment / "report.json", original)
        write_json(self.root / "latest_experiment.json", {"experiment_id": exp_id, "report": str(experiment / "report.json")})
        (self.root / "state" / "selection.json").unlink()
        def hashes():
            return sorted(hashlib.sha256(path.read_bytes()).hexdigest() for path in self.root.rglob("*")
                          if path.is_file() and path.suffix in (".dat", ".csv", ".joblib"))
        before = hashes()
        migrate(self.root)
        self.assertEqual(hashes(), before)
        self.assertEqual(self.store.experiment()[0]["source_task_id"], clean_id)
        self.assertEqual(self.store.report_path("clean", clean_id).stat().st_mode & 0o777, 0o644)
        files = {str(path): (path.stat().st_mtime_ns, path.read_bytes()) for path in self.root.rglob("*") if path.is_file()}
        migrate(self.root)
        self.assertEqual(files, {str(path): (path.stat().st_mtime_ns, path.read_bytes()) for path in self.root.rglob("*") if path.is_file()})

    def test_graph_versions_preserve_selection_and_reject_invalid(self):
        g1 = graph_fixture(self.store, "kg-20260103T000000Z-11111111", self.clean_a, self.exp_a, min_support=5)
        self.assertEqual(self.store.selection().graph_id, g1["graph_id"])
        g2 = graph_fixture(self.store, "kg-20260103T000000Z-22222222", self.clean_a, self.exp_a, min_support=10)
        self.assertEqual(self.store.selection().graph_id, g1["graph_id"])
        g_bad = graph_fixture(self.store, "kg-20260103T000000Z-33333333", self.clean_a, self.exp_a, validation_ok=False)
        view = overview(self.store)
        self.assertTrue(view["graph_ready"])
        self.assertEqual(len(view["versions"]["graph"]), 3)
        by_id = {item["graph_id"]: item for item in view["versions"]["graph"]}
        self.assertFalse(by_id[g_bad["graph_id"]]["available"])
        with self.assertRaisesRegex(VersionError, "校验未通过"):
            self.store.choose("graph", g_bad["graph_id"])
        self.store.choose("graph", g2["graph_id"])
        self.assertEqual(self.store.selection().graph_id, g2["graph_id"])


class TrainingStorageTests(VersionFixture):
    def test_new_cleaning_separates_reusable_data_and_job_intermediates(self):
        before = self.store.selection()
        inputs = {name: self.root / "input" / f"{name}.dat" for name in ("users", "movies", "ratings")}
        for path in inputs.values():
            path.parent.mkdir(exist_ok=True)
            path.write_text("one record\n")
        def streaming(name, input_path, output_path, mapper, reducer, log_dir):
            output_path.mkdir(parents=True)
            if name.startswith("clean_"):
                line = "DATA\tone record\n"
            elif name == "quality_scores":
                line = "scores\t" + json.dumps({"before": {}, "after": {}, "delta": {}})
            else:
                line = "summary\t" + json.dumps({"total": 1, "train": 1, "validation": 0, "test": 0})
            (output_path / "part-00000").write_text(line)
        with patch.object(pipeline, "RUNTIME_DIR", self.root), patch.object(pipeline, "TABLE_FILES", inputs), \
             patch.object(pipeline, "_streaming_job", side_effect=streaming):
            report = pipeline.run_pipeline("执行默认规则清洗")
        self.assertEqual(self.store.selection(), before)
        self.assertTrue(self.store.report_path("clean", report["task_id"]).is_file())
        self.assertTrue((self.root / "jobs" / report["task_id"] / "work" / "quality_scores" / "part-00000").is_file())
        for item in report["cleaning"].values():
            self.assertTrue(Path(item["clean_file"]).is_relative_to(self.root / "datasets"))
        self.assertEqual(self.store.clean(report["task_id"])["status"], "completed")

    def test_new_models_and_tables_can_be_selected_and_queried(self):
        source = clean_fixture(self.store, "training-fixture")
        folder = self.store.report_path("clean", source["task_id"]).parent
        (folder / "users.dat").write_text("".join(f"{user}::{'M' if user % 2 else 'F'}::18::4::10000\n" for user in range(1, 41)))
        (folder / "movies.dat").write_text("1::One (1995)::Drama\n2::Two (1998)::Comedy\n3::Three (2000)::Drama|Comedy\n")
        rows = [f"{user}::{movie}::{1 + ((user * movie + tick) % 5)}::{tick}\n"
                for tick in (10, 20, 30, 40, 50, 60, 150, 250) for user in range(1, 41) for movie in (1, 2, 3)]
        (folder / "ratings.dat").write_text("".join(rows))
        for table, count in (("users", 40), ("movies", 3), ("ratings", len(rows))):
            source["quality"]["summaries"]["after"][table]["total"] = count
        source["time_split"]["after"] = {"train": 720, "validation": 120, "test": 120}
        write_json(self.store.report_path("clean", source["task_id"]), source)
        with patch.object(ml_experiment, "STORE", self.store), patch.object(ml_experiment, "RUNTIME", self.root), \
             patch.object(ml_tools, "STORE", self.store):
            result = ml_experiment.run_experiment(cluster_k=4, clean_task_id=source["task_id"])
            self.store.choose("experiment", result["experiment_id"])
            self.assertEqual(ml_tools.logistic_regression(1, 1)["experiment_id"], result["experiment_id"])
            self.assertEqual(ml_tools.decision_tree(1, 1)["data_version"], source["cleaned_data_version"])
            for name in ("kmeans", "agglomerative", "pca", "truncated_svd"):
                self.assertEqual(ml_tools.TOOLS[name]()["status"], "completed")
        ml_tools._reference_tables.cache_clear()

    def test_mixed_utf8_and_latin1_movies_preserve_accents(self):
        mixed = (
            "1741::Midaq Alley (Callejón de los milagros, El) (1995)::Drama\n".encode("latin-1")
            + "332::Léon / Amélie (1994)::Horror|Sci-Fi\n".encode("utf-8")
        )
        with TemporaryDirectory() as temporary:
            part_dir = Path(temporary) / "part"
            part_dir.mkdir()
            (part_dir / "part-00000").write_bytes(b"DATA\t" + mixed.replace(b"\n", b"\nDATA\t", 1))
            decoded = [line.rstrip("\n") for line in pipeline._part_lines(part_dir)]
            self.assertEqual(decoded, [
                "DATA\t1741::Midaq Alley (Callejón de los milagros, El) (1995)::Drama",
                "DATA\t332::Léon / Amélie (1994)::Horror|Sci-Fi",
            ])
            jobs = Path(__file__).resolve().parent / "hadoop_jobs"
            mapped = subprocess.run(
                [sys.executable, str(jobs / "clean_mapper.py"), "--table", "movies"],
                input=mixed, capture_output=True, check=True,
            )
            reduced = subprocess.run(
                [sys.executable, str(jobs / "clean_reducer.py")],
                input=b"".join(sorted(mapped.stdout.splitlines(keepends=True))),
                capture_output=True, check=True,
            )
            out_lines = [line for line in reduced.stdout.decode("utf-8").splitlines() if line.startswith("DATA\t")]
            self.assertEqual(sorted(out_lines), sorted([
                "DATA\t1741::Midaq Alley (Callejón de los milagros, El) (1995)::Drama",
                "DATA\t332::Léon / Amélie (1994)::Horror|Sci-Fi",
            ]))


class VersionHTTPTests(VersionFixture):
    def setUp(self):
        super().setUp()
        self.sessions = self.root / "sessions"
        self.sessions.mkdir()
        for patcher in (patch.object(web_server, "STORE", self.store), patch.object(web_server, "SESSIONS", self.sessions),
                        patch.dict(web_server.JOBS, {}, clear=True), patch.object(web_server.Handler, "log_message", lambda *a: None)):
            patcher.start(); self.addCleanup(patcher.stop)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), web_server.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        self.server.shutdown(); self.thread.join(); self.server.server_close()

    def request(self, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.server.server_port}" + path,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=3)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            return response.code, json.load(response)

    def test_selection_download_and_training_source_over_http(self):
        _, initial = self.request("/api/bootstrap")
        download = next(item["url"] for item in initial["artifacts"] if item["id"] == "hadoop-report")
        clean_b = clean_fixture(self.store, "clean-b")
        self.assertEqual(self.request("/api/selection", {"kind": "clean", "id": clean_b["task_id"]})[0], 200)
        self.assertEqual(self.request(download)[1]["task_id"], self.clean_a["task_id"])
        self.assertTrue(self.request("/api/bootstrap")[1]["model_ready"])
        self.assertEqual(self.request("/api/selection", {"kind": "clean", "id": "../other"})[0], 400)
        with patch.object(web_server.POOL, "submit") as submit:
            status, _ = self.request("/api/train", {"clean_task_id": self.clean_a["task_id"]})
            self.assertEqual(status, 202)
            self.assertEqual(submit.call_args.args[2], self.clean_a["task_id"])
            self.assertEqual(self.request("/api/train", {"clean_task_id": "missing"})[0], 400)
            g1 = graph_fixture(self.store, "kg-20260103T000000Z-aaaaaaaa", self.clean_a, self.exp_a)
            self.assertEqual(self.request("/api/graph/build", {"high_rating": 4, "min_support": 8, "top_k": 15})[0], 400)
            status, _ = self.request("/api/graph/build", {
                "clean_task_id": self.clean_a["task_id"],
                "experiment_id": self.exp_a["experiment_id"],
                "high_rating": 4, "min_support": 8, "top_k": 15,
            })
            self.assertEqual(status, 202)
            self.assertEqual(submit.call_args.args[-3:], (4, 8, 15))
            self.assertEqual(self.request("/api/graph/build", {"high_rating": 9})[0], 400)
            self.assertEqual(self.request("/api/selection", {"kind": "graph", "id": g1["graph_id"]})[0], 200)
            _, boot = self.request("/api/bootstrap")
            graph_report_url = next(item["url"] for item in boot["artifacts"] if item["id"] == "graph-report")
            self.assertEqual(self.request(graph_report_url)[1]["graph_id"], g1["graph_id"])
            session_id = "a" * 32
            web_server.save_session({"id": session_id, "messages": []})
            status, _ = self.request(f"/api/sessions/{session_id}/messages", {"content": "查看指标"})
            self.assertEqual(status, 202)
            self.assertEqual(submit.call_args.args[-1], self.store.selection())

    def test_failed_training_keeps_details_in_downloadable_log(self):
        web_server.JOBS["failed"] = {"state": "running"}
        with patch.object(web_server, "RUNTIME", self.root), patch.object(web_server.subprocess, "run", return_value=SimpleNamespace(
                returncode=1, stdout="", stderr="ValueError: test training failure")):
            web_server.do_train("failed", self.clean_a["task_id"], "failed-training")
            job = web_server.JOBS["failed"]
            self.assertEqual(job["state"], "failed")
            self.assertNotIn("ValueError", job["error"])
            with urllib.request.urlopen(f"http://127.0.0.1:{self.server.server_port}" + job["log_url"]) as response:
                self.assertIn(b"test training failure", response.read())


if __name__ == "__main__":
    unittest.main()
