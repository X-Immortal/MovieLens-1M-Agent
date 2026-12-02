"""迭代三：知识图谱与三类任务工具的回归检查。"""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import pandas as pd

from kg import graph_summary
from kg_tools import (KG_TOOL_TASKS, ToolError, _context, _data, _mine_hierarchical, _mine_kmeans,
                      _mine_louvain, _pagerank, _random_walk, graph_neighbors, graph_status,
                      recommend_ii, recommend_uu)
from ml_tools import TOOL_DEFINITIONS, ToolError as RegistryToolError, execute_tool
from versions import STORE, Selection, VersionError


class GraphStatusTests(unittest.TestCase):
    def test_graph_is_built_and_valid(self):
        status = graph_status()
        self.assertTrue(status["available"], status.get("reason"))
        self.assertTrue(status["validation"]["ok"])
        self.assertTrue(status["matches_selection"])
        self.assertGreater(status["counts"]["nodes"], 1000)
        self.assertGreater(status["counts"]["ratings"], 100000)

    def test_graph_summary_has_provenance(self):
        report, _ = _context()
        summary = graph_summary(report)
        self.assertEqual(summary["source"]["clean_task_id"], report["source"]["clean_task_id"])
        self.assertTrue(summary["source"]["T1"])
        self.assertEqual(summary["builder_version"], "kg-builder-v1")

    def test_unknown_user_is_rejected(self):
        with self.assertRaises(ToolError):
            recommend_uu(99999999, 5)

    def test_graph_users_include_profiles_and_clean_projection_columns(self):
        report, directory = _context()
        users = pd.read_csv(directory / "users.csv", nrows=5)
        for col in ("overall_mean", "rating_count", "ClusterKMeans", "PCA1", "PCA2", "SVD1", "SVD2"):
            self.assertIn(col, users.columns)
        self.assertNotIn("PCA3", users.columns)
        self.assertNotIn("SVD3", users.columns)
        self.assertAlmostEqual(report["coverage"]["users_with_projection"], report["coverage"]["users_with_cluster"], places=4)
        self.assertLess(report["coverage"]["users_with_projection"], 1.0)

    def test_cold_start_known_user_message(self):
        report, directory = _context()
        data = _data(report["graph_id"], str(directory))
        cold_users = sorted(data["known_users"] - set(data["user_items"]))
        self.assertTrue(cold_users)
        with self.assertRaises(ToolError) as ctx:
            recommend_uu(cold_users[0], 5)
        self.assertIn("训练期没有评分记录", str(ctx.exception))


class RecommendationTests(unittest.TestCase):
    def test_uucf_evidence(self):
        result = recommend_uu(1, 5)
        self.assertEqual(result["algorithm"], "uucf")
        self.assertEqual(len(result["items"]), 5)
        for item in result["items"]:
            self.assertTrue(item["evidence"])
            self.assertTrue(0 <= item["score"] <= 5)

    def test_iicf_evidence(self):
        result = recommend_ii(1, 5)
        self.assertEqual(result["algorithm"], "iicf")
        self.assertEqual(len(result["items"]), 5)
        for item in result["items"]:
            self.assertTrue(item["evidence"])
            self.assertIn("user_rating", item["evidence"][0])

    def test_limit_is_respected(self):
        self.assertEqual(len(recommend_uu(1, 3)["items"]), 3)

    def test_uucf_params_and_exclude_genres_case_insensitive(self):
        result = recommend_uu(1, 5, ["horror"])
        self.assertEqual(result["params"]["k_neighbors"], 50)
        self.assertEqual(result["params"]["exclude_genres"], ["Horror"])
        for item in result["items"]:
            self.assertNotIn("Horror", item["genres"])
        evaluation = result["metrics"].get("evaluation", {})
        self.assertIn("validation", evaluation)
        self.assertIn("test", evaluation)
        self.assertGreater(evaluation["validation"]["matched"], 100)

    def test_iicf_evidence_marks_graph_similarity_accurately(self):
        report, directory = _context()
        data = _data(report["graph_id"], str(directory))
        result = recommend_ii(1, 5)
        self.assertEqual(result["params"]["top_k_similar"], 10)
        for item in result["items"]:
            for ev in item["evidence"]:
                edge = ev["path"][1]
                pair = (ev["movie_id"], item["movie_id"])
                if ev["in_similarity_graph"]:
                    self.assertEqual(edge["relation"], "SIMILAR")
                    self.assertIn(pair, data["similar_weights"])
                else:
                    self.assertEqual(edge["relation"], "CO_RATED")
                    self.assertNotIn(pair, data["similar_weights"])


class MiningTests(unittest.TestCase):
    def test_louvain(self):
        report, directory = _context()
        result = _mine_louvain(report, directory, 5, 1.0, None)
        self.assertGreaterEqual(result["community_count"], 2)
        self.assertTrue(-1.0 <= result["modularity"] <= 1.0)
        self.assertGreaterEqual(len(result["communities"]), 2)
        self.assertTrue(result["subgraph"]["nodes"])

    def test_kmeans(self):
        report, directory = _context()
        result = _mine_kmeans(report, directory, 5, 8, None)
        self.assertEqual(result["community_count"], 8)
        self.assertTrue(-1.0 <= result["modularity"] <= 1.0)
        self.assertIn("silhouette", result)

    def test_hierarchical_and_invalid_focus_movie_rejected(self):
        report, directory = _context()
        result = _mine_hierarchical(report, directory, 5, 8, None)
        self.assertEqual(result["community_count"], 8)
        self.assertIn("silhouette", result)
        for fn in (_mine_kmeans, _mine_hierarchical, _mine_louvain):
            with self.assertRaises(ToolError):
                fn(report, directory, 5, 8 if fn is not _mine_louvain else 1.0, 999999)
        with self.assertRaises(ToolError):
            _mine_kmeans(report, directory, 5, 10000, None)

    def test_focus_movie_included_in_table_and_subgraph(self):
        report, directory = _context()
        full = _mine_kmeans(report, directory, 8, 8, None)
        smallest = full["communities"][-1]
        focus_id = smallest["top_movies"][0]["movie_id"]
        focused = _mine_kmeans(report, directory, 3, 8, focus_id)
        self.assertIn(smallest["community"], [row["community"] for row in focused["communities"]])
        sub_nodes = {node["id"] for node in focused["subgraph"]["nodes"]}
        self.assertIn(focus_id, sub_nodes)


class LinkTests(unittest.TestCase):
    def test_pagerank_converges(self):
        report, directory = _context()
        result = _pagerank(report, directory, 5, 0.85, None)
        self.assertEqual(result["method"], "pagerank")
        self.assertLess(result["metrics"]["residual"], 1e-6)
        self.assertEqual(len(result["items"]), 5)

    def test_tspr_topic(self):
        report, directory = _context()
        result = _pagerank(report, directory, 5, 0.85, "comedy")
        self.assertEqual(result["method"], "tspr")
        self.assertEqual(result["topic"], "Comedy")
        self.assertEqual(len(result["items"]), 5)
        for item in result["items"]:
            self.assertIn("global_rank", item)
            self.assertEqual(item["rank_change"], item["global_rank"] - item["rank"])

    def test_random_walk_from_seed(self):
        report, directory = _context()
        result = _random_walk(report, directory, 5, 0.85, 2571)
        self.assertEqual(result["method"], "random_walk")
        self.assertEqual(result["seed_movie"]["movie_id"], 2571)
        self.assertLess(result["metrics"]["residual"], 1e-6)
        self.assertEqual(len(result["items"]), 5)

    def test_unknown_topic(self):
        report, directory = _context()
        with self.assertRaises(ToolError):
            _pagerank(report, directory, 5, 0.85, "NotAGenre")


class RegistryTests(unittest.TestCase):
    def test_graph_tools_registered(self):
        names = {item["function"]["name"] for item in TOOL_DEFINITIONS}
        for name in KG_TOOL_TASKS:
            self.assertIn(name, names)

    def test_execute_graph_status(self):
        result = execute_tool("graph_status", {})
        self.assertEqual(result["task"], "graph")
        self.assertTrue(result["available"])

    def test_execute_recommend(self):
        result = execute_tool("recommend_uu", {"user_id": 1, "limit": 3})
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task"], "recommendation")
        self.assertEqual(len(result["items"]), 3)

    def test_execute_mining_and_link_tools(self):
        for tool_name, args, expected_task in (
            ("mine_kmeans", {"clusters": 8, "focus_movie_id": 2571, "limit": 5}, "mining"),
            ("mine_hierarchical", {"clusters": 8, "focus_movie_id": 2571, "limit": 5}, "mining"),
            ("mine_louvain", {"limit": 5}, "mining"),
            ("link_pagerank", {"limit": 5}, "link"),
            ("link_random_walk", {"seed_movie_id": 2571, "limit": 5}, "link"),
            ("link_tspr", {"topic": "Comedy", "limit": 5}, "link"),
        ):
            result = execute_tool(tool_name, args)
            self.assertEqual(result["status"], "completed", tool_name)
            self.assertEqual(result["task"], expected_task, tool_name)
            self.assertIn("graph_id", result, tool_name)
            self.assertIn("graph_basis", result, tool_name)

    def test_bad_arguments_rejected(self):
        with self.assertRaises(RegistryToolError):
            execute_tool("recommend_uu", {"user_id": -1})

    def test_recommend_tuning_parameters(self):
        uu = recommend_uu(1, 5, k_neighbors=20, min_common=5)
        self.assertEqual(uu["params"]["k_neighbors"], 20)
        self.assertEqual(uu["params"]["min_common"], 5)
        ii = recommend_ii(1, 5, top_k_similar=5, min_common=5)
        self.assertEqual(ii["params"]["top_k_similar"], 5)
        self.assertEqual(ii["params"]["min_common"], 5)

    def test_graph_neighbors_genre_count_and_user_disclaimer(self):
        genre_res = graph_neighbors("genre:Comedy", 25)
        self.assertNotIn("<clean_task_id>", genre_res["detail"]["source"])
        self.assertLess(genre_res["detail"]["attributes"]["电影数"], 3000)
        node_ids = {node["id"] for node in genre_res["nodes"]}
        self.assertEqual(len(node_ids), genre_res["graph"]["nodes"])
        self.assertEqual(len(genre_res["edges"]), genre_res["graph"]["relations"])
        self.assertTrue(all(edge["from"] in node_ids and edge["to"] in node_ids for edge in genre_res["edges"]))
        user_detail = graph_neighbors("user:1", 10)["detail"]
        self.assertNotIn("<clean_task_id>", user_detail["source"])
        self.assertNotIn("<experiment_id>", user_detail["source"])
        user_attrs = user_detail["attributes"]
        self.assertIn("属性说明", user_attrs)
        self.assertIn("K-Means 群体（派生）", user_attrs)

    def test_missing_validation_failed_or_mismatched_graph_blocks_tasks(self):
        with patch.object(STORE, "graph", side_effect=VersionError("尚未构建或选择知识图谱")):
            status = execute_tool("graph_status", {}, selection=Selection("a", "b", None))
            self.assertEqual(status["status"], "completed")
            self.assertFalse(status["available"])
            for tool_name, args in (("recommend_uu", {"user_id": 1}),
                                    ("mine_kmeans", {}),
                                    ("link_pagerank", {})):
                with self.assertRaises(ToolError):
                    execute_tool(tool_name, args)
        report, directory = _context()
        bad_report = {**report, "source": {**report["source"], "clean_task_id": "mismatched-task"}}
        with patch.object(STORE, "graph", return_value=(bad_report, directory)):
            with self.assertRaises(ToolError):
                execute_tool("recommend_uu", {"user_id": 1})
        invalid_report = {**report, "validation": {**report["validation"], "ok": False}}
        with patch.object(STORE, "graph", return_value=(invalid_report, directory)):
            for tool_name, args in (("recommend_uu", {"user_id": 1}),
                                    ("mine_kmeans", {}),
                                    ("link_pagerank", {})):
                with self.assertRaisesRegex(ToolError, "校验未通过"):
                    execute_tool(tool_name, args)


if __name__ == "__main__":
    unittest.main()
