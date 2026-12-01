"""迭代三：知识图谱与三类任务工具的回归检查。"""
from __future__ import annotations

import json
import unittest

from kg import active_graph, graph_summary
from kg_tools import (KG_TOOL_TASKS, ToolError, _context, _mine_kmeans, _mine_louvain,
                      _pagerank, graph_status, recommend_ii, recommend_uu)
from ml_tools import TOOL_DEFINITIONS, ToolError as RegistryToolError, execute_tool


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


class LinkTests(unittest.TestCase):
    def test_pagerank_converges(self):
        report, directory = _context()
        result = _pagerank(report, directory, 5, 0.85, None)
        self.assertEqual(result["method"], "pagerank")
        self.assertLess(result["metrics"]["residual"], 1e-6)
        self.assertEqual(len(result["items"]), 5)

    def test_tspr_topic(self):
        report, directory = _context()
        result = _pagerank(report, directory, 5, 0.85, "Comedy")
        self.assertEqual(result["method"], "tspr")
        self.assertEqual(result["topic"], "Comedy")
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

    def test_bad_arguments_rejected(self):
        with self.assertRaises(RegistryToolError):
            execute_tool("recommend_uu", {"user_id": -1})


if __name__ == "__main__":
    unittest.main()
