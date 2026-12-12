"""Unit and integration tests for Iteration 4 (genre PCA/K-Means, PTC, token tracking)."""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import agent
from agent import MovieLensAgent
from genre_eval import (
    ALL_GENRES,
    KMEANS_CANDIDATE_KS,
    PCA_CANDIDATE_DIMS,
    equidistant_indices,
    evaluate_genre_kmeans,
    evaluate_genre_pca,
)
from ml_tools import TOOL_DEFINITIONS, ToolError, execute_tool
from ptc import PTC_TOOL_NAME, build_ptc_system_prompt, generate_ts_declarations, run_ptc_program
from versions import STORE


def make_call(name: str, arguments: dict, cid: str = "call-1") -> dict:
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


class ScriptedUsageClient:
    def __init__(self, *responses: dict):
        self.responses = iter(responses)
        self.requests: list[tuple[list[dict], dict]] = []

    def complete(self, messages: list[dict], **kwargs) -> dict:
        self.requests.append((copy.deepcopy(messages), kwargs))
        return copy.deepcopy(next(self.responses))


class EquidistantSamplingTests(unittest.TestCase):
    def test_indices(self):
        self.assertEqual(equidistant_indices(0), [])
        self.assertEqual(equidistant_indices(1), [0])
        self.assertEqual(equidistant_indices(5, max_samples=32), [0, 1, 2, 3, 4])
        idx = equidistant_indices(100, max_samples=32)
        self.assertEqual(len(idx), 32)
        self.assertEqual(idx[0], 0)
        self.assertEqual(idx[-1], 99)
        self.assertEqual(idx, sorted(set(idx)))


class PTCRuntimeTests(unittest.TestCase):
    def test_ts_declarations_include_all_registered_tools(self):
        decls = generate_ts_declarations(TOOL_DEFINITIONS)
        self.assertIn("pca_genre_evaluate(", decls)
        self.assertIn("kmeans_genre_evaluate(", decls)
        self.assertIn("recommend_uu(", decls)
        prompt = build_ptc_system_prompt(TOOL_DEFINITIONS)
        self.assertIn("execute_ptc", prompt)

    def test_ptc_executes_typescript_loop_and_aggregates(self):
        seen: list[tuple[str, dict]] = []

        def fake_exec(name: str, args: dict) -> dict:
            seen.append((name, args))
            return {
                "status": "completed",
                "tool": name,
                "task": "reduction",
                "genre": args["genre"],
                "recommended_dim": 8,
                "huge_payload": list(range(500)),
            }

        code = """
        const genres: string[] = ["Action", "Comedy", "Drama"];
        const rows: Array<{ genre: string; dim: number }> = [];
        for (const g of genres) {
          const r = await tools.pca_genre_evaluate({ genre: g });
          rows.push({ genre: r.genre, dim: r.recommended_dim });
        }
        console.log(JSON.stringify({ count: rows.length, rows }));
        """
        res = run_ptc_program(code, tool_definitions=TOOL_DEFINITIONS, execute_fn=fake_exec)
        self.assertEqual(res["status"], "completed", res.get("stderr"))
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["business_tool_calls_count"], 3)
        self.assertEqual([g for _, g in seen], [{"genre": "Action"}, {"genre": "Comedy"}, {"genre": "Drama"}])
        parsed = json.loads(res["stdout"])
        self.assertEqual(parsed["count"], 3)
        self.assertNotIn("huge_payload", res["stdout"])

    def test_ptc_runtime_error_returns_failed(self):
        res = run_ptc_program(
            "throw new Error('boom');",
            tool_definitions=TOOL_DEFINITIONS,
            execute_fn=lambda n, a: {"status": "completed"},
        )
        self.assertEqual(res["status"], "failed")
        self.assertNotEqual(res["exit_code"], 0)
        self.assertIn("boom", res["stderr"])


class AgentModeAndTokenTests(unittest.TestCase):
    def test_standard_mode_accumulates_tokens(self):
        client = ScriptedUsageClient(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [make_call("pca_genre_evaluate", {"genre": "Action"}, "c1")],
                "_usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050},
            },
            {
                "role": "assistant",
                "content": "完成 Action 降维评估。",
                "_usage": {"prompt_tokens": 2500, "completion_tokens": 120, "total_tokens": 2620},
            },
        )
        fake_res = {"status": "completed", "tool": "pca_genre_evaluate", "task": "reduction", "genre": "Action"}
        with patch.object(agent, "execute_tool", return_value=fake_res):
            ans = MovieLensAgent(client).run("分析 Action", mode="standard", thinking=False)
        self.assertEqual(ans["mode"], "standard")
        self.assertEqual(ans["token_usage"]["prompt_tokens"], 3500)
        self.assertEqual(ans["token_usage"]["completion_tokens"], 170)
        self.assertEqual(ans["token_usage"]["total_tokens"], 3670)
        self.assertEqual(ans["token_usage"]["llm_requests"], 2)
        self.assertEqual(ans["token_usage"]["business_tool_calls"], 1)
        self.assertEqual(len(ans["token_usage"]["rounds"]), 2)

    def test_ptc_mode_exposes_single_tool_and_records_inner_calls(self):
        ts_code = (
            'const out = [];\n'
            'for (const g of ["Action", "Comedy"]) {\n'
            '  const r = await tools.kmeans_genre_evaluate({ genre: g });\n'
            '  out.push({ genre: r.genre, k: r.selected_k });\n'
            '}\n'
            'console.log(JSON.stringify(out));'
        )
        client = ScriptedUsageClient(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [make_call(PTC_TOOL_NAME, {"code": ts_code}, "ptc-1")],
                "_usage": {"prompt_tokens": 1800, "completion_tokens": 90, "total_tokens": 1890},
            },
            {
                "role": "assistant",
                "content": "已完成 Action 与 Comedy 聚类汇总。",
                "_usage": {"prompt_tokens": 2000, "completion_tokens": 80, "total_tokens": 2080},
            },
        )

        def fake_exec(name: str, arguments: dict, *, selection=None) -> dict:
            return {
                "status": "completed",
                "tool": name,
                "task": "clustering",
                "genre": arguments["genre"],
                "selected_k": 2,
                "audit_samples": [{"user_id": i, "silhouette": 0.2} for i in range(32)],
            }

        with patch.object(agent, "execute_tool", side_effect=fake_exec) as mock_exec:
            ans = MovieLensAgent(client).run("批量聚类 Action 和 Comedy", mode="ptc", thinking=False)

        # Verify only execute_ptc was passed in tools
        first_tools = client.requests[0][1]["tools"]
        self.assertEqual([t["function"]["name"] for t in first_tools], [PTC_TOOL_NAME])
        # Verify inner business calls were executed
        self.assertEqual(mock_exec.call_count, 2)
        self.assertEqual(ans["mode"], "ptc")
        self.assertEqual(ans["token_usage"]["business_tool_calls"], 2)
        self.assertEqual(ans["token_usage"]["tool_calls_count"], 1)
        self.assertEqual(ans["token_usage"]["total_tokens"], 3970)
        self.assertEqual(len(ans["ptc_executions"]), 1)
        # Verify tool reply sent back to LLM is compact (does not contain raw 32-user audit_samples)
        tool_msg = [m for m in client.requests[1][0] if m["role"] == "tool"][0]
        self.assertNotIn("audit_samples", tool_msg["content"])


class GenreEvalIntegrationTests(unittest.TestCase):
    def test_invalid_genre_rejected(self):
        with self.assertRaises(ToolError):
            execute_tool("pca_genre_evaluate", {"genre": "NotAGenre"})
        with self.assertRaises(ToolError):
            execute_tool("kmeans_genre_evaluate", {"genre": "NotAGenre"})

    def test_action_pca_and_kmeans_on_clean_data(self):
        if STORE.selection().clean_task_id is None:
            self.skipTest("尚未选择清洗数据，跳过真实数据集成测试。")
        pca_res = evaluate_genre_pca("Action")
        self.assertFalse(pca_res["anomaly"])
        self.assertEqual([c["dim"] for c in pca_res["candidates"]], list(PCA_CANDIDATE_DIMS))
        self.assertIn(pca_res["recommended_dim"], (*PCA_CANDIDATE_DIMS, len(ALL_GENRES)))
        self.assertLessEqual(len(pca_res["audit_samples"]), 32)
        self.assertTrue(Path(pca_res["artifacts"]["report_file"]).is_file())
        self.assertTrue(Path(pca_res["artifacts"]["audit_file"]).is_file())

        km_res = evaluate_genre_kmeans("Action")
        self.assertFalse(km_res["anomaly"])
        self.assertEqual([c["k"] for c in km_res["candidates"]], list(KMEANS_CANDIDATE_KS))
        self.assertIn(km_res["selected_k"], KMEANS_CANDIDATE_KS)
        self.assertEqual(pca_res["split_counts"], km_res["split_counts"])
        self.assertEqual(pca_res["global_split_file"], km_res["global_split_file"])
        self.assertTrue(Path(km_res["artifacts"]["model_file"]).is_file())
        self.assertTrue(Path(km_res["artifacts"]["assignments_file"]).is_file())


if __name__ == "__main__":
    unittest.main()
