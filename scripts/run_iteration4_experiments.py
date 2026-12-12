#!/usr/bin/env python3
"""Run all 8 controlled experiments (Tasks 2.1, 2.2, 3.1, 3.2 x Standard/PTC) and save results."""
from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, "/app")

from agent import DeepSeekClient, MovieLensAgent  # noqa: E402
from versions import STORE  # noqa: E402

BATCH_GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Drama",
    "Horror",
    "Romance",
    "Sci-Fi",
    "Thriller",
]

TASKS = [
    {
        "id": "task_2_1",
        "name": "任务 2.1：专项降维（Action）",
        "direction": "降维",
        "scale": "专项",
        "expected_tool": "pca_genre_evaluate",
        "expected_genres": ["Action"],
        "prompt": (
            "请对动作片（Action）偏好用户执行专项 PCA 降维与近邻保留验收："
            "复用截至 T1 的 18 维高分占比画像与全局 64/16/20 划分，筛选 Action 高分次数不少于 5 的用户，"
            "评估候选维数 2、4、6、8、10、12 并自动选维，完成全测试集评价与最多 32 人等距抽查。"
            "请完整汇报：拟合/验证/测试三组人数、六个候选维数的累计解释方差比/验证保留率/重构 RMSE、"
            "推荐维数与压缩比例 1-d/18、全测试集保留率/重构 RMSE/验收状态，以及抽查人数、回退候选数、"
            "最差抽查用户编号与保留数（全测试集指标与抽查统计分别报告）。"
        ),
    },
    {
        "id": "task_2_2",
        "name": "任务 2.2：批量降维与近邻验收（10 类）",
        "direction": "降维",
        "scale": "批量",
        "expected_tool": "pca_genre_evaluate",
        "expected_genres": BATCH_GENRES,
        "prompt": (
            "请依次对 Action、Adventure、Animation、Comedy、Crime、Drama、Horror、Romance、Sci-Fi、Thriller "
            "这十类偏好用户执行与专项降维完全相同的单类 PCA 降维评估（每次处理一种类型，共执行十次，复用同一画像和全局划分清单）。"
            "完成后按类型顺序逐行汇总每类的：拟合/验证/测试三组人数、推荐维数、压缩比例、全测试集保留率、"
            "测试重构 RMSE、验收状态、抽查人数、回退候选数、最差抽查用户编号与保留数，并简要分析十类结果差异（异常类型注明原因，不得跳过）。"
        ),
    },
    {
        "id": "task_3_1",
        "name": "任务 3.1：专项聚类（Action）",
        "direction": "聚类",
        "scale": "专项",
        "expected_tool": "kmeans_genre_evaluate",
        "expected_genres": ["Action"],
        "prompt": (
            "请对动作片（Action）偏好用户执行专项 K-Means 聚类与边界用户核查："
            "复用截至 T1 的 18 维高分占比画像与全局 64/16/20 划分，筛选 Action 高分次数不少于 5 的用户，"
            "评估候选簇数 K=2、3、4、5、6 并按验证集平均轮廓系数选 K，完成测试集评价、各群体偏好描述与最多 32 人等距边界抽查。"
            "请完整汇报：拟合/验证/测试三组人数、各候选 K 的验证轮廓系数、选定 K、测试集平均轮廓系数与平均平方簇心距离、"
            "各簇人数/占比及拟合簇心权重前三的类型和权重，以及抽查人数、需核查人数（个人轮廓系数<0）、最差抽查用户编号及其轮廓系数。"
        ),
    },
    {
        "id": "task_3_2",
        "name": "任务 3.2：批量聚类与核查汇总（10 类）",
        "direction": "聚类",
        "scale": "批量",
        "expected_tool": "kmeans_genre_evaluate",
        "expected_genres": BATCH_GENRES,
        "prompt": (
            "请依次对 Action、Adventure、Animation、Comedy、Crime、Drama、Horror、Romance、Sci-Fi、Thriller "
            "这十类偏好用户执行与专项聚类完全相同的单类 K-Means 聚类与边界用户核查（每次处理一种类型，共执行十次，复用同一画像和全局划分清单）。"
            "完成后按类型顺序逐行汇总每类的：拟合/验证/测试人数、选定 K、验证平均轮廓系数、测试平均轮廓系数、"
            "测试平均平方簇心距离、需核查人数、抽查人数、最差抽查用户编号及其轮廓系数，并简要比较十类用户的聚类表现差异（异常类型注明原因，不得跳过）。"
        ),
    },
]


def _compact_tool_result(res: dict) -> dict:
    """Keep all key numerical metrics & summary without duplicating 32-user raw neighbor arrays in JSON."""
    keys = [
        "tool", "genre", "split_counts", "anomaly", "anomaly_reason",
        "candidates", "recommended_dim", "compression_ratio", "acceptance_status",
        "selected_k", "val_silhouette", "test_metrics", "clusters", "audit_summary", "artifacts",
    ]
    return {k: res[k] for k in keys if k in res}


def _verify_consistency(std_res: list[dict], ptc_res: list[dict], expected_genres: list[str], expected_tool: str) -> dict:
    std_by_genre = {r["genre"]: _compact_tool_result(r) for r in std_res if r.get("tool") == expected_tool}
    ptc_by_genre = {r["genre"]: _compact_tool_result(r) for r in ptc_res if r.get("tool") == expected_tool}
    std_genres = [r["genre"] for r in std_res if r.get("tool") == expected_tool]
    ptc_genres = [r["genre"] for r in ptc_res if r.get("tool") == expected_tool]

    missing_std = [g for g in expected_genres if g not in std_by_genre]
    missing_ptc = [g for g in expected_genres if g not in ptc_by_genre]
    mismatches = []
    for g in expected_genres:
        if g in std_by_genre and g in ptc_by_genre and std_by_genre[g] != ptc_by_genre[g]:
            mismatches.append(g)

    ok = (
        len(std_genres) == len(expected_genres)
        and len(ptc_genres) == len(expected_genres)
        and not missing_std
        and not missing_ptc
        and not mismatches
    )
    return {
        "consistent": ok,
        "std_call_count": len(std_genres),
        "ptc_call_count": len(ptc_genres),
        "expected_call_count": len(expected_genres),
        "std_genres_order": std_genres,
        "ptc_genres_order": ptc_genres,
        "missing_std": missing_std,
        "missing_ptc": missing_ptc,
        "metric_mismatches": mismatches,
    }


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/runtime/iteration4_experiments.json")
    selection = STORE.selection()
    clean_report = STORE.clean(selection.clean_task_id)
    client = DeepSeekClient()
    agent = MovieLensAgent(client)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": client.model,
        "base_url": client.base_url,
        "thinking": False,
        "temperature": 0,
        "selection": selection.to_dict(),
        "cleaned_data_version": clean_report["cleaned_data_version"],
        "T1": clean_report["boundaries"]["T1"],
        "experiments": [],
    }

    for task in TASKS:
        print(f"\n=== Running {task['name']} ===", flush=True)
        runs = {}
        raw_results = {}
        for mode in ("standard", "ptc"):
            print(f"  -> mode={mode} ...", flush=True)
            ans = agent.run(task["prompt"], selection=selection, thinking=False, mode=mode)
            tu = ans.get("token_usage") or {}
            print(
                f"     status={ans['status']} total_tokens={tu.get('total_tokens')} "
                f"(prompt={tu.get('prompt_tokens')}, completion={tu.get('completion_tokens')}) "
                f"llm_req={tu.get('llm_requests')} biz_calls={tu.get('business_tool_calls')} "
                f"duration={ans.get('duration_ms')}ms",
                flush=True,
            )
            raw_results[mode] = ans.get("results") or []
            runs[mode] = {
                "status": ans["status"],
                "error": ans.get("error"),
                "duration_ms": ans.get("duration_ms"),
                "token_usage": tu,
                "summary": ans.get("summary", ""),
                "tools": ans.get("tools", []),
                "tool_calls": [
                    {
                        "id": c.get("id"),
                        "name": c.get("name"),
                        "arguments": c.get("arguments") if c.get("name") != "execute_ptc" else {"code_chars": len((c.get("arguments") or {}).get("code", ""))},
                        "status": c.get("status"),
                        "inner_calls_count": len(c.get("inner_calls") or []) if c.get("name") == "execute_ptc" else None,
                    }
                    for c in ans.get("tool_calls") or []
                ],
                "ptc_executions": ans.get("ptc_executions", []),
            }

        consistency = _verify_consistency(
            raw_results["standard"],
            raw_results["ptc"],
            task["expected_genres"],
            task["expected_tool"],
        )
        std_tot = runs["standard"]["token_usage"].get("total_tokens", 0)
        ptc_tot = runs["ptc"]["token_usage"].get("total_tokens", 0)
        savings_tokens = std_tot - ptc_tot
        savings_ratio = round(savings_tokens / std_tot, 6) if std_tot > 0 else 0.0

        print(
            f"  => consistent={consistency['consistent']} | "
            f"std={std_tot} vs ptc={ptc_tot} | diff={savings_tokens:+d} ({savings_ratio*100:+.2f}%)",
            flush=True,
        )

        report["experiments"].append({
            "id": task["id"],
            "name": task["name"],
            "direction": task["direction"],
            "scale": task["scale"],
            "prompt": task["prompt"],
            "expected_tool": task["expected_tool"],
            "expected_genres": task["expected_genres"],
            "standard": runs["standard"],
            "ptc": runs["ptc"],
            "comparison": {
                "standard_total_tokens": std_tot,
                "ptc_total_tokens": ptc_tot,
                "token_savings": savings_tokens,
                "token_savings_ratio": savings_ratio,
                "standard_prompt_tokens": runs["standard"]["token_usage"].get("prompt_tokens", 0),
                "ptc_prompt_tokens": runs["ptc"]["token_usage"].get("prompt_tokens", 0),
                "standard_completion_tokens": runs["standard"]["token_usage"].get("completion_tokens", 0),
                "ptc_completion_tokens": runs["ptc"]["token_usage"].get("completion_tokens", 0),
                "standard_llm_requests": runs["standard"]["token_usage"].get("llm_requests", 0),
                "ptc_llm_requests": runs["ptc"]["token_usage"].get("llm_requests", 0),
                "standard_business_calls": runs["standard"]["token_usage"].get("business_tool_calls", 0),
                "ptc_business_calls": runs["ptc"]["token_usage"].get("business_tool_calls", 0),
            },
            "consistency": consistency,
            "data_results": [_compact_tool_result(r) for r in raw_results["ptc"] if r.get("tool") == task["expected_tool"]]
            or [_compact_tool_result(r) for r in raw_results["standard"] if r.get("tool") == task["expected_tool"]],
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete experiment report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
