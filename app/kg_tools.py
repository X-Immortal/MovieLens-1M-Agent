"""迭代三任务工具：推荐、图挖掘与链接分析。

所有工具只读取当前登记的知识图谱版本，并核对图谱来源与当前选择一致。
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator, ValidationError
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from kg import GraphError, _clean_frames, graph_summary
from versions import STORE, Selection, VersionError, read_json, write_json


class ToolError(ValueError):
    pass


def _context(selection: Selection | None = None) -> tuple[dict, Path]:
    active = selection or STORE.selection()
    try:
        report, directory = STORE.graph(active.graph_id)
    except VersionError as exc:
        raise ToolError(str(exc)) from exc
    if not report.get("validation", {}).get("ok", False):
        raise ToolError("当前知识图谱校验未通过，不能运行推荐、图挖掘与链接分析。")
    source = report["source"]
    if source["clean_task_id"] != active.clean_task_id or source["experiment_id"] != active.experiment_id:
        raise ToolError("当前知识图谱与所选清洗数据或分析实验不一致，请切换或重新构建图谱。")
    return report, directory


@lru_cache(maxsize=6)
def _data(graph_id: str, directory: str) -> dict:
    folder = Path(directory)
    users = pd.read_csv(folder / "users.csv")
    movies = pd.read_csv(folder / "movies.csv")
    ratings = pd.read_csv(folder / "ratings.csv")
    movie_genres = pd.read_csv(folder / "movie_genres.csv")
    similar = pd.read_csv(folder / "similar.csv")
    user_items: dict[int, dict[int, float]] = {}
    for user, frame in ratings.groupby("UserID"):
        user_items[int(user)] = dict(zip(frame.MovieID.astype(int), frame.Rating.astype(float)))
    item_raters: dict[int, dict[int, float]] = {}
    for movie, frame in ratings.groupby("MovieID"):
        item_raters[int(movie)] = dict(zip(frame.UserID.astype(int), frame.Rating.astype(float)))
    similar_weights = {(int(row.MovieID), int(row.NeighborID)): float(row.Weight)
                       for row in similar.itertuples(index=False)}

    sparse_pack = None
    rating_values = set(ratings.Rating.dropna().astype(int).unique()) if not ratings.empty else set()
    if rating_values and rating_values <= {1, 2, 3, 4, 5}:
        user_ids = sorted(user_items)
        movie_ids = sorted(item_raters)
        u_pos = {user: idx for idx, user in enumerate(user_ids)}
        m_pos = {movie: idx for idx, movie in enumerate(movie_ids)}
        rows = ratings.UserID.astype(int).map(u_pos).to_numpy()
        cols = ratings.MovieID.astype(int).map(m_pos).to_numpy()
        vals = ratings.Rating.astype(int).to_numpy()
        shape = (len(user_ids), len(movie_ids))
        r_bin = sparse.csr_matrix((np.ones(len(vals), dtype=np.int32), (rows, cols)), shape=shape)
        r_lvl = {v: sparse.csr_matrix(((vals == v).astype(np.float32), (rows, cols)), shape=shape) for v in range(1, 6)}
        sparse_pack = {
            "user_ids": np.array(user_ids, dtype=np.int64),
            "movie_ids": np.array(movie_ids, dtype=np.int64),
            "u_pos": u_pos,
            "m_pos": m_pos,
            "r_bin": r_bin,
            "r_bin_T": r_bin.T.tocsr(),
            "r_lvl": r_lvl,
            "r_lvl_T": {v: mat.T.tocsr() for v, mat in r_lvl.items()},
        }
    return {
        "users": users,
        "known_users": set(users.UserID.dropna().astype(int)),
        "movies": movies,
        "ratings": ratings,
        "movie_genres": movie_genres,
        "similar": similar,
        "similar_weights": similar_weights,
        "user_items": user_items,
        "item_raters": item_raters,
        "popularity": ratings.groupby("MovieID").size().to_dict(),
        "sparse": sparse_pack,
    }


def _title_index(movies: pd.DataFrame) -> dict[int, str]:
    return dict(zip(movies.MovieID.astype(int), movies.Title.astype(str)))


def _genre_index(movie_genres: pd.DataFrame) -> dict[int, list[str]]:
    result: dict[int, list[str]] = defaultdict(list)
    for movie, genre in zip(movie_genres.MovieID.astype(int), movie_genres.Genre.astype(str)):
        result[movie].append(genre)
    return result


def _movie_table(movies: pd.DataFrame) -> dict[int, dict]:
    return {int(row.MovieID): {"title": str(row.Title), "genres": [g for g in str(row.Genres).split("|") if g]}
            for row in movies.itertuples()}


def _excluded(movie: int, genres: dict[int, list[str]], excluded: set[str]) -> bool:
    return bool(excluded) and bool(set(genres.get(movie, [])) & excluded)


def _resolve_genres(available: set[str], raw_genres: list[str] | None) -> set[str]:
    lookup = {genre.lower(): genre for genre in available}
    resolved: set[str] = set()
    unknown: list[str] = []
    for item in raw_genres or []:
        text = str(item).strip()
        match = lookup.get(text.lower())
        if match is None:
            unknown.append(text)
        else:
            resolved.add(match)
    if unknown:
        raise ToolError(f"未知类型：{', '.join(sorted(unknown))}。")
    return resolved


def _resolve_topic(available: set[str], topic: str) -> str:
    lookup = {genre.lower(): genre for genre in available}
    match = lookup.get(topic.strip().lower())
    if match is None:
        raise ToolError(f"未知主题类型：{topic}。可选：{', '.join(sorted(available))}。")
    return match


def _iicf_co_and_diff(sparse_pack: dict, rated_ids: list[int], cand_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m_pos = sparse_pack["m_pos"]
    rated_cols = np.array([m_pos[movie] for movie in rated_ids], dtype=np.int64)
    r_bin = sparse_pack["r_bin"]
    r_bin_t = sparse_pack["r_bin_T"]
    r_lvl = sparse_pack["r_lvl"]
    r_lvl_t = sparse_pack["r_lvl_T"]
    use_slice = len(cand_indices) < len(sparse_pack["movie_ids"]) * 0.75
    sub_bin = r_bin[:, rated_cols]
    co = ((r_bin_t[cand_indices] if use_slice else r_bin_t) @ sub_bin).toarray()
    diff = np.zeros(co.shape, dtype=np.float32)
    for v in range(1, 6):
        sub_v = r_lvl[v][:, rated_cols]
        if sub_v.nnz == 0:
            continue
        for c in range(1, 6):
            if c == v or r_lvl_t[c].nnz == 0:
                continue
            left = r_lvl_t[c][cand_indices] if use_slice else r_lvl_t[c]
            diff += abs(c - v) * (left @ sub_v).toarray()
    if not use_slice:
        co = co[cand_indices]
        diff = diff[cand_indices]
    return co, diff


def _eval_split(data: dict, split_df: pd.DataFrame, *, k_neighbors: int = 50,
                top_k_similar: int = 10, min_common: int = 3) -> dict[str, dict]:
    sparse_pack = data["sparse"]
    if sparse_pack is None or split_df.empty:
        return {}
    u_pos = sparse_pack["u_pos"]
    m_pos = sparse_pack["m_pos"]
    user_items = data["user_items"]
    r_bin = sparse_pack["r_bin"]
    r_bin_t = sparse_pack["r_bin_T"]
    r_lvl = sparse_pack["r_lvl"]
    r_lvl_t = sparse_pack["r_lvl_T"]

    eval_uids = sorted({int(uid) for uid in split_df.UserID
                        if int(uid) in u_pos and len(user_items.get(int(uid), {})) >= min_common})
    if not eval_uids:
        return {}
    eval_u_pos = {uid: idx for idx, uid in enumerate(eval_uids)}
    eval_u_idx = np.array([u_pos[uid] for uid in eval_uids], dtype=np.int64)
    co_u_all = (r_bin[eval_u_idx] @ r_bin.T).toarray()
    diff_u_all = np.zeros(co_u_all.shape, dtype=np.float32)
    for v in range(1, 6):
        sub_u = r_lvl[v][eval_u_idx]
        if sub_u.nnz == 0:
            continue
        for c in range(1, 6):
            if c == v or r_lvl[c].nnz == 0:
                continue
            diff_u_all += abs(c - v) * (sub_u @ r_lvl[c].T).toarray()

    target_mids = sorted({int(mid) for mid in split_df.MovieID if int(mid) in m_pos})
    target_local = {mid: idx for idx, mid in enumerate(target_mids)}
    co_i_all = np.empty((0, 0), dtype=np.int32)
    diff_i_all = np.empty((0, 0), dtype=np.float32)
    if target_mids:
        target_cols = np.array([m_pos[mid] for mid in target_mids], dtype=np.int64)
        co_i_all = (r_bin_t[target_cols] @ r_bin).toarray()
        diff_i_all = np.zeros(co_i_all.shape, dtype=np.float32)
        for v in range(1, 6):
            if r_lvl[v].nnz == 0:
                continue
            for c in range(1, 6):
                if c == v or r_lvl_t[c].nnz == 0:
                    continue
                diff_i_all += abs(c - v) * (r_lvl_t[c][target_cols] @ r_lvl[v]).toarray()

    user_ids_arr = sparse_pack["user_ids"]
    uu_err, uu_true, uu_pred = [], [], []
    ii_err, ii_true, ii_pred = [], [], []
    for uid, group in split_df.groupby("UserID"):
        uid = int(uid)
        if uid not in eval_u_pos:
            continue
        row_u = eval_u_pos[uid]
        u_idx = u_pos[uid]
        rated_items = user_items[uid]
        target_pairs = [(int(row.MovieID), float(row.Rating)) for row in group.itertuples(index=False)]

        co_u = co_u_all[row_u].copy()
        co_u[u_idx] = 0
        valid_u = np.where(co_u >= min_common)[0]
        if len(valid_u):
            sims = 1.0 / (1.0 + diff_u_all[row_u, valid_u] / co_u[valid_u])
            nbrs = sorted(zip(sims.tolist(), user_ids_arr[valid_u].tolist()),
                          key=lambda pair: (-pair[0], pair[1]))[:k_neighbors]
            for mid, actual in target_pairs:
                num, den = 0.0, 0.0
                for weight, other in nbrs:
                    r_val = user_items[other].get(mid)
                    if r_val is not None:
                        num += weight * r_val
                        den += weight
                if den > 0:
                    pred = num / den
                    uu_err.append(pred - actual)
                    uu_true.append(int(actual >= 4))
                    uu_pred.append(int(pred >= 4))

        cand_mids = [mid for mid, _ in target_pairs if mid in target_local and mid not in rated_items]
        if cand_mids:
            rated_ids = [mid for mid in rated_items if mid in m_pos]
            rated_cols = np.array([m_pos[mid] for mid in rated_ids], dtype=np.int64)
            rated_arr = np.array(rated_ids, dtype=np.int64)
            rated_scores = np.array([rated_items[mid] for mid in rated_ids], dtype=np.float64)
            ii_preds: dict[int, float] = {}
            for mid in cand_mids:
                t_loc = target_local[mid]
                co_row = co_i_all[t_loc, rated_cols]
                valid_cols = np.where(co_row >= min_common)[0]
                if not len(valid_cols):
                    continue
                sims = 1.0 / (1.0 + diff_i_all[t_loc, rated_cols[valid_cols]] / co_row[valid_cols])
                order = sorted(zip(sims.tolist(), rated_arr[valid_cols].tolist(), rated_scores[valid_cols].tolist()),
                               key=lambda item: (-item[0], item[1]))[:top_k_similar]
                w_sum = sum(item[0] for item in order)
                if w_sum > 0:
                    ii_preds[mid] = sum(item[0] * item[2] for item in order) / w_sum
            for mid, actual in target_pairs:
                if mid in ii_preds:
                    pred = ii_preds[mid]
                    ii_err.append(pred - actual)
                    ii_true.append(int(actual >= 4))
                    ii_pred.append(int(pred >= 4))

    def summarize(errs: list[float], y_true: list[int], y_pred: list[int]) -> dict:
        if not errs:
            return {"samples": len(split_df), "matched": 0, "coverage": 0.0}
        arr = np.array(errs, dtype=np.float64)
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        return {
            "samples": len(split_df),
            "matched": len(errs),
            "coverage": round(len(errs) / max(len(split_df), 1), 4),
            "mae": round(float(np.mean(np.abs(arr))), 4),
            "rmse": round(float(np.sqrt(np.mean(np.square(arr)))), 4),
            "high_rating_f1": round(f1, 4),
        }

    return {
        "uucf": summarize(uu_err, uu_true, uu_pred),
        "iicf": summarize(ii_err, ii_true, ii_pred),
    }


@lru_cache(maxsize=8)
def _recommendation_eval(graph_id: str, directory: str, k_neighbors: int = 50,
                         top_k_similar: int = 10, min_common: int = 3) -> dict:
    filename = ("recommendation_eval.json" if (k_neighbors, top_k_similar, min_common) == (50, 10, 3)
                else f"recommendation_eval_k{k_neighbors}_t{top_k_similar}_m{min_common}.json")
    cache_file = Path(directory) / filename
    if cache_file.is_file():
        try:
            return read_json(cache_file)
        except (OSError, ValueError):
            pass
    try:
        report = read_json(Path(directory) / "report.json")
        clean = STORE.clean(report["source"]["clean_task_id"])
        _, _, all_ratings = _clean_frames(clean)
        t1 = int(clean["boundaries"]["T1_epoch"])
        t2 = int(clean["boundaries"]["T2_epoch"])
    except Exception:  # noqa: BLE001 - Skip offline benchmark if clean source is unavailable.
        return {}
    data = _data(graph_id, directory)
    val_df = all_ratings[(all_ratings.Timestamp > t1) & (all_ratings.Timestamp <= t2)]
    test_df = all_ratings[all_ratings.Timestamp > t2]
    val_metrics = _eval_split(data, val_df, k_neighbors=k_neighbors, top_k_similar=top_k_similar, min_common=min_common)
    test_metrics = _eval_split(data, test_df, k_neighbors=k_neighbors, top_k_similar=top_k_similar, min_common=min_common)
    summary = {
        "uucf": {"validation": val_metrics.get("uucf", {}), "test": test_metrics.get("uucf", {})},
        "iicf": {"validation": val_metrics.get("iicf", {}), "test": test_metrics.get("iicf", {})},
    }
    try:
        write_json(cache_file, summary)
    except OSError:
        pass
    return summary


def _recommend_uucf(report: dict, directory: Path, user_id: int, limit: int, excluded: set[str],
                    *, k_neighbors: int = 50, min_common: int = 3) -> dict:
    data = _data(report["graph_id"], str(directory))
    if user_id not in data["known_users"]:
        raise ToolError(f"未知 UserID：{user_id}。")
    user_items = data["user_items"]
    if user_id not in user_items:
        raise ToolError(f"用户 {user_id} 在训练期没有评分记录，历史不足，无法推荐。")
    items = user_items[user_id]
    if len(items) < min_common:
        raise ToolError(f"用户 {user_id} 训练期只有 {len(items)} 条评分，历史不足（需要至少 {min_common} 条），无法推荐。")
    item_raters = data["item_raters"]
    overlap: dict[int, int] = defaultdict(int)
    difference: dict[int, float] = defaultdict(float)
    for movie, rating in items.items():
        for other, other_rating in item_raters[movie].items():
            if other == user_id:
                continue
            overlap[other] += 1
            difference[other] += abs(rating - other_rating)
    similarity = {other: 1.0 / (1.0 + difference[other] / overlap[other])
                  for other in overlap if overlap[other] >= min_common}
    if not similarity:
        raise ToolError(f"没有共同评分不少于 {min_common} 条的相似用户，无法进行 UUCF 推荐。")
    neighbors = sorted(similarity.items(), key=lambda pair: (-pair[1], pair[0]))[:k_neighbors]

    scores_sum: dict[int, float] = defaultdict(float)
    weight_sum: dict[int, float] = defaultdict(float)
    for other, weight in neighbors:
        for movie, rating in user_items[other].items():
            if movie in items:
                continue
            scores_sum[movie] += weight * rating
            weight_sum[movie] += weight
    genres = _genre_index(data["movie_genres"])
    ranked = []
    for movie, total in scores_sum.items():
        if weight_sum[movie] <= 0 or _excluded(movie, genres, excluded):
            continue
        ranked.append((total / weight_sum[movie], movie, weight_sum[movie]))
    ranked.sort(key=lambda row: (-row[0], -data["popularity"].get(row[1], 0), row[1]))
    if not ranked:
        raise ToolError("没有可预测的候选电影，无法生成推荐。")
    table = _movie_table(data["movies"])
    items_out = []
    for rank, (score, movie, _weight) in enumerate(ranked[:limit], 1):
        evidence = []
        for other, similarity_score in neighbors:
            if movie not in user_items[other]:
                continue
            shared = next((candidate for candidate in items if candidate in user_items[other]), None)
            path = []
            if shared is not None:
                path = [
                    {"from": f"user:{user_id}", "to": f"movie:{shared}", "relation": "RATED",
                     "rating": items[shared]},
                    {"from": f"user:{other}", "to": f"movie:{shared}", "relation": "RATED",
                     "rating": user_items[other][shared]},
                    {"from": f"user:{other}", "to": f"movie:{movie}", "relation": "RATED",
                     "rating": user_items[other][movie]},
                ]
            evidence.append({"type": "neighbor_rating", "user_id": other,
                             "similarity": round(similarity_score, 4),
                             "rating": user_items[other][movie],
                             "shared_movie": shared,
                             "shared_title": table[shared]["title"] if shared is not None else None,
                             "path": path})
            if len(evidence) >= 3:
                break
        items_out.append({"rank": rank, "movie_id": movie, "title": table[movie]["title"],
                          "genres": table[movie]["genres"], "score": round(score, 4),
                          "neighbors_with_rating": sum(1 for other, _ in neighbors if movie in user_items[other]),
                          "evidence": evidence})
    offline = _recommendation_eval(report["graph_id"], str(directory),
                                   k_neighbors=k_neighbors, min_common=min_common).get("uucf", {})
    return {"user_id": user_id, "items": items_out,
            "metrics": {"neighbors": len(neighbors), "max_similarity": round(neighbors[0][1], 4),
                        "mean_similarity": round(float(np.mean([s for _, s in neighbors])), 4),
                        "candidate_movies": len(scores_sum),
                        **({"evaluation": offline} if offline else {})}}


def _recommend_iicf(report: dict, directory: Path, user_id: int, limit: int, excluded: set[str],
                    *, top_k_similar: int = 10, min_common: int = 3) -> dict:
    data = _data(report["graph_id"], str(directory))
    if user_id not in data["known_users"]:
        raise ToolError(f"未知 UserID：{user_id}。")
    user_items = data["user_items"]
    if user_id not in user_items:
        raise ToolError(f"用户 {user_id} 在训练期没有评分记录，历史不足，无法推荐。")
    items = user_items[user_id]
    if len(items) < min_common:
        raise ToolError(f"用户 {user_id} 训练期只有 {len(items)} 条评分，历史不足（需要至少 {min_common} 条），无法推荐。")
    seen = set(items)
    per_movie: dict[int, list[tuple[float, int, float, int]]] = defaultdict(list)
    sparse_pack = data["sparse"]
    if sparse_pack is not None:
        m_pos = sparse_pack["m_pos"]
        movie_ids = sparse_pack["movie_ids"]
        rated_ids = [mid for mid in items if mid in m_pos]
        unseen_indices = np.array([idx for idx, mid in enumerate(movie_ids) if int(mid) not in seen], dtype=np.int64)
        if rated_ids and len(unseen_indices):
            co, diff = _iicf_co_and_diff(sparse_pack, rated_ids, unseen_indices)
            rated_arr = np.array(rated_ids, dtype=np.int64)
            rated_scores = np.array([items[mid] for mid in rated_ids], dtype=np.float64)
            for row_idx, cand_col in enumerate(unseen_indices):
                valid = np.where(co[row_idx] >= min_common)[0]
                if not len(valid):
                    continue
                movie = int(movie_ids[cand_col])
                sims = 1.0 / (1.0 + diff[row_idx, valid] / co[row_idx, valid])
                for sim_val, rated_mid, user_rat, co_cnt in zip(
                        sims.tolist(), rated_arr[valid].tolist(), rated_scores[valid].tolist(),
                        co[row_idx, valid].tolist()):
                    per_movie[movie].append((sim_val, rated_mid, user_rat, int(co_cnt)))
    else:
        item_raters = data["item_raters"]
        counts: dict[tuple[int, int], int] = defaultdict(int)
        differences: dict[tuple[int, int], float] = defaultdict(float)
        for rated, _rating in items.items():
            for other, other_rating in item_raters[rated].items():
                if other == user_id:
                    continue
                for movie, movie_rating in user_items[other].items():
                    if movie in seen or movie == rated:
                        continue
                    key = (movie, rated)
                    counts[key] += 1
                    differences[key] += abs(movie_rating - other_rating)
        for (movie, rated), count in counts.items():
            if count >= min_common:
                similarity = 1.0 / (1.0 + differences[(movie, rated)] / count)
                per_movie[movie].append((similarity, rated, items[rated], count))
    genres = _genre_index(data["movie_genres"])
    scored = []
    for movie, pairs in per_movie.items():
        if _excluded(movie, genres, excluded):
            continue
        pairs.sort(key=lambda row: (-row[0], row[1]))
        top = pairs[:top_k_similar]
        weight = sum(pair[0] for pair in top)
        score = sum(pair[0] * pair[2] for pair in top) / weight
        scored.append((score, movie, top))
    if not scored:
        raise ToolError("没有可用的相似电影，无法进行 IICF 推荐。")
    scored.sort(key=lambda row: (-row[0], -data["popularity"].get(row[1], 0), row[1]))
    table = _movie_table(data["movies"])
    similar_weights = data["similar_weights"]
    items_out = []
    for rank, (score, movie, top) in enumerate(scored[:limit], 1):
        evidence = []
        for sim, rated, rating, co_cnt in top[:3]:
            graph_weight = similar_weights.get((rated, movie))
            second_edge = (
                {"from": f"movie:{rated}", "to": f"movie:{movie}", "relation": "SIMILAR",
                 "weight": round(graph_weight, 4)}
                if graph_weight is not None else
                {"from": f"movie:{rated}", "to": f"movie:{movie}", "relation": "CO_RATED",
                 "co_raters": co_cnt, "similarity": round(sim, 4)}
            )
            evidence.append({
                "type": "similar_movie", "movie_id": rated,
                "title": table[rated]["title"], "similarity": round(sim, 4),
                "user_rating": rating, "co_raters": co_cnt,
                "in_similarity_graph": graph_weight is not None,
                "path": [
                    {"from": f"user:{user_id}", "to": f"movie:{rated}", "relation": "RATED", "rating": rating},
                    second_edge,
                ],
            })
        items_out.append({
            "rank": rank, "movie_id": movie, "title": table[movie]["title"],
            "genres": table[movie]["genres"], "score": round(float(score), 4),
            "neighbors": len(top), "evidence": evidence,
        })
    offline = _recommendation_eval(report["graph_id"], str(directory),
                                   top_k_similar=top_k_similar, min_common=min_common).get("iicf", {})
    return {"user_id": user_id, "items": items_out,
            "metrics": {"similar_movies": int(np.mean([len(v) for v in per_movie.values()])),
                        "candidate_movies": len(scored),
                        **({"evaluation": offline} if offline else {})}}


def _movie_graph(report: dict, directory: Path, movie_ids: pd.Index | None = None) -> nx.Graph:
    data = _data(report["graph_id"], str(directory))
    similar = data["similar"]
    graph = nx.Graph()
    for row in similar.itertuples(index=False):
        graph.add_edge(int(row.MovieID), int(row.NeighborID), weight=float(row.Weight))
    return graph


def _community_payload(report: dict, directory: Path, graph: nx.Graph, communities: list[list[int]],
                       limit: int, seconds: float, extra: dict | None = None) -> dict:
    data = _data(report["graph_id"], str(directory))
    table = _movie_table(data["movies"])
    genres = _genre_index(data["movie_genres"])
    modularity = float(nx.community.modularity(graph, communities, weight="weight"))
    membership: dict[int, int] = {}
    for index, members in enumerate(communities):
        for movie in members:
            membership[movie] = index
    volumes = [0.0] * len(communities)
    cuts = [0.0] * len(communities)
    for node, degree in graph.degree(weight="weight"):
        volumes[membership[node]] += float(degree)
    for left, right, weight in graph.edges(data="weight"):
        a, b = membership[left], membership[right]
        if a != b:
            cuts[a] += float(weight)
            cuts[b] += float(weight)
    total_volume = sum(volumes) or 1.0
    order = sorted(range(len(communities)), key=lambda index: -len(communities[index]))
    focus = (extra or {}).get("focus_movie_id")
    focus_comm = next((index for index, members in enumerate(communities) if focus in members), None) if focus is not None else None
    selected_order = list(order[:limit])
    if focus_comm is not None and focus_comm not in selected_order:
        selected_order = [*selected_order[: max(0, limit - 1)], focus_comm]
    rows = []
    for community_id in selected_order:
        members = communities[community_id]
        sub = graph.subgraph(members)
        internal = sorted(sub.degree(weight="weight"), key=lambda pair: -pair[1])[:8]
        genre_count: dict[str, int] = defaultdict(int)
        for movie in members:
            for genre in genres.get(movie, []):
                genre_count[genre] += 1
        denominator = min(volumes[community_id], total_volume - volumes[community_id])
        rows.append({
            "community": community_id, "size": len(members),
            "top_movies": [{"movie_id": movie, "title": table[movie]["title"], "degree": round(float(degree), 4)}
                           for movie, degree in internal],
            "genres": [name for name, _ in sorted(genre_count.items(), key=lambda pair: -pair[1])[:4]],
            "internal_edges": sub.number_of_edges(),
            "conductance": round(cuts[community_id] / denominator, 4) if denominator > 0 else 0.0,
        })
    subgraph = {"nodes": [], "edges": []}
    if rows:
        chosen = [row["community"] for row in rows[:3]]
        if focus_comm is not None and focus_comm not in chosen:
            chosen = [*chosen[:2], focus_comm]
        members = set(movie for community_id in chosen for movie in communities[community_id])
        edges = [(u, v, graph[u][v]["weight"]) for u, v in graph.edges() if u in members and v in members]
        edges.sort(key=lambda row: -row[2])
        if focus is not None and focus in members:
            focus_edges = [edge for edge in edges if edge[0] == focus or edge[1] == focus]
            other_edges = [edge for edge in edges if edge[0] != focus and edge[1] != focus]
            kept = (focus_edges[:20] + other_edges)[:80]
        else:
            kept = edges[:80]
        nodes = sorted({node for edge in kept for node in edge[:2]} | ({focus} if focus in members else set()))
        subgraph = {"nodes": [{"id": node, "title": table[node]["title"],
                               "community": next((row["community"] for row in rows if node in communities[row["community"]]), -1)}
                              for node in nodes],
                    "edges": [{"source": u, "target": v, "weight": round(float(w), 4)} for u, v, w in kept]}
    payload = {
        "graph_id": report["graph_id"],
        "communities": rows, "modularity": round(modularity, 4),
        "community_count": len(communities), "largest_share": round(len(communities[order[0]]) / graph.number_of_nodes(), 4),
        "graph": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()},
        "subgraph": subgraph, "seconds": round(seconds, 3),
    }
    if focus is not None:
        payload["focus_movie"] = {"movie_id": focus, "title": table.get(focus, {}).get("title"),
                                  "community": next((index for index, members in enumerate(communities) if focus in members), None)}
    if extra:
        payload.update({key: value for key, value in extra.items() if key != "focus_movie_id"})
    return payload


def _validate_mining_inputs(graph: nx.Graph, clusters: int | None, focus_movie_id: int | None) -> None:
    if graph.number_of_edges() == 0:
        raise ToolError("电影图投影为空，无法进行社区发现。")
    if clusters is not None and clusters > graph.number_of_nodes():
        raise ToolError(f"请求社区数（{clusters}）超过图投影节点数（{graph.number_of_nodes()}）。")
    if focus_movie_id is not None and focus_movie_id not in graph:
        raise ToolError(f"电影 {focus_movie_id} 不在图投影中。")


def _mine_louvain(report: dict, directory: Path, limit: int, resolution: float, focus_movie_id: int | None) -> dict:
    started = time.time()
    graph = _movie_graph(report, directory)
    _validate_mining_inputs(graph, None, focus_movie_id)
    communities = [sorted(community) for community in nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution, seed=42)]
    return _community_payload(report, directory, graph, communities, limit, time.time() - started,
                              {"algorithm": "louvain", "params": {"resolution": resolution},
                               "focus_movie_id": focus_movie_id})


def _movie_embedding(data: dict) -> tuple[list[int], sparse.csr_matrix, np.ndarray]:
    similar = data["similar"]
    nodes = sorted(set(similar.MovieID.astype(int)) | set(similar.NeighborID.astype(int)))
    index = {movie: position for position, movie in enumerate(nodes)}
    matrix = sparse.csr_matrix(
        (similar.Weight.astype(float).values,
         (similar.MovieID.map(index).astype(int), similar.NeighborID.map(index).astype(int))),
        shape=(len(nodes), len(nodes)),
    )
    matrix = matrix.maximum(matrix.T)
    embedding = TruncatedSVD(n_components=min(32, len(nodes) - 1), random_state=42).fit_transform(
        normalize(matrix + sparse.eye(len(nodes), format="csr")))
    return nodes, matrix, embedding


def _mine_kmeans(report: dict, directory: Path, limit: int, clusters: int, focus_movie_id: int | None) -> dict:
    started = time.time()
    data = _data(report["graph_id"], str(directory))
    graph = _movie_graph(report, directory)
    _validate_mining_inputs(graph, clusters, focus_movie_id)
    nodes, _matrix, embedding = _movie_embedding(data)
    labels = KMeans(n_clusters=clusters, n_init=10, random_state=42).fit_predict(embedding)
    communities = [sorted(nodes[pos] for pos in np.where(labels == label)[0]) for label in range(clusters)]
    graph = graph.subgraph(nodes)
    try:
        silhouette = float(silhouette_score(embedding, labels)) if clusters > 1 else 0.0
    except ValueError:
        silhouette = 0.0
    payload = _community_payload(report, directory, graph, communities, limit, time.time() - started,
                                 {"algorithm": "kmeans_similarity", "params": {"clusters": clusters},
                                  "focus_movie_id": focus_movie_id})
    payload["silhouette"] = round(silhouette, 4)
    return payload


def _mine_hierarchical(report: dict, directory: Path, limit: int, clusters: int, focus_movie_id: int | None) -> dict:
    started = time.time()
    data = _data(report["graph_id"], str(directory))
    graph = _movie_graph(report, directory)
    _validate_mining_inputs(graph, clusters, focus_movie_id)
    nodes, _matrix, embedding = _movie_embedding(data)
    labels = AgglomerativeClustering(n_clusters=clusters, linkage="ward").fit_predict(embedding)
    communities = [sorted(nodes[pos] for pos in np.where(labels == label)[0]) for label in range(clusters)]
    graph = graph.subgraph(nodes)
    try:
        silhouette = float(silhouette_score(embedding, labels)) if clusters > 1 else 0.0
    except ValueError:
        silhouette = 0.0
    payload = _community_payload(report, directory, graph, communities, limit, time.time() - started,
                                 {"algorithm": "hierarchical", "params": {"clusters": clusters},
                                  "focus_movie_id": focus_movie_id})
    payload["silhouette"] = round(silhouette, 4)
    return payload


def _transition(data: dict) -> tuple[np.ndarray, sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    similar = data["similar"]
    nodes = np.array(sorted(set(similar.MovieID.astype(int)) | set(similar.NeighborID.astype(int))))
    index = {movie: position for position, movie in enumerate(nodes)}
    rows = similar.MovieID.map(index).astype(int).values
    cols = similar.NeighborID.map(index).astype(int).values
    weights = similar.Weight.astype(float).values
    matrix = sparse.csr_matrix((weights, (rows, cols)), shape=(len(nodes), len(nodes)))
    matrix = matrix.maximum(matrix.T)
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    if (degree == 0).any():
        raise ToolError("图投影存在孤立节点，无法进行链接分析。")
    transition = matrix.dot(sparse.diags(1.0 / degree))
    return nodes, matrix, transition, degree


def _power_iteration(transition: sparse.csr_matrix, damping: float, restart: np.ndarray) -> tuple[np.ndarray, int, float]:
    scores = restart.copy()
    residual = math.inf
    iterations = 0
    for iterations in range(1, 201):
        updated = damping * transition.dot(scores) + (1 - damping) * restart
        residual = float(np.abs(updated - scores).sum())
        scores = updated
        if residual < 1e-10:
            break
    return scores, iterations, residual


def _pagerank(report: dict, directory: Path, limit: int, damping: float, topic: str | None) -> dict:
    started = time.time()
    data = _data(report["graph_id"], str(directory))
    nodes, matrix, transition, degree = _transition(data)
    n = len(nodes)
    global_ranks: dict[int, int] | None = None
    if topic:
        available = set(data["movie_genres"].Genre.astype(str))
        topic = _resolve_topic(available, topic)
        genres = _genre_index(data["movie_genres"])
        restart = np.array([1.0 if topic in genres.get(int(movie), []) else 0.0 for movie in nodes])
        if restart.sum() == 0:
            raise ToolError(f"主题 {topic} 没有对应电影。")
        restart = restart / restart.sum()
        method = "tspr"
        global_scores, _, _ = _power_iteration(transition, damping, np.full(n, 1.0 / n))
        global_order = np.argsort(-global_scores)
        global_ranks = {int(nodes[pos]): rank for rank, pos in enumerate(global_order, 1)}
    else:
        restart = np.full(n, 1.0 / n)
        method = "pagerank"
    scores, iterations, residual = _power_iteration(transition, damping, restart)
    table = _movie_table(data["movies"])
    order = np.argsort(-scores)[:limit]
    items = []
    for rank, position in enumerate(order, 1):
        movie_id = int(nodes[position])
        entry = {"rank": rank, "movie_id": movie_id, "title": table[movie_id]["title"],
                 "score": round(float(scores[position]), 6), "degree": round(float(degree[position]), 4),
                 "genres": table[movie_id]["genres"]}
        if global_ranks is not None:
            g_rank = global_ranks[movie_id]
            entry["global_rank"] = g_rank
            entry["rank_change"] = g_rank - rank
        items.append(entry)
    return {"method": method, "topic": topic, "items": items,
            "metrics": {"iterations": iterations, "residual": residual, "damping": damping,
                        "nodes": n, "edges": int(matrix.nnz // 2), "seconds": round(time.time() - started, 3)}}


def _random_walk(report: dict, directory: Path, limit: int, damping: float,
                 seed_movie_id: int | None) -> dict:
    started = time.time()
    data = _data(report["graph_id"], str(directory))
    nodes, matrix, transition, degree = _transition(data)
    n = len(nodes)
    if seed_movie_id is None:
        seed = int(np.argmax(degree))
        seed_movie_id = int(nodes[seed])
    else:
        positions = {int(movie): position for position, movie in enumerate(nodes)}
        if seed_movie_id not in positions:
            raise ToolError(f"电影 {seed_movie_id} 不在图投影中，无法作为随机游走起点。")
        seed = positions[seed_movie_id]
    restart = np.zeros(n)
    restart[seed] = 1.0
    scores, iterations, residual = _power_iteration(transition, damping, restart)
    table = _movie_table(data["movies"])
    order = np.argsort(-scores)[:limit]
    items = [{"rank": rank, "movie_id": int(nodes[position]),
              "title": table[int(nodes[position])]["title"],
              "score": round(float(scores[position]), 6), "degree": round(float(degree[position]), 4),
              "genres": table[int(nodes[position])]["genres"]}
             for rank, position in enumerate(order, 1)]
    return {"method": "random_walk", "seed_movie": {"movie_id": seed_movie_id,
                                                     "title": table[seed_movie_id]["title"]},
            "items": items,
            "metrics": {"iterations": iterations, "residual": residual, "damping": damping,
                        "nodes": n, "edges": int(matrix.nnz // 2), "seconds": round(time.time() - started, 3)}}


def graph_neighbors(node_id: str, limit: int = 60, *, graph_id: str | None = None,
                    selection: Selection | None = None) -> dict:
    """以某个实体为中心返回可视化子图与实体详情。"""
    if graph_id is not None:
        try:
            report, directory = STORE.graph(graph_id)
        except VersionError as exc:
            raise ToolError(str(exc)) from exc
    else:
        report, directory = _context(selection)
    data = _data(report["graph_id"], str(directory))
    table = _movie_table(data["movies"])
    genres = _genre_index(data["movie_genres"])
    users = data["users"].set_index("UserID")
    popularity = data["popularity"]
    nodes: dict[str, dict] = {}
    edges: list[dict] = []

    def add(node: str, kind: str, label: str, **extra) -> None:
        nodes.setdefault(node, {"id": node, "type": kind, "label": label, **extra})

    def add_movie(movie: int) -> None:
        add(f"movie:{movie}", "movie", table.get(movie, {}).get("title", str(movie)),
            movie_id=movie, genres=table.get(movie, {}).get("genres", []))
        for genre in genres.get(movie, [])[:3]:
            add(f"genre:{genre}", "genre", genre, genre=genre)
            edges.append({"from": f"movie:{movie}", "to": f"genre:{genre}", "relation": "BELONGS_TO"})

    kind, _, raw = node_id.partition(":")
    source_meta = report.get("source", {})
    clean_id = source_meta.get("clean_task_id") or "<clean_task_id>"
    exp_id = source_meta.get("experiment_id") or "<experiment_id>"
    detail: dict = {"node": node_id, "type": kind, "source": f"datasets/{clean_id}",
                    "train_cutoff": source_meta.get("T1"), "graph_id": report["graph_id"]}
    if kind == "user" and raw.isdigit() and int(raw) in data["known_users"]:
        user_id = int(raw)
        row = users.loc[user_id] if user_id in users.index else {}
        def _fmt(val, digits=None):
            if val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val))):
                return "—"
            if digits is not None:
                return round(float(val), digits)
            if isinstance(val, (int, np.integer)):
                return int(val)
            return int(val) if isinstance(val, (float, np.floating)) and float(val).is_integer() else val
        detail.update(
            kind_label=f"用户 {user_id}",
            source=f"datasets/{clean_id}/users.dat + experiments/{exp_id}/tables/*.csv",
            attributes={
                "性别（原始）": _fmt(row.get("Gender")),
                "年龄段（原始）": _fmt(row.get("Age")),
                "职业编号（原始）": _fmt(row.get("Occupation")),
                "邮编（原始）": _fmt(row.get("Zip")),
                "训练期评分数（派生）": _fmt(row.get("rating_count")),
                "训练期平均分（派生）": _fmt(row.get("overall_mean"), 3),
                "K-Means 群体（派生）": _fmt(row.get("ClusterKMeans")),
                "层次聚类群体（派生）": _fmt(row.get("ClusterAgglomerative")),
                "属性说明": "人口属性由用户自愿填写且未经核验；群体与均值来自迭代二训练期画像",
            },
        )
        add(f"user:{user_id}", "user", f"用户 {user_id}")
        rated = sorted(data["user_items"].get(user_id, {}).items(), key=lambda pair: (-pair[1], -popularity.get(pair[0], 0)))[: max(6, limit // 2)]
        for movie, rating in rated:
            add_movie(movie)
            edges.append({"from": f"user:{user_id}", "to": f"movie:{movie}", "relation": "RATED",
                          "label": f"{rating:.0f} 分"})
    elif kind == "movie" and raw.isdigit() and int(raw) in table:
        movie = int(raw)
        detail.update(
            kind_label=table[movie]["title"],
            source=f"datasets/{clean_id}/movies.dat + ratings.dat",
            attributes={
                "电影编号": movie,
                "类型": "、".join(table[movie]["genres"]),
                "训练期评分次数": popularity.get(movie, 0),
                "来源类型": "原始数据事实",
            },
        )
        add_movie(movie)
        raters = sorted(data["item_raters"].get(movie, {}).items(), key=lambda pair: (-pair[1], pair[0]))[: max(4, limit // 4)]
        for user, rating in raters:
            add(f"user:{user}", "user", f"用户 {user}")
            edges.append({"from": f"user:{user}", "to": f"movie:{movie}", "relation": "RATED",
                          "label": f"{rating:.0f} 分"})
        similar = data["similar"]
        neighbours = similar[(similar.MovieID == movie) | (similar.NeighborID == movie)].sort_values("Weight", ascending=False)[: max(3, limit // 6)]
        for row in neighbours.itertuples(index=False):
            other = int(row.NeighborID) if int(row.MovieID) == movie else int(row.MovieID)
            add_movie(other)
            edges.append({"from": f"movie:{movie}", "to": f"movie:{other}", "relation": "SIMILAR",
                          "label": f"{row.Weight:.2f}"})
    elif kind == "genre" and raw:
        available = set(data["movie_genres"].Genre.astype(str))
        genre_name = _resolve_topic(available, raw)
        movies = [movie for movie, values in genres.items() if genre_name in values]
        detail.update(
            kind_label=genre_name,
            source=f"datasets/{clean_id}/movies.dat",
            attributes={"类型": genre_name, "电影数": len(movies), "来源类型": "原始数据事实"},
        )
        add(f"genre:{genre_name}", "genre", genre_name, genre=genre_name)
        movies.sort(key=lambda movie: -popularity.get(movie, 0))
        for movie in movies[:limit]:
            add_movie(movie)
            edges.append({"from": f"movie:{movie}", "to": f"genre:{genre_name}", "relation": "BELONGS_TO"})
    else:
        raise ToolError(f"无法定位节点 {node_id}。示例：user:1、movie:2571、genre:Comedy。")
    kept_nodes = list(nodes.values())[:limit + 4]
    kept_ids = {item["id"] for item in kept_nodes}
    kept_edges = [edge for edge in edges if edge["from"] in kept_ids and edge["to"] in kept_ids]
    return {"detail": detail, "nodes": kept_nodes, "edges": kept_edges,
            "graph": {"graph_id": report["graph_id"], "T1": report["source"]["T1"],
                      "nodes": len(kept_nodes), "relations": len(kept_edges)}}


def graph_status(selection: Selection | None = None) -> dict:
    active = selection or STORE.selection()
    if active.graph_id is None:
        return {"available": False, "ready": False, "reason": "尚未构建或选择知识图谱。",
                "expected": active.to_dict()}
    try:
        report, _ = STORE._report("graph", active.graph_id)
    except VersionError as exc:
        return {"available": False, "ready": False, "graph_id": active.graph_id,
                "reason": str(exc), "expected": active.to_dict()}
    source = report.get("source", {})
    matches_selection = (
        source.get("clean_task_id") == active.clean_task_id
        and source.get("experiment_id") == active.experiment_id
    )
    validation_ok = bool(report.get("validation", {}).get("ok", False))
    try:
        STORE.graph(active.graph_id)
        files_ok = True
        graph_error = None
    except VersionError as exc:
        files_ok = False
        graph_error = str(exc)
    ready = bool(matches_selection and validation_ok and files_ok)
    reason = None
    if not validation_ok:
        reason = "当前知识图谱校验未通过，不能运行推荐、图挖掘与链接分析。"
    elif not files_ok:
        reason = graph_error
    elif not matches_selection:
        reason = "当前知识图谱与所选清洗数据或分析实验不一致，请切换或重新构建图谱。"
    status = graph_summary(report)
    status.update({
        "available": True,
        "ready": ready,
        "matches_selection": matches_selection,
        **({"reason": reason} if reason else {}),
    })
    return status


def recommend_uu(user_id: int, limit: int = 10, exclude_genres: list[str] | None = None,
                 *, k_neighbors: int = 50, min_common: int = 3,
                 selection: Selection | None = None) -> dict:
    report, directory = _context(selection)
    available = set(_data(report["graph_id"], str(directory))["movie_genres"].Genre.astype(str))
    excluded = _resolve_genres(available, exclude_genres)
    payload = _recommend_uucf(report, directory, user_id, limit, excluded,
                              k_neighbors=k_neighbors, min_common=min_common)
    payload.update(graph_id=report["graph_id"], algorithm="uucf")
    payload["params"] = {"k_neighbors": k_neighbors, "similarity": "1/(1+MAD)", "min_common": min_common,
                         "limit": limit, "exclude_genres": sorted(excluded)}
    return payload


def recommend_ii(user_id: int, limit: int = 10, exclude_genres: list[str] | None = None,
                 *, top_k_similar: int = 10, min_common: int = 3,
                 selection: Selection | None = None) -> dict:
    report, directory = _context(selection)
    available = set(_data(report["graph_id"], str(directory))["movie_genres"].Genre.astype(str))
    excluded = _resolve_genres(available, exclude_genres)
    payload = _recommend_iicf(report, directory, user_id, limit, excluded,
                              top_k_similar=top_k_similar, min_common=min_common)
    payload.update(graph_id=report["graph_id"], algorithm="iicf")
    payload["params"] = {"top_k_similar": top_k_similar, "similarity": "1/(1+MAD)", "min_common": min_common,
                         "limit": limit, "exclude_genres": sorted(excluded)}
    return payload


TOOL_DEFINITIONS = [
    {"type": "function", "function": {
        "name": "graph_status", "description": "读取知识图谱的版本、实体与关系数量、覆盖率、校验结果，以及是否与当前清洗数据/实验一致。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "recommend_uu", "description": "基于知识图谱的 User-User 协同过滤推荐。返回电影、预测分、相似邻居对候选电影的评分证据与图谱版本。",
        "parameters": {"type": "object", "properties": {
            "user_id": {"type": "integer", "minimum": 1, "description": "MovieLens 用户编号。"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "exclude_genres": {"type": "array", "items": {"type": "string"}, "maxItems": 5,
                               "description": "排除这些类型的电影。"},
            "k_neighbors": {"type": "integer", "minimum": 5, "maximum": 200, "default": 50,
                            "description": "可选：相似用户邻居上限，默认 50。"},
            "min_common": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3,
                           "description": "可选：计算用户相似度的最少共同评分电影数，默认 3。"},
        }, "required": ["user_id"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "recommend_ii", "description": "基于知识图谱的 Item-Item 协同过滤推荐。返回电影、预测分、目标用户看过的相似电影证据与图谱版本。",
        "parameters": {"type": "object", "properties": {
            "user_id": {"type": "integer", "minimum": 1, "description": "MovieLens 用户编号。"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "exclude_genres": {"type": "array", "items": {"type": "string"}, "maxItems": 5,
                               "description": "排除这些类型的电影。"},
            "top_k_similar": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10,
                              "description": "可选：每部候选电影加权的相似已评电影上限，默认 10。"},
            "min_common": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3,
                           "description": "可选：计算电影相似度的最少共同评分用户数，默认 3。"},
        }, "required": ["user_id"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "mine_louvain", "description": "在电影图投影上用模块度最大化（Louvain）发现社区，返回社区摘要、代表电影、模块度与代表性子图。",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "resolution": {"type": "number", "minimum": 0.5, "maximum": 3.0, "default": 1.0},
            "focus_movie_id": {"type": "integer", "minimum": 1, "description": "可选：查询该电影所在社区。"},
        }, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "mine_kmeans", "description": "对电影图投影的邻接谱嵌入做 K-Means 社区划分，返回社区摘要、轮廓系数、模块度与代表性子图，用于与 Louvain 对照。",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "clusters": {"type": "integer", "minimum": 2, "maximum": 20, "default": 8},
            "focus_movie_id": {"type": "integer", "minimum": 1, "description": "可选：查询该电影所在社区。"},
        }, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "link_pagerank", "description": "在电影图投影上计算 PageRank，返回电影节点重要性排序、分数、收敛信息与耗时。分数表示网络位置，不代表电影质量。",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "damping": {"type": "number", "minimum": 0.5, "maximum": 0.95, "default": 0.85},
        }, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "link_tspr", "description": "在电影图投影上计算主题敏感 PageRank（TSPR），按类型主题调整随机跳转，返回主题关联排序与相对全局排序的变化。",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string", "minLength": 2, "description": "主题类型，例如 Comedy、Drama、Horror。"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "damping": {"type": "number", "minimum": 0.5, "maximum": 0.95, "default": 0.85},
        }, "required": ["topic"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "mine_hierarchical", "description": "在电影图投影的邻接谱嵌入上用 Ward 层次聚类发现社区，返回社区摘要、轮廓系数、模块度与代表性子图，用于与 K-Means 对照。",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "clusters": {"type": "integer", "minimum": 2, "maximum": 20, "default": 8},
            "focus_movie_id": {"type": "integer", "minimum": 1, "description": "可选：查询该电影所在社区。"},
        }, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "link_random_walk", "description": "从指定电影（省略时取加权度最高的电影）出发做带重启的随机游走，返回关联度排序、收敛信息与耗时。",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "damping": {"type": "number", "minimum": 0.5, "maximum": 0.95, "default": 0.85},
            "seed_movie_id": {"type": "integer", "minimum": 1, "description": "可选：随机游走起点电影编号。"},
        }, "additionalProperties": False}}},
]
KG_TOOLS = {item["function"]["name"] for item in TOOL_DEFINITIONS}
KG_TOOL_TASKS = {"graph_status": "graph",
                 "recommend_uu": "recommendation", "recommend_ii": "recommendation",
                 "mine_louvain": "mining", "mine_kmeans": "mining", "mine_hierarchical": "mining",
                 "link_pagerank": "link", "link_tspr": "link", "link_random_walk": "link"}
VALIDATORS = {item["function"]["name"]: Draft202012Validator(item["function"]["parameters"])
              for item in TOOL_DEFINITIONS}


def execute_kg_tool(name: str, arguments: dict, *, selection: Selection | None = None) -> dict:
    if name not in VALIDATORS:
        raise ToolError(f"未登记工具：{name}。")
    try:
        VALIDATORS[name].validate(arguments)
        json.dumps(arguments, allow_nan=False)
    except ValidationError as exc:
        field = ".".join(str(part) for part in exc.absolute_path) or "参数"
        raise ToolError(f"{name} 的 {field} 无效：{exc.message}") from exc
    try:
        if name == "graph_status":
            return graph_status(selection)
        if name == "recommend_uu":
            return recommend_uu(
                arguments["user_id"], arguments.get("limit", 10), arguments.get("exclude_genres"),
                k_neighbors=int(arguments.get("k_neighbors", 50)),
                min_common=int(arguments.get("min_common", 3)),
                selection=selection,
            )
        if name == "recommend_ii":
            return recommend_ii(
                arguments["user_id"], arguments.get("limit", 10), arguments.get("exclude_genres"),
                top_k_similar=int(arguments.get("top_k_similar", 10)),
                min_common=int(arguments.get("min_common", 3)),
                selection=selection,
            )
        if name == "mine_louvain":
            report, directory = _context(selection)
            return _mine_louvain(report, directory, arguments.get("limit", 10),
                                 float(arguments.get("resolution", 1.0)), arguments.get("focus_movie_id"))
        if name == "mine_kmeans":
            report, directory = _context(selection)
            return _mine_kmeans(report, directory, arguments.get("limit", 10),
                                int(arguments.get("clusters", 8)), arguments.get("focus_movie_id"))
        if name == "mine_hierarchical":
            report, directory = _context(selection)
            return _mine_hierarchical(report, directory, arguments.get("limit", 10),
                                      int(arguments.get("clusters", 8)), arguments.get("focus_movie_id"))
        if name == "link_pagerank":
            report, directory = _context(selection)
            payload = _pagerank(report, directory, arguments.get("limit", 10),
                                float(arguments.get("damping", 0.85)), None)
            payload["graph_id"] = report["graph_id"]
            return payload
        if name == "link_random_walk":
            report, directory = _context(selection)
            payload = _random_walk(report, directory, arguments.get("limit", 10),
                                   float(arguments.get("damping", 0.85)), arguments.get("seed_movie_id"))
            payload["graph_id"] = report["graph_id"]
            return payload
        if name == "link_tspr":
            report, directory = _context(selection)
            payload = _pagerank(report, directory, arguments.get("limit", 10),
                                float(arguments.get("damping", 0.85)), arguments["topic"])
            payload["graph_id"] = report["graph_id"]
            return payload
        raise ToolError(f"未登记工具：{name}。")
    except GraphError as exc:
        raise ToolError(str(exc)) from exc
