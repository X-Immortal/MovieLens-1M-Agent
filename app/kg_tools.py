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

from kg import GraphError, active_graph, graph_summary
from versions import STORE


class ToolError(ValueError):
    pass


def _context() -> tuple[dict, Path]:
    try:
        current = active_graph()
    except GraphError as exc:
        raise ToolError(str(exc)) from exc
    if current is None:
        raise ToolError("知识图谱尚未构建，请先在“分析资料”中构建图谱。")
    report, directory = current
    selection = STORE.selection()
    source = report["source"]
    if source["clean_task_id"] != selection.clean_task_id or source["experiment_id"] != selection.experiment_id:
        raise ToolError("当前知识图谱与所选清洗数据或分析实验不一致，请重新构建图谱。")
    return report, directory


@lru_cache(maxsize=2)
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
    return {
        "users": users,
        "movies": movies,
        "ratings": ratings,
        "movie_genres": movie_genres,
        "similar": similar,
        "user_items": user_items,
        "item_raters": item_raters,
        "popularity": ratings.groupby("MovieID").size().to_dict(),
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


def _recommend_uucf(report: dict, directory: Path, user_id: int, limit: int, excluded: set[str]) -> dict:
    data = _data(report["graph_id"], str(directory))
    user_items = data["user_items"]
    if user_id not in user_items:
        raise ToolError(f"未知 UserID：{user_id}。")
    items = user_items[user_id]
    if len(items) < 3:
        raise ToolError(f"用户 {user_id} 训练期只有 {len(items)} 条评分，历史不足，无法推荐。")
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
                  for other in overlap if overlap[other] >= 3}
    if not similarity:
        raise ToolError("没有共同评分不少于 3 条的相似用户，无法进行 UUCF 推荐。")
    neighbors = sorted(similarity.items(), key=lambda pair: (-pair[1], pair[0]))[:50]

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
    return {"user_id": user_id, "items": items_out,
            "metrics": {"neighbors": len(neighbors), "max_similarity": round(neighbors[0][1], 4),
                        "mean_similarity": round(float(np.mean([s for _, s in neighbors])), 4),
                        "candidate_movies": len(scores_sum)}}


def _recommend_iicf(report: dict, directory: Path, user_id: int, limit: int, excluded: set[str]) -> dict:
    data = _data(report["graph_id"], str(directory))
    user_items = data["user_items"]
    if user_id not in user_items:
        raise ToolError(f"未知 UserID：{user_id}。")
    items = user_items[user_id]
    if len(items) < 3:
        raise ToolError(f"用户 {user_id} 训练期只有 {len(items)} 条评分，历史不足，无法推荐。")
    seen = set(items)
    item_raters = data["item_raters"]
    counts: dict[tuple[int, int], int] = defaultdict(int)
    differences: dict[tuple[int, int], float] = defaultdict(float)
    for rated, rating in items.items():
        for other, other_rating in item_raters[rated].items():
            if other == user_id:
                continue
            for movie, movie_rating in user_items[other].items():
                if movie in seen or movie == rated:
                    continue
                key = (movie, rated)
                counts[key] += 1
                differences[key] += abs(movie_rating - rating)
    per_movie: dict[int, list[tuple[float, int, float]]] = defaultdict(list)
    for (movie, rated), count in counts.items():
        if count >= 3:
            similarity = 1.0 / (1.0 + differences[(movie, rated)] / count)
            per_movie[movie].append((similarity, rated, items[rated]))
    genres = _genre_index(data["movie_genres"])
    scored = []
    for movie, pairs in per_movie.items():
        if _excluded(movie, genres, excluded):
            continue
        pairs.sort(key=lambda row: (-row[0], row[1]))
        top = pairs[:10]
        weight = sum(pair[0] for pair in top)
        score = sum(pair[0] * pair[2] for pair in top) / weight
        scored.append((score, movie, top))
    if not scored:
        raise ToolError("没有可用的相似电影，无法进行 IICF 推荐。")
    scored.sort(key=lambda row: (-row[0], -data["popularity"].get(row[1], 0), row[1]))
    table = _movie_table(data["movies"])
    items_out = []
    for rank, (score, movie, top) in enumerate(scored[:limit], 1):
        items_out.append({
            "rank": rank, "movie_id": movie, "title": table[movie]["title"],
            "genres": table[movie]["genres"], "score": round(float(score), 4),
            "neighbors": len(top),
            "evidence": [{"type": "similar_movie", "movie_id": rated,
                          "title": table[rated]["title"], "similarity": round(sim, 4),
                          "user_rating": rating,
                          "path": [
                              {"from": f"user:{user_id}", "to": f"movie:{rated}", "relation": "RATED",
                               "rating": rating},
                              {"from": f"movie:{rated}", "to": f"movie:{movie}", "relation": "SIMILAR",
                               "weight": round(sim, 4)},
                          ]} for sim, rated, rating in top[:3]],
        })
    return {"user_id": user_id, "items": items_out,
            "metrics": {"similar_movies": int(np.mean([len(v) for v in per_movie.values()])),
                        "candidate_movies": len(scored)}}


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
    rows = []
    for community_id in order[:limit]:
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
    focus = (extra or {}).get("focus_movie_id")
    subgraph = {"nodes": [], "edges": []}
    if rows:
        chosen = [row["community"] for row in rows[:3]]
        members = set(movie for community_id in chosen for movie in communities[community_id])
        edges = [(u, v, graph[u][v]["weight"]) for u, v in graph.edges() if u in members and v in members]
        edges.sort(key=lambda row: -row[2])
        kept = edges[:80]
        nodes = sorted({node for edge in kept for node in edge[:2]})
        subgraph = {"nodes": [{"id": node, "title": table[node]["title"],
                               "community": next((row["community"] for row in rows if node in communities[row["community"]]), -1)}
                              for node in nodes],
                    "edges": [{"source": u, "target": v, "weight": round(float(w), 4)} for u, v, w in kept]}
    payload = {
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


def _mine_louvain(report: dict, directory: Path, limit: int, resolution: float, focus_movie_id: int | None) -> dict:
    started = time.time()
    graph = _movie_graph(report, directory)
    if graph.number_of_edges() == 0:
        raise ToolError("电影图投影为空，无法进行社区发现。")
    if focus_movie_id is not None and focus_movie_id not in graph:
        raise ToolError(f"电影 {focus_movie_id} 不在图投影中。")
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
    nodes, _matrix, embedding = _movie_embedding(data)
    labels = KMeans(n_clusters=clusters, n_init=10, random_state=42).fit_predict(embedding)
    communities = [sorted(nodes[pos] for pos in np.where(labels == label)[0]) for label in range(clusters)]
    graph = _movie_graph(report, directory).subgraph(nodes)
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
    nodes, _matrix, embedding = _movie_embedding(data)
    labels = AgglomerativeClustering(n_clusters=clusters, linkage="ward").fit_predict(embedding)
    communities = [sorted(nodes[pos] for pos in np.where(labels == label)[0]) for label in range(clusters)]
    graph = _movie_graph(report, directory).subgraph(nodes)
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


def _pagerank(report: dict, directory: Path, limit: int, damping: float, topic: str | None) -> dict:
    started = time.time()
    data = _data(report["graph_id"], str(directory))
    nodes, matrix, transition, degree = _transition(data)
    n = len(nodes)
    if topic:
        genres = _genre_index(data["movie_genres"])
        if topic not in set(data["movie_genres"].Genre.astype(str)):
            raise ToolError(f"未知主题类型：{topic}。可选：{', '.join(sorted(set(data['movie_genres'].Genre.astype(str))))}。")
        restart = np.array([1.0 if topic in genres.get(int(movie), []) else 0.0 for movie in nodes])
        if restart.sum() == 0:
            raise ToolError(f"主题 {topic} 没有对应电影。")
        restart = restart / restart.sum()
        method = "tspr"
    else:
        restart = np.full(n, 1.0 / n)
        method = "pagerank"
    scores = restart.copy()
    residual = math.inf
    iterations = 0
    for iterations in range(1, 201):
        updated = damping * transition.dot(scores) + (1 - damping) * restart
        residual = float(np.abs(updated - scores).sum())
        scores = updated
        if residual < 1e-10:
            break
    table = _movie_table(data["movies"])
    order = np.argsort(-scores)[:limit]
    items = [{"rank": rank, "movie_id": int(nodes[position]), "title": table[int(nodes[position])]["title"],
              "score": round(float(scores[position]), 6), "degree": round(float(degree[position]), 4),
              "genres": table[int(nodes[position])]["genres"]}
             for rank, position in enumerate(order, 1)]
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
    scores = restart.copy()
    residual = math.inf
    iterations = 0
    for iterations in range(1, 201):
        updated = damping * transition.dot(scores) + (1 - damping) * restart
        residual = float(np.abs(updated - scores).sum())
        scores = updated
        if residual < 1e-10:
            break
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


def graph_neighbors(node_id: str, limit: int = 60) -> dict:
    """以某个实体为中心返回可视化子图与实体详情。"""
    report, directory = _context()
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
    detail: dict = {"node": node_id, "type": kind, "source": "datasets/<clean_task_id>",
                    "train_cutoff": report["source"]["T1"], "graph_id": report["graph_id"]}
    if kind == "user" and raw.isdigit() and int(raw) in data["user_items"]:
        user_id = int(raw)
        row = users.loc[user_id] if user_id in users.index else {}
        detail.update(kind_label=f"用户 {user_id}", attributes={
            "性别": row.get("Gender", "—"), "年龄段": row.get("Age", "—"),
            "职业编号": row.get("Occupation", "—"), "邮编": row.get("Zip", "—"),
            "K-Means 群体": row.get("ClusterKMeans", "—"), "来源": "users.dat",
            "来源类型": "原始数据事实"})
        add(f"user:{user_id}", "user", f"用户 {user_id}")
        rated = sorted(data["user_items"][user_id].items(), key=lambda pair: (-pair[1], -popularity.get(pair[0], 0)))[: max(6, limit // 2)]
        for movie, rating in rated:
            add_movie(movie)
            edges.append({"from": f"user:{user_id}", "to": f"movie:{movie}", "relation": "RATED",
                          "label": f"{rating:.0f} 分"})
    elif kind == "movie" and raw.isdigit() and int(raw) in table:
        movie = int(raw)
        detail.update(kind_label=table[movie]["title"], attributes={
            "电影编号": movie, "类型": "、".join(table[movie]["genres"]),
            "训练期评分次数": popularity.get(movie, 0), "来源": "movies.dat / ratings.dat",
            "来源类型": "原始数据事实"})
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
        detail.update(kind_label=raw, attributes={"类型": raw, "电影数": len(genres), "来源": "movies.dat",
                                                  "来源类型": "原始数据事实"})
        add(f"genre:{raw}", "genre", raw, genre=raw)
        movies = [movie for movie, values in genres.items() if raw in values]
        movies.sort(key=lambda movie: -popularity.get(movie, 0))
        for movie in movies[:limit]:
            add_movie(movie)
            edges.append({"from": f"movie:{movie}", "to": f"genre:{raw}", "relation": "BELONGS_TO"})
    else:
        raise ToolError(f"无法定位节点 {node_id}。示例：user:1、movie:2571、genre:Comedy。")
    return {"detail": detail, "nodes": list(nodes.values())[:limit + 4], "edges": edges,
            "graph": {"graph_id": report["graph_id"], "T1": report["source"]["T1"],
                      "nodes": len(nodes), "relations": len(edges)}}


def graph_status() -> dict:
    current = active_graph()
    selection = STORE.selection()
    if current is None:
        return {"available": False, "reason": "尚未构建知识图谱。",
                "expected": {"clean_task_id": selection.clean_task_id, "experiment_id": selection.experiment_id}}
    report, _ = current
    status = graph_summary(report)
    status.update({
        "available": True,
        "matches_selection": report["source"]["clean_task_id"] == selection.clean_task_id
                             and report["source"]["experiment_id"] == selection.experiment_id,
    })
    return status


def recommend_uu(user_id: int, limit: int = 10, exclude_genres: list[str] | None = None) -> dict:
    report, directory = _context()
    excluded = {str(genre) for genre in (exclude_genres or [])}
    available = set(_data(report["graph_id"], str(directory))["movie_genres"].Genre.astype(str))
    unknown = excluded - available
    if unknown:
        raise ToolError(f"未知类型：{', '.join(sorted(unknown))}。")
    payload = _recommend_uucf(report, directory, user_id, limit, excluded)
    payload.update(graph_id=report["graph_id"], algorithm="uucf")
    payload["params"] = {"k_neighbors": 10, "similarity": "1/(1+MAD)", "min_common": 3,
                         "limit": limit, "exclude_genres": sorted(excluded)}
    return payload


def recommend_ii(user_id: int, limit: int = 10, exclude_genres: list[str] | None = None) -> dict:
    report, directory = _context()
    excluded = {str(genre) for genre in (exclude_genres or [])}
    available = set(_data(report["graph_id"], str(directory))["movie_genres"].Genre.astype(str))
    unknown = excluded - available
    if unknown:
        raise ToolError(f"未知类型：{', '.join(sorted(unknown))}。")
    payload = _recommend_iicf(report, directory, user_id, limit, excluded)
    payload.update(graph_id=report["graph_id"], algorithm="iicf")
    payload["params"] = {"k_neighbors": 10, "similarity": "1/(1+MAD)", "min_common": 3,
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
        }, "required": ["user_id"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "recommend_ii", "description": "基于知识图谱的 Item-Item 协同过滤推荐。返回电影、预测分、目标用户看过的相似电影证据与图谱版本。",
        "parameters": {"type": "object", "properties": {
            "user_id": {"type": "integer", "minimum": 1, "description": "MovieLens 用户编号。"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
            "exclude_genres": {"type": "array", "items": {"type": "string"}, "maxItems": 5,
                               "description": "排除这些类型的电影。"},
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


def execute_kg_tool(name: str, arguments: dict) -> dict:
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
            return graph_status()
        if name == "recommend_uu":
            return recommend_uu(arguments["user_id"], arguments.get("limit", 10), arguments.get("exclude_genres"))
        if name == "recommend_ii":
            return recommend_ii(arguments["user_id"], arguments.get("limit", 10), arguments.get("exclude_genres"))
        if name == "mine_louvain":
            report, directory = _context()
            return _mine_louvain(report, directory, arguments.get("limit", 10),
                                 float(arguments.get("resolution", 1.0)), arguments.get("focus_movie_id"))
        if name == "mine_kmeans":
            report, directory = _context()
            return _mine_kmeans(report, directory, arguments.get("limit", 10),
                                int(arguments.get("clusters", 8)), arguments.get("focus_movie_id"))
        if name == "mine_hierarchical":
            report, directory = _context()
            return _mine_hierarchical(report, directory, arguments.get("limit", 10),
                                      int(arguments.get("clusters", 8)), arguments.get("focus_movie_id"))
        if name == "link_pagerank":
            report, directory = _context()
            payload = _pagerank(report, directory, arguments.get("limit", 10),
                                float(arguments.get("damping", 0.85)), None)
            payload["graph_id"] = report["graph_id"]
            return payload
        if name == "link_random_walk":
            report, directory = _context()
            payload = _random_walk(report, directory, arguments.get("limit", 10),
                                   float(arguments.get("damping", 0.85)), arguments.get("seed_movie_id"))
            payload["graph_id"] = report["graph_id"]
            return payload
        if name == "link_tspr":
            report, directory = _context()
            payload = _pagerank(report, directory, arguments.get("limit", 10),
                                float(arguments.get("damping", 0.85)), arguments["topic"])
            payload["graph_id"] = report["graph_id"]
            return payload
        raise ToolError(f"未登记工具：{name}。")
    except GraphError as exc:
        raise ToolError(str(exc)) from exc
