"""迭代三：电影领域知识图谱的构建、校验与版本存储。

图谱只使用训练期（时间戳 <= T1）的清洗数据，以及迭代二的用户画像/群体/降维结果。
每个图谱版本以不可变编号保存在 runtime/graphs/<graph_id>/，并由 VersionStore 统一登记与切换。
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from versions import STORE, VersionError

BUILDER_VERSION = "kg-builder-v1"
DEFAULT_GRAPH_CONFIG = {
    "high_rating": 4,
    "min_support": 5,
    "top_k": 20,
    "similarity": "jaccard",
    "rating_tables": ["users", "movies", "ratings"],
}


class GraphError(ValueError):
    pass


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_dat(path: Path, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="::", engine="python", names=names, dtype=str,
                       encoding="utf-8", encoding_errors="replace")


def _int_param(value: int, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise GraphError(f"{name} 必须是 {minimum} 至 {maximum} 之间的整数。")
    return value


def graph_summary(report: dict) -> dict:
    return {
        "graph_id": report["graph_id"],
        "built_at": report["built_at"],
        "builder_version": report["builder_version"],
        "source": report["source"],
        "counts": report["counts"],
        "coverage": report["coverage"],
        "validation": report["validation"],
        "config": report["config"],
    }


def _clean_frames(clean_report: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        paths = {name: clean_report["cleaning"][name]["clean_file"] for name in ("users", "movies", "ratings")}
    except KeyError as exc:
        raise GraphError("清洗报告缺少用户、电影或评分文件。") from exc
    users = _read_dat(STORE.artifact_path(paths["users"]), ["UserID", "Gender", "Age", "Occupation", "Zip"])
    movies = _read_dat(STORE.artifact_path(paths["movies"]), ["MovieID", "Title", "Genres"])
    ratings = _read_dat(STORE.artifact_path(paths["ratings"]), ["UserID", "MovieID", "Rating", "Timestamp"])
    for frame, columns in ((users, ["UserID"]), (movies, ["MovieID"]), (ratings, ["UserID", "MovieID"])):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    ratings["Rating"] = pd.to_numeric(ratings["Rating"], errors="coerce")
    ratings["Timestamp"] = pd.to_numeric(ratings["Timestamp"], errors="coerce").astype("Int64")
    ratings = ratings.dropna(subset=["UserID", "MovieID", "Rating", "Timestamp"]).copy()
    ratings["Rating"] = ratings["Rating"].astype(int)
    ratings["Timestamp"] = ratings["Timestamp"].astype("int64")
    return users, movies, ratings


def _profile_frames(experiment_report: dict, directory: Path) -> dict[str, pd.DataFrame]:
    tables = directory / "tables"
    frames: dict[str, pd.DataFrame] = {}
    for name in ("user_profiles", "kmeans_assignments", "agglomerative_assignments",
                 "pca_coordinates", "truncated_svd_coordinates"):
        path = tables / f"{name}.csv"
        if path.is_file():
            frames[name] = pd.read_csv(path)
    return frames


def _movie_similarity(ratings: pd.DataFrame, movie_ids: pd.Index, config: dict) -> pd.DataFrame:
    """高分共评上的 Jaccard 相似度，支撑数 >= min_support，每部电影保留 top_k 邻居。"""
    binary = ratings[ratings.Rating >= config["high_rating"]]
    movie_index = {int(movie): pos for pos, movie in enumerate(movie_ids)}
    user_index = {int(user): pos for pos, user in enumerate(sorted(binary.UserID.unique()))}
    rows = binary.MovieID.map(movie_index)
    cols = binary.UserID.map(user_index)
    valid = rows.notna() & cols.notna()
    matrix = sparse.csr_matrix(
        (np.ones(int(valid.sum()), dtype=np.float32), (rows[valid].astype(int), cols[valid].astype(int))),
        shape=(len(movie_ids), len(user_index)),
    )
    co = (matrix @ matrix.T).tocsr()
    degree = np.asarray(matrix.sum(axis=1)).ravel()

    edges = []
    for i in range(len(movie_ids)):
        row = co.getrow(i)
        if row.nnz == 0:
            continue
        js = row.indices
        support = row.data.astype(np.float32)
        keep = (js != i) & (support >= config["min_support"])
        if not keep.any():
            continue
        js, support = js[keep], support[keep]
        weight = support / (degree[i] + degree[js] - support)
        order = np.argsort(-weight, kind="stable")[: config["top_k"]]
        for pos in order:
            j = int(js[pos])
            edges.append((int(movie_ids[i]), int(movie_ids[j]), float(weight[pos]), int(support[pos])))
    frame = pd.DataFrame(edges, columns=["MovieID", "NeighborID", "Weight", "Support"])
    if frame.empty:
        return frame
    reverse = frame.rename(columns={"MovieID": "NeighborID", "NeighborID": "MovieID"})
    return pd.concat([frame, reverse[frame.columns]], ignore_index=True).drop_duplicates(
        subset=["MovieID", "NeighborID"]).reset_index(drop=True)


def build_graph(clean_task_id: str | None = None, experiment_id: str | None = None,
                *, high_rating: int = 4, min_support: int = 5, top_k: int = 20,
                graph_id: str | None = None) -> dict:
    started = time.time()
    config = {
        **DEFAULT_GRAPH_CONFIG,
        "high_rating": _int_param(high_rating, "high_rating", 1, 5),
        "min_support": _int_param(min_support, "min_support", 1, 100),
        "top_k": _int_param(top_k, "top_k", 1, 100),
    }
    try:
        clean = STORE.clean(clean_task_id)
        experiment, directory = STORE.experiment(experiment_id)
    except VersionError as exc:
        raise GraphError(str(exc)) from exc
    if experiment["source_task_id"] != clean["task_id"]:
        raise GraphError("实验的训练来源与所选清洗数据不一致，不能构建图谱。")
    if experiment["boundaries"] != clean["boundaries"]:
        raise GraphError("实验与清洗数据的时间边界不一致。")
    t1 = int(clean["boundaries"]["T1_epoch"])

    users, movies, all_ratings = _clean_frames(clean)
    ratings = all_ratings[all_ratings.Timestamp <= t1].copy()
    if ratings.empty:
        raise GraphError("训练期没有可用评分，无法构建图谱。")

    known_users = set(users.UserID.dropna().astype(int))
    known_movies = set(movies.MovieID.dropna().astype(int))
    unknown_users = int((~ratings.UserID.astype(int).isin(known_users)).sum())
    unknown_movies = int((~ratings.MovieID.astype(int).isin(known_movies)).sum())
    if unknown_users or unknown_movies:
        raise GraphError(f"评分引用了不存在的实体：用户 {unknown_users} 条、电影 {unknown_movies} 条。")

    movies = movies[movies.MovieID.notna()].copy()
    movies["MovieID"] = movies.MovieID.astype(int)
    movies["Title"] = movies.Title.fillna("")
    movies["Genres"] = movies.Genres.fillna("")
    genre_pairs = []
    for movie_id, value in zip(movies.MovieID, movies.Genres):
        for genre in [item for item in str(value).split("|") if item]:
            genre_pairs.append((movie_id, genre))
    movie_genres = pd.DataFrame(genre_pairs, columns=["MovieID", "Genre"]).drop_duplicates()
    genres = pd.Index(sorted(movie_genres.Genre.unique()))
    if len(genres) == 0:
        raise GraphError("电影数据缺少类型字段，无法构建知识图谱。")

    profiles = _profile_frames(experiment, directory)
    user_attrs = users[["UserID", "Gender", "Age", "Occupation", "Zip"]].copy()
    user_attrs["UserID"] = user_attrs.UserID.astype(int)
    if "user_profiles" in profiles:
        profile_df = profiles["user_profiles"]
        user_attrs = user_attrs.merge(profile_df, on="UserID", how="left")
    if "kmeans_assignments" in profiles:
        user_attrs = user_attrs.merge(
            profiles["kmeans_assignments"].rename(columns={"cluster": "ClusterKMeans"}), on="UserID", how="left")
    if "agglomerative_assignments" in profiles:
        user_attrs = user_attrs.merge(
            profiles["agglomerative_assignments"].rename(columns={"cluster": "ClusterAgglomerative"}), on="UserID", how="left")
    for name, prefix in (("pca_coordinates", "PCA"), ("truncated_svd_coordinates", "SVD")):
        if name in profiles:
            frame = profiles[name]
            coord_cols = [column for column in frame.columns if column.startswith("component_")]
            if not coord_cols:
                excluded_cols = {"UserID", "kmeans", "agglomerative"}
                coord_cols = [column for column in frame.columns
                              if column not in excluded_cols and not column.startswith("cluster")]
            columns = {column: f"{prefix}{index}" for index, column in enumerate(coord_cols, 1)}
            user_attrs = user_attrs.merge(frame[["UserID", *columns]].rename(columns=columns), on="UserID", how="left")

    similar = _movie_similarity(ratings, pd.Index(sorted(known_movies)), config)
    if similar.empty:
        raise GraphError("高分共评不足以形成电影相似关系，请降低支撑数或检查训练期数据。")

    movie_ids = set(ratings.MovieID.astype(int))
    train_users = set(ratings.UserID.astype(int))
    test_users = set(all_ratings.loc[all_ratings.Timestamp > t1, "UserID"].astype(int)) - train_users
    split = clean.get("time_split", {}).get("after", {})
    nodes = len(user_attrs) + len(movies) + len(genres)
    edges = len(ratings) + len(movie_genres) + len(similar)

    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    check("实体编号唯一", users.UserID.is_unique and movies.MovieID.is_unique, "用户与电影编号均唯一")
    check("评分时间不晚于 T1", bool((ratings.Timestamp <= t1).all()), f"T1={t1}，最大时间戳 {int(ratings.Timestamp.max())}")
    check("关系端点存在", unknown_users == 0 and unknown_movies == 0, "全部评分端点均存在于用户与电影实体")
    check("电影类型覆盖", movies.Genres.str.len().gt(0).mean() >= 0.95,
          f"{movies.Genres.str.len().gt(0).mean():.1%} 的电影带类型")
    check("相似边对称", bool((similar.rename(columns={"MovieID": "NeighborID", "NeighborID": "MovieID"})
                              .merge(similar, on=["MovieID", "NeighborID"]).shape[0] == len(similar))),
          f"{len(similar)} 条相似边")
    check("版本一致", experiment["source_task_id"] == clean["task_id"], "实验来源与清洗版本一致")
    ok = all(item["ok"] for item in checks)

    graph_id = graph_id or f"kg-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    try:
        target = STORE.report_path("graph", graph_id).parent
        target.mkdir(parents=True, exist_ok=False)
    except (VersionError, FileExistsError) as exc:
        raise GraphError(f"无法创建图谱目录：{graph_id}") from exc
    user_attrs.to_csv(target / "users.csv", index=False)
    movies[["MovieID", "Title", "Genres"]].to_csv(target / "movies.csv", index=False)
    pd.DataFrame({"Genre": genres}).to_csv(target / "genres.csv", index=False)
    ratings[["UserID", "MovieID", "Rating", "Timestamp"]].to_csv(target / "ratings.csv", index=False)
    movie_genres.to_csv(target / "movie_genres.csv", index=False)
    similar.to_csv(target / "similar.csv", index=False)

    report = {
        "status": "completed",
        "graph_id": graph_id,
        "builder_version": BUILDER_VERSION,
        "built_at": _now(),
        "seconds": round(time.time() - started, 3),
        "source": {
            "clean_task_id": clean["task_id"],
            "cleaned_data_version": clean["cleaned_data_version"],
            "rule_version": clean["rule_version"],
            "experiment_id": experiment["experiment_id"],
            "T1": clean["boundaries"]["T1"],
            "T1_epoch": t1,
            "T2": clean["boundaries"]["T2"],
        },
        "config": config,
        "counts": {
            "nodes": nodes, "edges": edges,
            "users": len(user_attrs), "movies": len(movies), "genres": len(genres),
            "ratings": len(ratings), "movie_genre_edges": len(movie_genres),
            "similarity_edges": len(similar),
            "rated_movies": len(movie_ids),
            "train_ratings": len(ratings),
            "validation_ratings": int(split.get("validation", 0)),
            "test_ratings": int(split.get("test", 0)),
            "users_with_train_ratings": len(train_users),
            "movies_with_train_ratings": len(movie_ids),
            "movies_without_train_ratings": len(known_movies - movie_ids),
            "test_users_without_training": len(test_users),
            "profiled_users": int(user_attrs["ClusterKMeans"].notna().sum()) if "ClusterKMeans" in user_attrs else 0,
        },
        "coverage": {
            "movies_with_genre": float(movies.Genres.str.len().gt(0).mean()),
            "users_with_profile": float(user_attrs["overall_mean"].notna().mean()) if "overall_mean" in user_attrs else 0.0,
            "users_with_cluster": float(user_attrs.get("ClusterKMeans", pd.Series(dtype=float)).notna().mean()),
            "users_with_projection": float(user_attrs["PCA1"].notna().mean()) if "PCA1" in user_attrs else 0.0,
            "rated_movie_share": round(len(movie_ids) / max(len(movies), 1), 4),
        },
        "validation": {"ok": ok, "checks": checks, "anomalies": []},
        "provenance": {
            "users": f"datasets/{clean['task_id']}/users.dat",
            "movies": f"datasets/{clean['task_id']}/movies.dat",
            "ratings": f"datasets/{clean['task_id']}/ratings.dat",
            "profiles": f"experiments/{experiment['experiment_id']}/tables/*.csv",
            "train_cutoff": clean["boundaries"]["T1"],
            "observed": ["users", "movies", "genres", "ratings", "movie_genres"],
            "derived": ["user_profile", "user_cluster", "user_projection", "movie_similarity"],
        },
    }
    try:
        STORE.publish("graph", report)
    except VersionError as exc:
        raise GraphError(str(exc)) from exc
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 MovieLens 知识图谱")
    parser.add_argument("--clean-task", help="清洗任务编号；省略时使用当前所选清洗数据")
    parser.add_argument("--experiment", help="分析实验编号；省略时使用当前所选实验")
    parser.add_argument("--high-rating", type=int, default=4)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(build_graph(
        args.clean_task, args.experiment,
        high_rating=args.high_rating, min_support=args.min_support, top_k=args.top_k,
    ), ensure_ascii=False, indent=2))
