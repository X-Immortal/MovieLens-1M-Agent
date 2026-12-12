"""Single-genre PCA reduction and K-Means clustering evaluation tools (Iteration 4)."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from ml_experiment import read_clean
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from versions import RUNTIME, STORE, Selection, VersionError, write_json

ALL_GENRES: tuple[str, ...] = (
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)

PCA_CANDIDATE_DIMS: tuple[int, ...] = (2, 4, 6, 8, 10, 12)
PCA_TOP_K_NEIGHBORS = 10
PCA_RETENTION_THRESHOLD = 0.80
PCA_VARIANCE_THRESHOLD = 0.80
PCA_FALLBACK_RETAINED_THRESHOLD = 8

KMEANS_CANDIDATE_KS: tuple[int, ...] = (2, 3, 4, 5, 6)
KMEANS_PARAMS: dict = {
    "init": "k-means++",
    "random_state": 42,
    "n_init": 20,
    "max_iter": 300,
    "tol": 1e-4,
    "algorithm": "lloyd",
}
KMEANS_SILHOUETTE_TIE_TOL = 1e-12

SPLIT_SEED = 42
MIN_TOTAL_RATINGS = 20
MIN_HIGH_RATINGS_GLOBAL = 1
MIN_HIGH_RATINGS_GENRE = 5
HIGH_RATING_THRESHOLD = 4
AUDIT_SAMPLE_MAX = 32


class GenreEvalError(ValueError):
    pass


def equidistant_indices(n: int, max_samples: int = AUDIT_SAMPLE_MAX) -> list[int]:
    """Select m = min(max_samples, n) equidistant indices on [0, n - 1]."""
    if n <= 0:
        return []
    m = min(max_samples, n)
    if m == 1:
        return [0]
    return [int(math.floor(i * (n - 1) / (m - 1))) for i in range(m)]


def _iter4_root(clean_task_id: str) -> Path:
    return RUNTIME / "iteration4" / clean_task_id


def _safe_genre_slug(genre: str) -> str:
    return genre.lower().replace("'", "").replace(" ", "_")


def _load_or_build_profiles_and_split(clean_task_id: str | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    """Build 18-genre high-rating proportion profiles (<= T1) and global 64/16/20 split manifest."""
    try:
        clean_report = STORE.clean(clean_task_id)
    except VersionError as exc:
        raise GenreEvalError(str(exc)) from exc

    resolved_task_id = clean_report["task_id"]
    return _cached_profiles_and_split(resolved_task_id)


@lru_cache(maxsize=2)
def _cached_profiles_and_split(clean_task_id: str) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    clean_report = STORE.clean(clean_task_id)
    ratings, _, movies = read_clean(clean_report)
    t1_epoch = clean_report["boundaries"]["T1_epoch"]

    valid_ratings = ratings.loc[ratings["Timestamp"] <= t1_epoch, ["UserID", "MovieID", "Rating"]]
    total_counts = valid_ratings.groupby("UserID").size().rename("total_ratings")
    high_ratings = valid_ratings.loc[valid_ratings["Rating"] >= HIGH_RATING_THRESHOLD, ["UserID", "MovieID"]]
    high_counts = high_ratings.groupby("UserID").size().rename("high_ratings")

    user_summary = pd.concat([total_counts, high_counts], axis=1).fillna(0)
    eligible_ids = sorted(
        int(uid)
        for uid, row in user_summary.iterrows()
        if int(row["total_ratings"]) >= MIN_TOTAL_RATINGS and int(row["high_ratings"]) >= MIN_HIGH_RATINGS_GLOBAL
    )
    if not eligible_ids:
        raise GenreEvalError("截至 T1 没有满足评分不少于 20 条且至少有一条高分条件的用户。")

    eligible_set = set(eligible_ids)
    high_eligible = high_ratings.loc[high_ratings["UserID"].isin(eligible_set)]
    joined = high_eligible.merge(movies[["MovieID", "genres"]], on="MovieID", how="left")
    exploded = joined.assign(genre=joined["genres"].str.split("|")).explode("genre")

    counts_pivot = (
        exploded.groupby(["UserID", "genre"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=eligible_ids, columns=list(ALL_GENRES), fill_value=0)
        .astype(np.int64)
    )
    counts_pivot.index.name = "UserID"

    row_sums = counts_pivot.sum(axis=1).to_numpy(dtype=np.float64)
    if np.any(row_sums <= 0):
        raise GenreEvalError("存在高分类型计数和为 0 的异常用户，无法构建占比画像。")
    proportions = counts_pivot.div(row_sums, axis=0).astype(np.float64)

    root = _iter4_root(clean_task_id)
    split_path = root / "global_split.json"
    if split_path.is_file():
        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    else:
        n_users = len(eligible_ids)
        rng = np.random.default_rng(SPLIT_SEED)
        permuted = rng.permutation(np.array(eligible_ids, dtype=np.int64)).tolist()
        fit_end = int(math.floor(0.64 * n_users))
        val_end = int(math.floor(0.80 * n_users))
        split_manifest = {
            "clean_task_id": clean_task_id,
            "cleaned_data_version": clean_report["cleaned_data_version"],
            "T1": clean_report["boundaries"]["T1"],
            "T1_epoch": t1_epoch,
            "seed": SPLIT_SEED,
            "genres": list(ALL_GENRES),
            "profile_policy": "截至 T1 评分>=20且高分(>=4)>=1的用户；按18类电影高分次数占比构建画像，多类型分别计数，按类型英文名升序，不做逐维标准化。",
            "total_eligible_users": n_users,
            "split_counts": {
                "fit": fit_end,
                "val": val_end - fit_end,
                "test": n_users - val_end,
            },
            "splits": {
                "fit": sorted(permuted[:fit_end]),
                "val": sorted(permuted[fit_end:val_end]),
                "test": sorted(permuted[val_end:]),
            },
        }
        write_json(split_path, split_manifest)

    return clean_report, proportions, counts_pivot, split_manifest


def _validate_genre(genre: str) -> str:
    if not isinstance(genre, str) or genre not in ALL_GENRES:
        raise GenreEvalError(f"不支持的电影类型：{genre}。可选类型：{', '.join(ALL_GENRES)}。")
    return genre


def _genre_split_matrices(
    genre: str,
    proportions: pd.DataFrame,
    counts_pivot: pd.DataFrame,
    split_manifest: dict,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Filter each global split to users with >= 5 high ratings in `genre`, sorted by UserID asc."""
    qualified = set(counts_pivot.index[counts_pivot[genre] >= MIN_HIGH_RATINGS_GENRE].astype(int).tolist())
    ids_by_split: dict[str, np.ndarray] = {}
    x_by_split: dict[str, np.ndarray] = {}
    for split_name in ("fit", "val", "test"):
        split_ids = sorted(uid for uid in split_manifest["splits"][split_name] if uid in qualified)
        ids_by_split[split_name] = np.array(split_ids, dtype=np.int64)
        if split_ids:
            x_by_split[split_name] = proportions.loc[split_ids, list(ALL_GENRES)].to_numpy(dtype=np.float64)
        else:
            x_by_split[split_name] = np.empty((0, len(ALL_GENRES)), dtype=np.float64)
    return ids_by_split, x_by_split


def _top_k_neighbors(
    query_x: np.ndarray,
    gallery_x: np.ndarray,
    gallery_ids: np.ndarray,
    k: int = PCA_TOP_K_NEIGHBORS,
) -> np.ndarray:
    """Return top-k nearest gallery UserIDs for each query row (Euclidean, tie-break by UserID asc)."""
    # Compute squared Euclidean distances stably: ||q - g||^2 = ||q||^2 + ||g||^2 - 2 q.g
    q_sq = np.sum(query_x * query_x, axis=1, keepdims=True)
    g_sq = np.sum(gallery_x * gallery_x, axis=1, keepdims=True).T
    dist_sq = np.maximum(0.0, q_sq + g_sq - 2.0 * (query_x @ gallery_x.T))
    dists = np.sqrt(dist_sq)
    n_queries = query_x.shape[0]
    result = np.empty((n_queries, k), dtype=np.int64)
    for i in range(n_queries):
        order = np.lexsort((gallery_ids, dists[i]))
        result[i] = gallery_ids[order[:k]]
    return result


def _retention_counts(orig_neighbors: np.ndarray, red_neighbors: np.ndarray) -> np.ndarray:
    counts = np.empty(orig_neighbors.shape[0], dtype=np.int64)
    for i in range(orig_neighbors.shape[0]):
        counts[i] = len(set(orig_neighbors[i].tolist()) & set(red_neighbors[i].tolist()))
    return counts


def evaluate_genre_pca(genre: str, *, clean_task_id: str | None = None) -> dict:
    """Task 2.1 / 2.2 single-genre PCA reduction, dimension selection, test & neighbor audit."""
    genre = _validate_genre(genre)
    clean_report, proportions, counts_pivot, split_manifest = _load_or_build_profiles_and_split(clean_task_id)
    resolved_task_id = clean_report["task_id"]
    ids_by_split, x_by_split = _genre_split_matrices(genre, proportions, counts_pivot, split_manifest)

    n_fit = len(ids_by_split["fit"])
    n_val = len(ids_by_split["val"])
    n_test = len(ids_by_split["test"])
    split_counts = {"fit": n_fit, "val": n_val, "test": n_test}

    out_dir = _iter4_root(resolved_task_id) / "pca" / _safe_genre_slug(genre)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_meta = {
        "genre": genre,
        "clean_task_id": resolved_task_id,
        "data_version": clean_report["cleaned_data_version"],
        "T1": clean_report["boundaries"]["T1"],
        "global_split_file": str(_iter4_root(resolved_task_id) / "global_split.json"),
        "split_counts": split_counts,
        "original_dimensions": len(ALL_GENRES),
    }

    if n_fit < max(PCA_TOP_K_NEIGHBORS, max(PCA_CANDIDATE_DIMS)) or n_val < 1 or n_test < 1:
        reason = (
            f"{genre} 偏好用户数不足（fit={n_fit}, val={n_val}, test={n_test}），"
            f"至少需要 fit>={max(PCA_TOP_K_NEIGHBORS, max(PCA_CANDIDATE_DIMS))}、val>=1、test>=1。"
        )
        report = {
            **base_meta,
            "anomaly": True,
            "anomaly_reason": reason,
            "candidates": [],
            "recommended_dim": None,
            "compression_ratio": None,
            "test_metrics": None,
            "acceptance_status": "异常",
            "audit_summary": None,
            "audit_samples": [],
            "artifacts": {"report_file": str(out_dir / "report.json")},
        }
        write_json(out_dir / "report.json", report)
        return report

    fit_ids, val_ids, test_ids = ids_by_split["fit"], ids_by_split["val"], ids_by_split["test"]
    x_fit, x_val, x_test = x_by_split["fit"], x_by_split["val"], x_by_split["test"]

    val_orig_nn = _top_k_neighbors(x_val, x_fit, fit_ids, PCA_TOP_K_NEIGHBORS)
    candidates: list[dict] = []
    fitted_models: dict[int, PCA] = {}

    for dim in PCA_CANDIDATE_DIMS:
        model = PCA(n_components=dim, svd_solver="full")
        z_fit = model.fit_transform(x_fit)
        z_val = model.transform(x_val)
        x_val_recon = model.inverse_transform(z_val)

        cum_var = float(np.sum(model.explained_variance_ratio_))
        val_red_nn = _top_k_neighbors(z_val, z_fit, fit_ids, PCA_TOP_K_NEIGHBORS)
        val_ret_counts = _retention_counts(val_orig_nn, val_red_nn)
        val_retention = float(np.mean(val_ret_counts / PCA_TOP_K_NEIGHBORS))
        val_rmse = float(np.sqrt(np.mean((x_val - x_val_recon) ** 2)))

        candidates.append({
            "dim": dim,
            "cum_explained_variance_ratio": round(cum_var, 6),
            "val_retention_rate": round(val_retention, 6),
            "val_reconstruction_rmse": round(val_rmse, 6),
            "meets_criteria": bool(cum_var >= PCA_VARIANCE_THRESHOLD and val_retention >= PCA_RETENTION_THRESHOLD),
        })
        fitted_models[dim] = model

    qualified_dims = [c["dim"] for c in candidates if c["meets_criteria"]]
    recommended_dim = min(qualified_dims) if qualified_dims else len(ALL_GENRES)
    compression_ratio = round(1.0 - recommended_dim / len(ALL_GENRES), 6)

    test_orig_nn = _top_k_neighbors(x_test, x_fit, fit_ids, PCA_TOP_K_NEIGHBORS)
    if recommended_dim < len(ALL_GENRES):
        selected_model = fitted_models[recommended_dim]
        z_fit_sel = selected_model.transform(x_fit)
        z_test_sel = selected_model.transform(x_test)
        x_test_recon = selected_model.inverse_transform(z_test_sel)
        test_red_nn = _top_k_neighbors(z_test_sel, z_fit_sel, fit_ids, PCA_TOP_K_NEIGHBORS)
        test_rmse = float(np.sqrt(np.mean((x_test - x_test_recon) ** 2)))
        model_file = out_dir / "pca_model.joblib"
        joblib.dump(selected_model, model_file, compress=3)
    else:
        test_red_nn = test_orig_nn.copy()
        test_rmse = 0.0
        model_file = None

    test_ret_counts = _retention_counts(test_orig_nn, test_red_nn)
    test_retention_rate = float(np.mean(test_ret_counts / PCA_TOP_K_NEIGHBORS))
    acceptance_status = "通过" if test_retention_rate >= PCA_RETENTION_THRESHOLD else "需复核"

    sample_idx = equidistant_indices(n_test, AUDIT_SAMPLE_MAX)
    audit_samples: list[dict] = []
    for idx in sample_idx:
        uid = int(test_ids[idx])
        retained = int(test_ret_counts[idx])
        is_fallback = retained < PCA_FALLBACK_RETAINED_THRESHOLD
        audit_samples.append({
            "user_id": uid,
            "retained_count": retained,
            "retention_rate": round(retained / PCA_TOP_K_NEIGHBORS, 4),
            "fallback_candidate": is_fallback,
            "status": "回退候选" if is_fallback else "正常",
            "original_neighbors": test_orig_nn[idx].tolist(),
            "reduced_neighbors": test_red_nn[idx].tolist(),
        })

    worst_sample = min(audit_samples, key=lambda item: (item["retained_count"], item["user_id"]))
    sampled_fallback_count = sum(1 for item in audit_samples if item["fallback_candidate"])
    full_test_fallback_count = int(np.sum(test_ret_counts < PCA_FALLBACK_RETAINED_THRESHOLD))

    audit_file = out_dir / "audit_samples.json"
    write_json(audit_file, {"genre": genre, "recommended_dim": recommended_dim, "samples": audit_samples})

    report = {
        **base_meta,
        "anomaly": False,
        "anomaly_reason": None,
        "candidates": candidates,
        "recommended_dim": recommended_dim,
        "compression_ratio": compression_ratio,
        "test_metrics": {
            "test_users": n_test,
            "test_retention_rate": round(test_retention_rate, 6),
            "test_reconstruction_rmse": round(test_rmse, 6),
            "full_test_fallback_count": full_test_fallback_count,
            "acceptance_status": acceptance_status,
        },
        "acceptance_status": acceptance_status,
        "audit_summary": {
            "sampled_count": len(audit_samples),
            "fallback_candidate_count": sampled_fallback_count,
            "worst_user_id": worst_sample["user_id"],
            "worst_retained_count": worst_sample["retained_count"],
        },
        "audit_samples": audit_samples,
        "artifacts": {
            "report_file": str(out_dir / "report.json"),
            "audit_file": str(audit_file),
            "model_file": str(model_file) if model_file else None,
        },
    }
    write_json(out_dir / "report.json", report)
    return report


def evaluate_genre_kmeans(genre: str, *, clean_task_id: str | None = None) -> dict:
    """Task 3.1 / 3.2 single-genre K-Means clustering, K selection, test & boundary user audit."""
    genre = _validate_genre(genre)
    clean_report, proportions, counts_pivot, split_manifest = _load_or_build_profiles_and_split(clean_task_id)
    resolved_task_id = clean_report["task_id"]
    ids_by_split, x_by_split = _genre_split_matrices(genre, proportions, counts_pivot, split_manifest)

    n_fit = len(ids_by_split["fit"])
    n_val = len(ids_by_split["val"])
    n_test = len(ids_by_split["test"])
    split_counts = {"fit": n_fit, "val": n_val, "test": n_test}

    out_dir = _iter4_root(resolved_task_id) / "kmeans" / _safe_genre_slug(genre)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_meta = {
        "genre": genre,
        "clean_task_id": resolved_task_id,
        "data_version": clean_report["cleaned_data_version"],
        "T1": clean_report["boundaries"]["T1"],
        "global_split_file": str(_iter4_root(resolved_task_id) / "global_split.json"),
        "split_counts": split_counts,
        "kmeans_params": dict(KMEANS_PARAMS),
    }

    if n_fit < max(KMEANS_CANDIDATE_KS) or n_val < 3 or n_test < 3:
        reason = (
            f"{genre} 偏好用户数不足（fit={n_fit}, val={n_val}, test={n_test}），"
            f"无法完成 K={list(KMEANS_CANDIDATE_KS)} 聚类与轮廓系数评估。"
        )
        report = {
            **base_meta,
            "anomaly": True,
            "anomaly_reason": reason,
            "candidates": [],
            "selected_k": None,
            "val_silhouette": None,
            "test_metrics": None,
            "clusters": [],
            "audit_summary": None,
            "audit_samples": [],
            "artifacts": {"report_file": str(out_dir / "report.json")},
        }
        write_json(out_dir / "report.json", report)
        return report

    fit_ids, val_ids, test_ids = ids_by_split["fit"], ids_by_split["val"], ids_by_split["test"]
    x_fit, x_val, x_test = x_by_split["fit"], x_by_split["val"], x_by_split["test"]

    candidates: list[dict] = []
    fitted_models: dict[int, KMeans] = {}

    for k in KMEANS_CANDIDATE_KS:
        model = KMeans(n_clusters=k, **KMEANS_PARAMS)
        model.fit(x_fit)
        val_labels = model.predict(x_val)
        unique_val = int(len(np.unique(val_labels)))
        if unique_val < 2 or unique_val >= n_val:
            val_sil = None
            valid = False
        else:
            val_sil = float(silhouette_score(x_val, val_labels, metric="euclidean"))
            valid = True
        candidates.append({
            "k": k,
            "valid": valid,
            "val_unique_clusters": unique_val,
            "val_silhouette": round(val_sil, 6) if val_sil is not None else None,
            "_raw_val_silhouette": val_sil,
        })
        fitted_models[k] = model

    valid_candidates = [c for c in candidates if c["valid"] and c["_raw_val_silhouette"] is not None]
    if not valid_candidates:
        reason = f"{genre} 在全部候选 K={list(KMEANS_CANDIDATE_KS)} 下验证集均无有效轮廓系数。"
        for c in candidates:
            c.pop("_raw_val_silhouette", None)
        report = {
            **base_meta,
            "anomaly": True,
            "anomaly_reason": reason,
            "candidates": candidates,
            "selected_k": None,
            "val_silhouette": None,
            "test_metrics": None,
            "clusters": [],
            "audit_summary": None,
            "audit_samples": [],
            "artifacts": {"report_file": str(out_dir / "report.json")},
        }
        write_json(out_dir / "report.json", report)
        return report

    max_val_sil = max(c["_raw_val_silhouette"] for c in valid_candidates)
    selected_candidate = min(
        (c for c in valid_candidates if max_val_sil - c["_raw_val_silhouette"] <= KMEANS_SILHOUETTE_TIE_TOL),
        key=lambda c: c["k"],
    )
    selected_k = int(selected_candidate["k"])
    selected_val_sil = float(selected_candidate["_raw_val_silhouette"])
    for c in candidates:
        c.pop("_raw_val_silhouette", None)

    selected_model = fitted_models[selected_k]
    fit_labels = selected_model.labels_
    val_labels = selected_model.predict(x_val)
    test_labels = selected_model.predict(x_test)

    centers = selected_model.cluster_centers_
    test_diff = x_test - centers[test_labels]
    test_sq_dists = np.sum(test_diff * test_diff, axis=1)
    test_dists = np.sqrt(test_sq_dists)
    mean_sq_centroid_dist = float(np.mean(test_sq_dists))

    unique_test = int(len(np.unique(test_labels)))
    if unique_test < 2 or unique_test >= n_test:
        test_sil = None
        test_sil_samples = np.full(n_test, np.nan, dtype=np.float64)
    else:
        test_sil_samples = silhouette_samples(x_test, test_labels, metric="euclidean")
        test_sil = float(np.mean(test_sil_samples))

    clusters_info: list[dict] = []
    for cid in range(selected_k):
        count = int(np.sum(test_labels == cid))
        ratio = count / n_test
        weights = centers[cid]
        top3 = sorted(
            zip(ALL_GENRES, weights.tolist()),
            key=lambda pair: (-pair[1], pair[0]),
        )[:3]
        clusters_info.append({
            "cluster": cid,
            "test_users": count,
            "test_ratio": round(ratio, 6),
            "top_genres": [{"genre": g, "weight": round(float(w), 6)} for g, w in top3],
        })

    sample_idx = equidistant_indices(n_test, AUDIT_SAMPLE_MAX)
    audit_samples: list[dict] = []
    for idx in sample_idx:
        uid = int(test_ids[idx])
        cid = int(test_labels[idx])
        dist = float(test_dists[idx])
        sil_val = None if np.isnan(test_sil_samples[idx]) else float(test_sil_samples[idx])
        needs_review = bool(sil_val is not None and sil_val < 0.0)
        audit_samples.append({
            "user_id": uid,
            "cluster": cid,
            "centroid_distance": round(dist, 6),
            "silhouette": round(sil_val, 6) if sil_val is not None else None,
            "needs_review": needs_review,
            "status": "需核查" if needs_review else "正常",
        })

    valid_audit = [item for item in audit_samples if item["silhouette"] is not None]
    worst_sample = min(valid_audit, key=lambda item: (item["silhouette"], item["user_id"])) if valid_audit else None
    sampled_review_count = sum(1 for item in audit_samples if item["needs_review"])
    full_test_review_count = int(np.sum(test_sil_samples < 0.0)) if test_sil is not None else 0

    model_file = out_dir / "kmeans_model.joblib"
    joblib.dump(selected_model, model_file, compress=3)

    assignments_df = pd.concat(
        [
            pd.DataFrame({"UserID": fit_ids, "split": "fit", "cluster": fit_labels}),
            pd.DataFrame({"UserID": val_ids, "split": "val", "cluster": val_labels}),
            pd.DataFrame({"UserID": test_ids, "split": "test", "cluster": test_labels}),
        ],
        ignore_index=True,
    )
    assignments_file = out_dir / "assignments.csv"
    assignments_df.to_csv(assignments_file, index=False)

    audit_file = out_dir / "audit_samples.json"
    write_json(audit_file, {"genre": genre, "selected_k": selected_k, "samples": audit_samples})

    report = {
        **base_meta,
        "anomaly": False,
        "anomaly_reason": None,
        "candidates": candidates,
        "selected_k": selected_k,
        "val_silhouette": round(selected_val_sil, 6),
        "test_metrics": {
            "test_users": n_test,
            "test_silhouette": round(test_sil, 6) if test_sil is not None else None,
            "test_mean_sq_centroid_distance": round(mean_sq_centroid_dist, 6),
            "full_test_needs_review_count": full_test_review_count,
        },
        "clusters": clusters_info,
        "audit_summary": {
            "sampled_count": len(audit_samples),
            "needs_review_count": sampled_review_count,
            "worst_user_id": worst_sample["user_id"] if worst_sample else None,
            "worst_silhouette": worst_sample["silhouette"] if worst_sample else None,
        },
        "audit_samples": audit_samples,
        "artifacts": {
            "report_file": str(out_dir / "report.json"),
            "model_file": str(model_file),
            "assignments_file": str(assignments_file),
            "audit_file": str(audit_file),
        },
    }
    write_json(out_dir / "report.json", report)
    return report


GENRE_EVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "genre": {
            "type": "string",
            "enum": list(ALL_GENRES),
            "description": "单一电影类型英文名（例如 Action、Adventure、Comedy 等）。每次仅处理一种类型。",
        },
    },
    "required": ["genre"],
    "additionalProperties": False,
}

GENRE_EVAL_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "pca_genre_evaluate",
            "description": (
                "对单一电影类型偏好用户执行 PCA 降维与近邻保留验收：复用截至 T1 的 18 维高分占比画像与全局 64/16/20 划分，"
                "筛选该类型高分次数不少于 5 的用户，评估候选维数 2/4/6/8/10/12 并自动选维，完成测试集评价与最多 32 人等距抽查，"
                "保存报告与明细并返回该类完整报告。每次仅接收一种类型。"
                "返回主要字段：genre, split_counts{fit,val,test}, anomaly, anomaly_reason, "
                "candidates[{dim,cum_explained_variance_ratio,val_retention_rate,val_reconstruction_rmse,meets_criteria}], "
                "recommended_dim, compression_ratio, test_metrics{test_users,test_retention_rate,test_reconstruction_rmse,full_test_fallback_count,acceptance_status}, "
                "acceptance_status, audit_summary{sampled_count,fallback_candidate_count,worst_user_id,worst_retained_count}, audit_samples, artifacts。"
            ),
            "parameters": GENRE_EVAL_SCHEMA,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kmeans_genre_evaluate",
            "description": (
                "对单一电影类型偏好用户执行 K-Means 聚类与边界用户核查：复用截至 T1 的 18 维高分占比画像与全局 64/16/20 划分，"
                "筛选该类型高分次数不少于 5 的用户，评估候选簇数 K=2..6 并按验证集平均轮廓系数选 K，完成测试集评价、群体偏好描述与最多 32 人等距抽查，"
                "保存报告、模型、归属与明细并返回该类完整报告。每次仅接收一种类型。"
                "返回主要字段：genre, split_counts{fit,val,test}, anomaly, anomaly_reason, "
                "candidates[{k,valid,val_unique_clusters,val_silhouette}], selected_k, val_silhouette, "
                "test_metrics{test_users,test_silhouette,test_mean_sq_centroid_distance,full_test_needs_review_count}, "
                "clusters[{cluster,test_users,test_ratio,top_genres[{genre,weight}]}], "
                "audit_summary{sampled_count,needs_review_count,worst_user_id,worst_silhouette}, audit_samples, artifacts。"
            ),
            "parameters": GENRE_EVAL_SCHEMA,
        },
    },
]

GENRE_EVAL_TOOL_TASKS = {
    "pca_genre_evaluate": "reduction",
    "kmeans_genre_evaluate": "clustering",
}


def execute_genre_eval_tool(name: str, arguments: dict, *, selection: Selection | None = None) -> dict:
    clean_task_id = selection.clean_task_id if selection else None
    if name == "pca_genre_evaluate":
        return evaluate_genre_pca(arguments["genre"], clean_task_id=clean_task_id)
    if name == "kmeans_genre_evaluate":
        return evaluate_genre_kmeans(arguments["genre"], clean_task_id=clean_task_id)
    raise GenreEvalError(f"未知的单项评估工具：{name}。")
