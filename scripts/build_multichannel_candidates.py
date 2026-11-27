"""Build leakage-safe multi-channel candidates for KuaiRand ranking V2.

All retrieval statistics are fitted on the training period. Validation labels
are read only after candidate generation for coverage diagnostics and labels.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse


ROUTES = ("itemcf", "transition", "content", "popularity")
FINE_FEATURES = (
    "author_history_count",
    "tag_history_count",
    "author_history_weight",
    "tag_history_weight",
    "author_last_distance",
    "tag_last_distance",
    "candidate_log_duration",
    "history_log_duration_mean",
    "duration_abs_delta",
    "duration_z_distance",
    "train_item_popularity_log",
)


def deduplicate_keep_last(items: list[int], limit: int) -> list[int]:
    result = []
    seen = set()
    for item in reversed(items):
        if item not in seen:
            result.append(item)
            seen.add(item)
        if len(result) == limit:
            break
    result.reverse()
    return result


def select_top(scores: dict[int, float], seen: set[int], top_k: int) -> list[tuple[int, float]]:
    ordered = sorted(
        ((item, score) for item, score in scores.items() if item not in seen),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return ordered[:top_k]


def build_sequences(train: pd.DataFrame, max_history: int) -> dict[int, list[int]]:
    positives = train.loc[train["long_view"] == 1].sort_values(
        ["user_id", "time_ms"], kind="stable"
    )
    return {
        int(user_id): deduplicate_keep_last(group["video_id"].astype(int).tolist(), max_history)
        for user_id, group in positives.groupby("user_id", sort=False)
    }


def build_itemcf_neighbors(
    sequences: dict[int, list[int]], item_count: int, neighbors_per_item: int
) -> dict[int, list[tuple[int, float]]]:
    rows = []
    columns = []
    for row, items in enumerate(sequences.values()):
        rows.extend([row] * len(items))
        columns.extend(items)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(len(sequences), item_count),
    )
    matrix.data[:] = 1.0
    matrix.eliminate_zeros()
    cooccurrence = (matrix.T @ matrix).tocsr().astype(np.float32)
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()
    support = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel()).astype(np.float32)
    inverse = np.divide(1.0, support, out=np.zeros_like(support), where=support > 0)
    similarity = sparse.diags(inverse) @ cooccurrence @ sparse.diags(inverse)
    similarity = similarity.tocsr()

    neighbors = {}
    for item in range(item_count):
        start, end = similarity.indptr[item], similarity.indptr[item + 1]
        indices = similarity.indices[start:end]
        values = similarity.data[start:end]
        if len(values) == 0:
            continue
        keep = min(neighbors_per_item, len(values))
        selected = np.argpartition(values, -keep)[-keep:]
        ordered = selected[np.lexsort((indices[selected], -values[selected]))]
        neighbors[item] = [
            (int(indices[index]), float(values[index])) for index in ordered
        ]
    return neighbors


def build_transition_neighbors(
    train: pd.DataFrame, neighbors_per_item: int
) -> dict[int, list[tuple[int, float]]]:
    positives = train.loc[train["long_view"] == 1].sort_values(
        ["user_id", "time_ms"], kind="stable"
    )
    counts: dict[int, Counter] = defaultdict(Counter)
    for _, group in positives.groupby("user_id", sort=False):
        items = group["video_id"].astype(int).tolist()
        for source, target in zip(items, items[1:]):
            if source != target:
                counts[source][target] += 1
    return {
        source: [(int(item), float(count)) for item, count in counter.most_common(neighbors_per_item)]
        for source, counter in counts.items()
    }


def build_content_indices(items: pd.DataFrame) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    authors = items["author_id"].astype("string").fillna("__MISSING__").to_numpy()
    tags = (
        items["tag"]
        .astype("string")
        .fillna("__MISSING__")
        .str.split(",")
        .str[0]
        .to_numpy()
    )
    by_author: dict[str, list[int]] = defaultdict(list)
    by_tag: dict[str, list[int]] = defaultdict(list)
    for item, (author, tag) in enumerate(zip(authors, tags, strict=True)):
        by_author[str(author)].append(item)
        by_tag[str(tag)].append(item)
    return by_author, by_tag, authors, tags


def accumulate_neighbor_scores(
    history: list[int], neighbors: dict[int, list[tuple[int, float]]], decay: float
) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for distance, source in enumerate(reversed(history)):
        weight = decay**distance
        for target, similarity in neighbors.get(source, []):
            scores[target] += weight * similarity
    return dict(scores)


def content_scores(
    history: list[int],
    by_author: dict,
    by_tag: dict,
    authors: np.ndarray,
    tags: np.ndarray,
) -> dict[int, float]:
    author_preferences: dict[str, float] = defaultdict(float)
    tag_preferences: dict[str, float] = defaultdict(float)
    for distance, item in enumerate(reversed(history)):
        weight = 0.97**distance
        author_preferences[str(authors[item])] += weight
        tag_preferences[str(tags[item])] += weight
    scores: dict[int, float] = defaultdict(float)
    for author, preference in author_preferences.items():
        for item in by_author.get(author, []):
            scores[item] += 2.0 * preference
    for tag, preference in tag_preferences.items():
        for item in by_tag.get(tag, []):
            scores[item] += preference
    return dict(scores)


def normalize_route(route: list[tuple[int, float]]) -> dict[int, tuple[int, float]]:
    if not route:
        return {}
    maximum = max(score for _, score in route)
    denominator = maximum if maximum > 0 else 1.0
    return {
        item: (rank, float(score / denominator))
        for rank, (item, score) in enumerate(route, start=1)
    }


def build_history_context(
    history: list[int], authors: np.ndarray, tags: np.ndarray, log_durations: np.ndarray
) -> dict:
    author_counts: Counter = Counter()
    tag_counts: Counter = Counter()
    author_weights: dict[str, float] = defaultdict(float)
    tag_weights: dict[str, float] = defaultdict(float)
    author_last: dict[str, int] = {}
    tag_last: dict[str, int] = {}
    for distance, item in enumerate(reversed(history)):
        author = str(authors[item])
        tag = str(tags[item])
        weight = 0.97**distance
        author_counts[author] += 1
        tag_counts[tag] += 1
        author_weights[author] += weight
        tag_weights[tag] += weight
        author_last.setdefault(author, distance)
        tag_last.setdefault(tag, distance)
    durations = log_durations[history] if history else np.asarray([], dtype=np.float32)
    return {
        "author_counts": author_counts,
        "tag_counts": tag_counts,
        "author_weights": author_weights,
        "tag_weights": tag_weights,
        "author_last": author_last,
        "tag_last": tag_last,
        "duration_mean": float(durations.mean()) if len(durations) else float(log_durations.mean()),
        "duration_std": float(durations.std()) if len(durations) else float(log_durations.std()),
    }


def fine_grained_features(
    item: int,
    context: dict,
    authors: np.ndarray,
    tags: np.ndarray,
    log_durations: np.ndarray,
    popularity_counts: dict[int, float],
    missing_distance: int,
) -> dict[str, float]:
    author = str(authors[item])
    tag = str(tags[item])
    duration = float(log_durations[item])
    duration_delta = abs(duration - context["duration_mean"])
    return {
        "author_history_count": float(context["author_counts"].get(author, 0)),
        "tag_history_count": float(context["tag_counts"].get(tag, 0)),
        "author_history_weight": float(context["author_weights"].get(author, 0.0)),
        "tag_history_weight": float(context["tag_weights"].get(tag, 0.0)),
        "author_last_distance": float(context["author_last"].get(author, missing_distance)),
        "tag_last_distance": float(context["tag_last"].get(tag, missing_distance)),
        "candidate_log_duration": duration,
        "history_log_duration_mean": float(context["duration_mean"]),
        "duration_abs_delta": duration_delta,
        "duration_z_distance": float(duration_delta / max(context["duration_std"], 0.1)),
        "train_item_popularity_log": float(math.log1p(popularity_counts.get(item, 0.0))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v1"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/multichannel_candidates_v1")
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--neighbors-per-item", type=int, default=150)
    parser.add_argument("--max-history", type=int, default=50)
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument("--chunk-users", type=int, default=500)
    parser.add_argument("--fit-end-date", type=int, default=20220421)
    parser.add_argument("--evaluation-start-date", type=int, default=20220422)
    parser.add_argument("--evaluation-end-date", type=int, default=20220429)
    parser.add_argument(
        "--evaluation-source", choices=["standard", "random"], default="standard"
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    data_dir = args.data_dir.resolve()
    log_columns = ["user_id", "video_id", "date", "time_ms", "long_view"]
    standard_paths = [data_dir / "train.parquet", data_dir / "validation.parquet"]
    if (data_dir / "test.parquet").exists():
        standard_paths.append(data_dir / "test.parquet")
    last_standard_date = (
        args.evaluation_end_date if args.evaluation_source == "standard" else args.fit_end_date
    )
    all_standard = pd.concat(
        [
            pd.read_parquet(path, columns=log_columns, filters=[("date", "<=", last_standard_date)])
            for path in standard_paths
        ],
        ignore_index=True,
    )
    train = all_standard.loc[all_standard["date"] <= args.fit_end_date].copy()
    evaluation_logs = all_standard
    if args.evaluation_source == "random":
        evaluation_logs = pd.read_parquet(
            data_dir / "random_test.parquet", columns=log_columns
        )
    validation = evaluation_logs.loc[
        evaluation_logs["date"].between(
            args.evaluation_start_date, args.evaluation_end_date, inclusive="both"
        )
    ].copy()
    if train.empty or validation.empty:
        raise ValueError("date protocol produced an empty fit or evaluation period")
    if int(train["date"].max()) >= int(validation["date"].min()):
        raise ValueError("fit period must end before evaluation period starts")
    items = pd.read_parquet(
        data_dir / "video_features.parquet",
        columns=["video_id", "author_id", "tag", "upload_dt", "video_duration"],
    ).sort_values("video_id")
    if not np.array_equal(items["video_id"].to_numpy(), np.arange(len(items))):
        raise ValueError("video table must be contiguous by video_id")
    if pd.to_datetime(items["upload_dt"]).max() > pd.to_datetime(
        str(args.fit_end_date), format="%Y%m%d"
    ):
        raise ValueError("catalog contains items uploaded after the training cutoff")

    sequences = build_sequences(train, args.max_history)
    itemcf = build_itemcf_neighbors(sequences, len(items), args.neighbors_per_item)
    transition = build_transition_neighbors(train, args.neighbors_per_item)
    by_author, by_tag, authors, tags = build_content_indices(items)
    durations = pd.to_numeric(items["video_duration"], errors="coerce")
    durations = durations.fillna(durations.median()).clip(lower=0)
    log_durations = np.log1p(durations.to_numpy(dtype=np.float32))
    popularity_counts = (
        train.loc[train["long_view"] == 1, "video_id"].value_counts().sort_index()
    )
    popularity_scores = {
        int(item): float(count) for item, count in popularity_counts.items()
    }

    positive_validation = validation.loc[validation["long_view"] == 1]
    raw_targets = {
        int(user): set(group["video_id"].astype(int))
        for user, group in positive_validation.groupby("user_id", sort=True)
    }
    users = sorted(raw_targets)
    if args.max_users > 0:
        users = users[: args.max_users]

    columns = {
        "query_user_id": [],
        "video_id": [],
        "label": [],
        "source_count": [],
    }
    for feature in FINE_FEATURES:
        columns[feature] = []
    for route in ROUTES:
        columns[f"{route}_hit"] = []
        columns[f"{route}_rank"] = []
        columns[f"{route}_score"] = []
    query_rows = []
    writer = None
    total_targets = 0
    repeated_targets = 0
    route_target_hits = Counter()
    route_user_hits = Counter()
    union_target_hits = 0
    union_user_hits = 0
    pairwise_jaccard: dict[str, list[float]] = defaultdict(list)

    def flush() -> None:
        nonlocal writer
        if not columns["query_user_id"]:
            return
        frame = pd.DataFrame(columns)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(output_dir / "candidates.parquet", table.schema)
        writer.write_table(table)
        for values in columns.values():
            values.clear()

    for user_index, user in enumerate(users, start=1):
        history = sequences.get(user, [])
        seen = set(history)
        all_targets = raw_targets[user]
        targets = all_targets.difference(seen)
        repeated_targets += len(all_targets) - len(targets)
        if not targets:
            continue
        total_targets += len(targets)

        routes = {
            "itemcf": select_top(
                accumulate_neighbor_scores(history, itemcf, decay=0.98), seen, args.top_k
            ),
            "transition": select_top(
                accumulate_neighbor_scores(history[-10:], transition, decay=0.90),
                seen,
                args.top_k,
            ),
            "content": select_top(
                content_scores(history, by_author, by_tag, authors, tags), seen, args.top_k
            ),
            "popularity": select_top(popularity_scores, seen, args.top_k),
        }
        route_maps = {route: normalize_route(values) for route, values in routes.items()}
        route_sets = {route: set(values) for route, values in route_maps.items()}
        union = set().union(*route_sets.values())
        history_context = build_history_context(history, authors, tags, log_durations)
        for route in ROUTES:
            hits = len(targets.intersection(route_sets[route]))
            route_target_hits[route] += hits
            route_user_hits[route] += int(hits > 0)
        union_hits = len(targets.intersection(union))
        union_target_hits += union_hits
        union_user_hits += int(union_hits > 0)
        for left_index, left in enumerate(ROUTES):
            for right in ROUTES[left_index + 1 :]:
                denominator = len(route_sets[left].union(route_sets[right]))
                value = (
                    len(route_sets[left].intersection(route_sets[right])) / denominator
                    if denominator
                    else 0.0
                )
                pairwise_jaccard[f"{left}__{right}"].append(value)

        query_rows.append(
            {
                "query_user_id": user,
                "history_length": len(history),
                "target_count": len(targets),
                "union_candidate_count": len(union),
                "union_target_hits": union_hits,
                **{f"{route}_candidate_count": len(route_sets[route]) for route in ROUTES},
                **{
                    f"{route}_target_hits": len(targets.intersection(route_sets[route]))
                    for route in ROUTES
                },
            }
        )

        for item in sorted(union):
            columns["query_user_id"].append(user)
            columns["video_id"].append(item)
            columns["label"].append(int(item in targets))
            columns["source_count"].append(sum(item in route_sets[route] for route in ROUTES))
            candidate_features = fine_grained_features(
                item,
                history_context,
                authors,
                tags,
                log_durations,
                popularity_scores,
                args.max_history + 1,
            )
            for feature in FINE_FEATURES:
                columns[feature].append(candidate_features[feature])
            for route in ROUTES:
                rank_score = route_maps[route].get(item)
                columns[f"{route}_hit"].append(int(rank_score is not None))
                columns[f"{route}_rank"].append(
                    rank_score[0] if rank_score is not None else args.top_k + 1
                )
                columns[f"{route}_score"].append(
                    rank_score[1] if rank_score is not None else 0.0
                )
        if user_index % args.chunk_users == 0:
            flush()
    flush()
    if writer is not None:
        writer.close()

    query_frame = pd.DataFrame(query_rows)
    query_frame.to_parquet(output_dir / "queries.parquet", index=False)
    evaluated_users = len(query_frame)
    report = {
        "protocol": {
            "fit_period": f"standard logs through {args.fit_end_date}",
            "evaluation_period": (
                f"{args.evaluation_source} logs "
                f"{args.evaluation_start_date}..{args.evaluation_end_date}"
            ),
            "target": "unique unseen long_view videos per user in evaluation period",
            "candidate_statistics": "fit on training positives only",
            "catalog_check": f"all item upload_dt <= {args.fit_end_date}",
            "top_k_per_route": args.top_k,
            "max_history": args.max_history,
        },
        "queries": evaluated_users,
        "targets": total_targets,
        "repeated_targets_excluded": repeated_targets,
        "average_targets_per_query": float(total_targets / evaluated_users),
        "average_union_candidates": float(query_frame["union_candidate_count"].mean()),
        "union": {
            "target_recall": float(union_target_hits / total_targets),
            "user_hit_rate": float(union_user_hits / evaluated_users),
        },
        "routes": {
            route: {
                "target_recall": float(route_target_hits[route] / total_targets),
                "user_hit_rate": float(route_user_hits[route] / evaluated_users),
                "average_candidates": float(query_frame[f"{route}_candidate_count"].mean()),
            }
            for route in ROUTES
        },
        "mean_pairwise_candidate_jaccard": {
            name: float(np.mean(values)) for name, values in pairwise_jaccard.items()
        },
        "warning": (
            "This is a candidate-feasibility audit, not a final ranking result. "
            "Validation targets must not be used to tune retrieval statistics."
        ),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
