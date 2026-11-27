"""Paired query bootstrap for two candidate-ranking prediction files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def per_query_metrics(prediction_path: Path, queries: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_parquet(prediction_path)
    ordered = frame.sort_values(
        ["query_user_id", "prediction", "video_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    ordered["rank"] = ordered.groupby("query_user_id", sort=False).cumcount() + 1
    relevant = ordered.loc[ordered["label"] == 1, ["query_user_id", "rank"]]
    query_index = pd.Index(queries["query_user_id"], name="query_user_id")
    target_counts = queries.set_index("query_user_id")["target_count"].reindex(query_index)
    result = pd.DataFrame(index=query_index)
    first_rank = relevant.groupby("query_user_id")["rank"].min().reindex(query_index)
    result["mrr"] = (1.0 / first_rank).fillna(0.0)
    for cutoff in (10, 50):
        top = relevant.loc[relevant["rank"] <= cutoff]
        hits = top.groupby("query_user_id").size().reindex(query_index, fill_value=0)
        discounts = 1.0 / np.log2(top["rank"].to_numpy() + 1.0)
        dcg = (
            pd.Series(discounts, index=top["query_user_id"].to_numpy())
            .groupby(level=0)
            .sum()
            .reindex(query_index, fill_value=0.0)
        )
        ideal = np.cumsum(1.0 / np.log2(np.arange(1, cutoff + 1) + 1.0))
        ideal_counts = np.minimum(target_counts.to_numpy(dtype=np.int64), cutoff)
        idcg = ideal[ideal_counts - 1]
        result[f"hr@{cutoff}"] = hits.gt(0).astype(np.float64)
        result[f"ndcg@{cutoff}"] = dcg.to_numpy() / idcg
    return result


def paired_bootstrap(
    first: pd.DataFrame, second: pd.DataFrame, repetitions: int, seed: int
) -> dict:
    if not first.index.equals(second.index):
        raise ValueError("query order differs between prediction files")
    rng = np.random.default_rng(seed)
    report = {}
    for column in first.columns:
        differences = first[column].to_numpy() - second[column].to_numpy()
        samples = np.empty(repetitions, dtype=np.float64)
        for repetition in range(repetitions):
            indices = rng.integers(0, len(differences), size=len(differences))
            samples[repetition] = differences[indices].mean()
        report[column] = {
            "observed_difference": float(differences.mean()),
            "ci95": [float(value) for value in np.quantile(samples, [0.025, 0.975])],
            "probability_first_better": float((samples > 0).mean()),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    queries = pd.read_parquet(args.queries)
    first = per_query_metrics(args.first, queries)
    second = per_query_metrics(args.second, queries)
    report = {
        "first": str(args.first.resolve()),
        "second": str(args.second.resolve()),
        "queries": len(queries),
        "repetitions": args.repetitions,
        "interpretation": "positive values favor first; bootstrap resamples queries with replacement",
        "first_mean": {column: float(first[column].mean()) for column in first.columns},
        "second_mean": {column: float(second[column].mean()) for column in second.columns},
        "paired_query_bootstrap": paired_bootstrap(
            first, second, args.repetitions, args.seed
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
