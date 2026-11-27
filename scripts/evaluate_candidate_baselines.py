"""Evaluate non-learned ranking baselines on a fixed candidate pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROUTES = ("itemcf", "transition", "content", "popularity")


def ranking_metrics(
    candidates: pd.DataFrame, queries: pd.DataFrame, score: np.ndarray, cutoffs: tuple[int, ...]
) -> dict:
    ordered = candidates[["query_user_id", "video_id", "label"]].copy()
    ordered["score"] = score
    ordered = ordered.sort_values(
        ["query_user_id", "score", "video_id"], ascending=[True, False, True], kind="stable"
    )
    ordered["rank"] = ordered.groupby("query_user_id", sort=False).cumcount() + 1
    relevant = ordered.loc[ordered["label"] == 1].copy()
    query_index = pd.Index(queries["query_user_id"], name="query_user_id")
    target_counts = queries.set_index("query_user_id")["target_count"].reindex(query_index)
    result = {}
    first_rank = relevant.groupby("query_user_id")["rank"].min().reindex(query_index)
    result["mrr"] = float((1.0 / first_rank).fillna(0.0).mean())
    for cutoff in cutoffs:
        top_relevant = relevant.loc[relevant["rank"] <= cutoff]
        hit_counts = (
            top_relevant.groupby("query_user_id").size().reindex(query_index, fill_value=0)
        )
        discounts = 1.0 / np.log2(top_relevant["rank"].to_numpy() + 1.0)
        dcg = (
            pd.Series(discounts, index=top_relevant["query_user_id"].to_numpy())
            .groupby(level=0)
            .sum()
            .reindex(query_index, fill_value=0.0)
        )
        ideal = np.cumsum(1.0 / np.log2(np.arange(1, cutoff + 1) + 1.0))
        ideal_counts = np.minimum(target_counts.to_numpy(dtype=np.int64), cutoff)
        idcg = np.where(ideal_counts > 0, ideal[ideal_counts - 1], 1.0)
        result[f"hr@{cutoff}"] = float(hit_counts.gt(0).mean())
        result[f"recall@{cutoff}"] = float(hit_counts.sum() / target_counts.sum())
        result[f"ndcg@{cutoff}"] = float((dcg.to_numpy() / idcg).mean())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path("outputs/multichannel_candidates_top100_audit"),
    )
    args = parser.parse_args()

    candidate_columns = [
        "query_user_id",
        "video_id",
        "label",
        "source_count",
        *[f"{route}_rank" for route in ROUTES],
        *[f"{route}_score" for route in ROUTES],
    ]
    candidates = pd.read_parquet(args.candidate_dir / "candidates.parquet", columns=candidate_columns)
    queries = pd.read_parquet(args.candidate_dir / "queries.parquet")
    candidate_report = json.loads(
        (args.candidate_dir / "report.json").read_text(encoding="utf-8")
    )
    maximum_rank = int(candidate_report["protocol"]["top_k_per_route"])
    rank_columns = candidates[[f"{route}_rank" for route in ROUTES]].to_numpy(dtype=np.float64)
    hit_matrix = rank_columns <= maximum_rank
    rrf = np.where(hit_matrix, 1.0 / (60.0 + rank_columns), 0.0).sum(axis=1)
    score_matrix = candidates[[f"{route}_score" for route in ROUTES]].to_numpy(dtype=np.float64)
    methods = {
        "itemcf": candidates["itemcf_score"].to_numpy(dtype=np.float64),
        "transition": candidates["transition_score"].to_numpy(dtype=np.float64),
        "content": candidates["content_score"].to_numpy(dtype=np.float64),
        "popularity": candidates["popularity_score"].to_numpy(dtype=np.float64),
        "source_count": candidates["source_count"].to_numpy(dtype=np.float64),
        "normalized_score_sum": score_matrix.sum(axis=1),
        "rrf_k60": rrf,
        "candidate_oracle": candidates["label"].to_numpy(dtype=np.float64),
    }
    report = {
        "candidate_dir": str(args.candidate_dir.resolve()),
        "queries": len(queries),
        "candidate_rows": len(candidates),
        "methods": {
            name: ranking_metrics(candidates, queries, score, (10, 50))
            for name, score in methods.items()
        },
        "notes": [
            "All methods rank exactly the same fixed candidate rows.",
            "Candidate oracle ranks recalled positives first and exposes the retrieval ceiling.",
            "These are validation diagnostics, not locked final-test results.",
        ],
    }
    (args.candidate_dir / "ranking_baselines.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows = [{"method": name, **values} for name, values in report["methods"].items()]
    pd.DataFrame(rows).to_csv(args.candidate_dir / "ranking_baselines.csv", index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
