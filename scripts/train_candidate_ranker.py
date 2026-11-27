"""Train a lightweight learned fusion baseline on time-safe candidate pools."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from evaluate_candidate_baselines import ranking_metrics


ROUTES = ("itemcf", "transition", "content", "popularity")
BASE_FEATURE_COLUMNS = [
    "source_count",
    "history_length",
    *[f"{route}_hit" for route in ROUTES],
    *[f"{route}_rank" for route in ROUTES],
    *[f"{route}_score" for route in ROUTES],
]
FINE_FEATURE_COLUMNS = [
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
]
FEATURE_GROUPS = {
    "author": [
        "author_history_count",
        "author_history_weight",
        "author_last_distance",
    ],
    "tag": ["tag_history_count", "tag_history_weight", "tag_last_distance"],
    "duration": [
        "candidate_log_duration",
        "history_log_duration_mean",
        "duration_abs_delta",
        "duration_z_distance",
    ],
    "item_popularity": ["train_item_popularity_log"],
}
FEATURE_SET_EXTRAS = {
    "base": [],
    "fine": FINE_FEATURE_COLUMNS,
    "author_tag": FEATURE_GROUPS["author"] + FEATURE_GROUPS["tag"],
    "candidate_duration": ["candidate_log_duration"],
    "duration_match": [
        "history_log_duration_mean",
        "duration_abs_delta",
        "duration_z_distance",
    ],
    "all_duration": FEATURE_GROUPS["duration"],
}


def load_candidates(
    directory: Path, feature_columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "query_user_id",
        "video_id",
        "label",
        "source_count",
        *[f"{route}_hit" for route in ROUTES],
        *[f"{route}_rank" for route in ROUTES],
        *[f"{route}_score" for route in ROUTES],
    ]
    extra_columns = [
        column
        for column in feature_columns
        if column not in columns and column != "history_length"
    ]
    candidates = pd.read_parquet(
        directory / "candidates.parquet", columns=[*columns, *extra_columns]
    )
    queries = pd.read_parquet(directory / "queries.parquet")
    history = queries.set_index("query_user_id")["history_length"]
    candidates["history_length"] = candidates["query_user_id"].map(history).astype(np.float32)
    return candidates, queries


def sample_training_rows(
    frame: pd.DataFrame, negatives_per_query: int, seed: int
) -> pd.DataFrame:
    positive_queries = set(frame.loc[frame["label"] == 1, "query_user_id"].unique())
    eligible = frame.loc[frame["query_user_id"].isin(positive_queries)].copy()
    positives = eligible.loc[eligible["label"] == 1]
    negatives = eligible.loc[eligible["label"] == 0].copy()
    rng = np.random.default_rng(seed)
    negatives["sample_order"] = rng.random(len(negatives))
    negatives = (
        negatives.sort_values(["query_user_id", "sample_order"], kind="stable")
        .groupby("query_user_id", sort=False)
        .head(negatives_per_query)
        .drop(columns="sample_order")
    )
    return pd.concat([positives, negatives], ignore_index=True).sample(
        frac=1.0, random_state=seed
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-candidate-dir", type=Path, default=Path("outputs/multichannel_train_v1")
    )
    parser.add_argument(
        "--validation-candidate-dir",
        type=Path,
        default=Path("outputs/multichannel_candidates_top100_audit"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/learned_candidate_ranker_v1")
    )
    parser.add_argument("--negatives-per-query", type=int, default=50)
    parser.add_argument("--max-iter", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--feature-set", choices=list(FEATURE_SET_EXTRAS), default="base"
    )
    parser.add_argument(
        "--drop-feature-group",
        choices=["none", *FEATURE_GROUPS],
        default="none",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    feature_columns = list(BASE_FEATURE_COLUMNS)
    feature_columns.extend(FEATURE_SET_EXTRAS[args.feature_set])
    if args.drop_feature_group != "none":
        if args.feature_set != "fine":
            raise ValueError("feature-group ablation requires --feature-set fine")
        dropped = set(FEATURE_GROUPS[args.drop_feature_group])
        feature_columns = [column for column in feature_columns if column not in dropped]
    train, train_queries = load_candidates(args.train_candidate_dir, feature_columns)
    validation, validation_queries = load_candidates(
        args.validation_candidate_dir, feature_columns
    )
    sampled = sample_training_rows(train, args.negatives_per_query, args.seed)

    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=args.max_iter,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=args.seed,
    )
    started = time.perf_counter()
    model.fit(
        sampled[feature_columns].to_numpy(dtype=np.float32),
        sampled["label"].to_numpy(dtype=np.int8),
    )
    fit_seconds = time.perf_counter() - started
    predictions = model.predict_proba(
        validation[feature_columns].to_numpy(dtype=np.float32)
    )[:, 1]
    metrics = ranking_metrics(validation, validation_queries, predictions, (10, 50))
    report = {
        "model": "sklearn.HistGradientBoostingClassifier",
        "purpose": "learned multi-channel fusion baseline before neural reranking",
        "train_candidate_dir": str(args.train_candidate_dir.resolve()),
        "validation_candidate_dir": str(args.validation_candidate_dir.resolve()),
        "feature_set": args.feature_set,
        "dropped_feature_group": args.drop_feature_group,
        "features": feature_columns,
        "train_queries": len(train_queries),
        "train_candidate_rows": len(train),
        "sampled_train_rows": len(sampled),
        "sampled_positive_rows": int(sampled["label"].sum()),
        "negatives_per_query": args.negatives_per_query,
        "fit_seconds": fit_seconds,
        "validation_metrics": metrics,
        "guardrail": (
            "Validation metrics may guide V2 development. Locked V1 test/random-test results "
            "must not be reused to tune this ranker."
        ),
    }
    joblib.dump(model, output_dir / "model.joblib")
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "query_user_id": validation["query_user_id"],
            "video_id": validation["video_id"],
            "label": validation["label"],
            "prediction": predictions,
        }
    ).to_parquet(output_dir / "validation_predictions.parquet", index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
