"""Calibrate click influence in a frozen click-to-long-view funnel ranker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_candidate_baselines import ranking_metrics
from run_mlp_baseline import build_feature_store
from train_candidate_ranker import BASE_FEATURE_COLUMNS, FEATURE_SET_EXTRAS, load_candidates
from train_neural_candidate_ranker import architecture, build_user_histories, make_arrays
from train_route_hard_ranker import FunnelCandidateDIN, route_hard_sample


def funnel_log_score(
    click_probability: np.ndarray,
    conditional_probability: np.ndarray,
    alpha: float,
) -> np.ndarray:
    click = np.clip(click_probability, 1e-8, 1.0)
    conditional = np.clip(conditional_probability, 1e-8, 1.0)
    return alpha * np.log(click) + np.log(conditional)


def select_alpha(rows: list[dict], minimum_hr50: float) -> dict:
    eligible = [row for row in rows if row["hr@50"] >= minimum_hr50]
    if not eligible:
        raise ValueError(f"No candidate alpha satisfies minimum HR@50={minimum_hr50}.")
    return max(eligible, key=lambda row: (row["ndcg@10"], row["hr@10"]))


@torch.inference_mode()
def predict_heads(
    model: FunnelCandidateDIN,
    frame: pd.DataFrame,
    store: dict,
    dense_columns: list[str],
    histories: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    click_parts = []
    conditional_parts = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        categorical, numeric, _ = make_arrays(batch, store, dense_columns, False)
        numeric = (numeric - mean) / std
        users = batch["query_user_id"].to_numpy(dtype=np.int64, copy=False)
        click_logit, conditional_logit, _ = model.forward_funnel(
            torch.from_numpy(categorical).to(device),
            torch.from_numpy(numeric).to(device),
            torch.from_numpy(histories[users]).to(device),
        )
        click_parts.append(torch.sigmoid(click_logit).cpu().numpy())
        conditional_parts.append(torch.sigmoid(conditional_logit).cpu().numpy())
    return np.concatenate(click_parts), np.concatenate(conditional_parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-candidate-dir", type=Path,
                        help="Training pool for legacy checkpoints without saved normalization")
    parser.add_argument("--evaluation-candidate-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-end-date", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument(
        "--alpha-grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0]
    )
    parser.add_argument("--fixed-alpha", type=float)
    parser.add_argument("--minimum-hr50", type=float, default=0.0)
    args = parser.parse_args()

    dense_columns = [column for column in BASE_FEATURE_COLUMNS if column != "history_length"]
    dense_columns.extend(
        column for column in FEATURE_SET_EXTRAS["fine"] if column != "candidate_log_duration"
    )
    load_columns = [*BASE_FEATURE_COLUMNS, *FEATURE_SET_EXTRAS["fine"]]
    store = build_feature_store(args.data_dir.resolve())
    normalization_path = args.checkpoint.with_suffix(".normalization.npz")
    if normalization_path.exists():
        with np.load(normalization_path, allow_pickle=False) as stats:
            dense_columns = stats["dense_columns"].tolist()
            mean, std = stats["mean"], stats["std"]
            hidden_size = int(stats["hidden_size"].item())
        if any(column not in load_columns for column in dense_columns):
            parser.error("This checkpoint uses features outside the supported fine feature set.")
    else:
        if args.train_candidate_dir is None:
            parser.error("Legacy checkpoint requires --train-candidate-dir and the original --seed.")
        train, _ = load_candidates(args.train_candidate_dir, load_columns)
        sampled, _ = route_hard_sample(train, 50, args.seed, hard_negative_ratio=0.0)
        _, train_numeric, _ = make_arrays(sampled, store, dense_columns, False)
        mean = train_numeric.mean(axis=0, keepdims=True)
        std = train_numeric.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        hidden_size = 410
    evaluation, queries = load_candidates(args.evaluation_candidate_dir, load_columns)

    cardinalities, dimensions = architecture(store)
    model = FunnelCandidateDIN(
        cardinalities, dimensions, mean.shape[1], hidden_size=hidden_size
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    histories = build_user_histories(
        args.data_dir, args.fit_end_date, store["user_count"], 50
    )
    click, conditional = predict_heads(
        model,
        evaluation,
        store,
        dense_columns,
        histories,
        mean,
        std,
        args.batch_size,
        device,
    )

    alphas = [args.fixed_alpha] if args.fixed_alpha is not None else args.alpha_grid
    rows = []
    predictions = {}
    for alpha in alphas:
        score = funnel_log_score(click, conditional, float(alpha))
        predictions[float(alpha)] = score
        rows.append(
            {
                "alpha": float(alpha),
                **ranking_metrics(evaluation, queries, score, (10, 50)),
            }
        )
    selected = select_alpha(rows, args.minimum_hr50)
    selected_alpha = float(selected["alpha"])
    report = {
        "status": "development_only",
        "method": "frozen funnel score = alpha * log P(click) + log P(long|click)",
        "checkpoint": str(args.checkpoint),
        "minimum_hr50": args.minimum_hr50,
        "selection_rule": (
            "fixed alpha" if args.fixed_alpha is not None
            else "maximize NDCG@10 among alpha values satisfying the HR@50 guardrail"
        ),
        "results": rows,
        "selected": selected,
        "evaluation_candidate_dir": str(args.evaluation_candidate_dir),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "query_user_id": evaluation["query_user_id"],
            "video_id": evaluation["video_id"],
            "label": evaluation["label"],
            "click_probability": click,
            "conditional_long_probability": conditional,
            "prediction": predictions[selected_alpha],
        }
    ).to_parquet(args.output.with_suffix(".parquet"), index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
