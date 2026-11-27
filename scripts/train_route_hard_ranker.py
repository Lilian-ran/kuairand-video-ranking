"""Train the parameter-matched DIN with route-aware hard negatives and pairwise loss."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler, TensorDataset

from evaluate_candidate_baselines import ranking_metrics
from run_mlp_baseline import build_feature_store
from train_candidate_ranker import BASE_FEATURE_COLUMNS, FEATURE_SET_EXTRAS, load_candidates
from train_neural_candidate_ranker import (
    CandidateDIN,
    architecture,
    build_user_histories,
    make_arrays,
    predict_in_chunks,
)


ROUTES = ("itemcf", "transition", "content", "popularity")
QUERY_RELATIVE_COLUMNS = [
    *[f"{route}_score_to_query_best" for route in ROUTES],
    "route_score_to_query_best_mean",
    "route_score_to_query_best_std",
]


def add_query_relative_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add candidate-pool context without using labels or future interactions."""
    frame = frame.copy()
    relative_columns = []
    for route in ROUTES:
        score_column = f"{route}_score"
        hit_column = f"{route}_hit"
        output_column = f"{route}_score_to_query_best"
        route_scores = frame[score_column].where(frame[hit_column].eq(1), 0.0)
        query_best = route_scores.groupby(frame["query_user_id"], sort=False).transform("max")
        frame[output_column] = np.where(
            query_best.gt(0), route_scores / query_best.clip(lower=1e-12), 0.0
        ).astype(np.float32)
        relative_columns.append(output_column)
    relative = frame[relative_columns].to_numpy(dtype=np.float32)
    frame["route_score_to_query_best_mean"] = relative.mean(axis=1)
    frame["route_score_to_query_best_std"] = relative.std(axis=1)
    return frame


def load_duration_advantage(
    raw_data_dir: Path,
    start_date: int,
    end_date: int,
    duration_bins: int = 20,
) -> pd.Series:
    """Build a duration-conditioned empirical watch-time percentile per user-item."""
    columns = ["user_id", "video_id", "date", "play_time_ms", "duration_ms"]
    pieces = []
    for path in sorted(raw_data_dir.glob("log_standard_*_pure.csv")):
        for chunk in pd.read_csv(path, usecols=columns, chunksize=500_000):
            selected = chunk.loc[chunk["date"].between(start_date, end_date)]
            if not selected.empty:
                pieces.append(selected)
    if not pieces:
        raise ValueError(f"no standard-log rows found for {start_date}..{end_date}")
    exposure = pd.concat(pieces, ignore_index=True)
    exposure["duration_ms"] = pd.to_numeric(
        exposure["duration_ms"], errors="coerce"
    )
    exposure["play_time_ms"] = pd.to_numeric(
        exposure["play_time_ms"], errors="coerce"
    )
    exposure = exposure.loc[
        exposure["duration_ms"].gt(0) & exposure["play_time_ms"].ge(0)
    ].copy()
    quantiles = np.linspace(0.0, 1.0, duration_bins + 1)
    edges = np.unique(exposure["duration_ms"].quantile(quantiles).to_numpy())
    if len(edges) < 3:
        raise ValueError("duration distribution has too few unique quantile edges")
    exposure["duration_bin"] = np.searchsorted(
        edges[1:-1], exposure["duration_ms"].to_numpy(), side="right"
    )
    exposure["duration_advantage"] = exposure.groupby(
        "duration_bin", sort=False
    )["play_time_ms"].rank(method="average", pct=True)
    return exposure.groupby(["user_id", "video_id"], sort=False)[
        "duration_advantage"
    ].mean()


def load_pair_click_labels(
    raw_data_dir: Path, start_date: int, end_date: int
) -> pd.Series:
    """Return whether each user-item pair was clicked in the target period."""
    columns = ["user_id", "video_id", "date", "is_click"]
    pieces = []
    for path in sorted(raw_data_dir.glob("log_standard_*_pure.csv")):
        for chunk in pd.read_csv(path, usecols=columns, chunksize=500_000):
            selected = chunk.loc[chunk["date"].between(start_date, end_date)]
            if not selected.empty:
                pieces.append(selected[["user_id", "video_id", "is_click"]])
    if not pieces:
        raise ValueError(f"no standard-log rows found for {start_date}..{end_date}")
    exposure = pd.concat(pieces, ignore_index=True)
    return exposure.groupby(["user_id", "video_id"], sort=False)["is_click"].max()


class MultiTaskCandidateDIN(CandidateDIN):
    """Parameter-matched DIN with a duration-debiased auxiliary watch head."""

    def __init__(
        self,
        cardinalities: list[int],
        dimensions: list[int],
        numeric_size: int,
        hidden_size: int,
    ) -> None:
        super().__init__(cardinalities, dimensions, numeric_size, hidden_size)
        input_size = self.encoder.output_size + dimensions[1]
        self.shared_output = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
        )
        del self.output
        self.long_view_head = nn.Linear(64, 1)
        self.duration_advantage_head = nn.Linear(64, 1)

    def forward_multitask(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, encoded, interest = self.encode(categorical, numeric, history)
        representation = self.shared_output(torch.cat([encoded, interest], dim=1))
        return (
            self.long_view_head(representation).squeeze(1),
            self.duration_advantage_head(representation).squeeze(1),
        )

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_multitask(categorical, numeric, history)[0]


class FunnelCandidateDIN(CandidateDIN):
    """ESMM-style exposure -> click -> long-view factorization."""

    def __init__(
        self,
        cardinalities: list[int],
        dimensions: list[int],
        numeric_size: int,
        hidden_size: int,
    ) -> None:
        super().__init__(cardinalities, dimensions, numeric_size, hidden_size)
        input_size = self.encoder.output_size + dimensions[1]
        self.shared_output = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
        )
        del self.output
        self.click_head = nn.Linear(64, 1)
        self.post_click_long_view_head = nn.Linear(64, 1)

    def forward_funnel(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, encoded, interest = self.encode(categorical, numeric, history)
        representation = self.shared_output(torch.cat([encoded, interest], dim=1))
        click_logit = self.click_head(representation).squeeze(1)
        conditional_logit = self.post_click_long_view_head(representation).squeeze(1)
        joint_probability = torch.sigmoid(click_logit) * torch.sigmoid(conditional_logit)
        return click_logit, conditional_logit, joint_probability

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_funnel(categorical, numeric, history)[2]


def route_hard_sample(
    frame: pd.DataFrame, negatives_per_query: int, seed: int, hard_negative_ratio: float = 0.5
) -> tuple[pd.DataFrame, dict]:
    """Keep all recalled positives and balanced high-ranked negatives from each route."""
    rng = np.random.default_rng(seed)
    pieces = []
    selected_groups: dict[str, int] = {
        "multi_source": 0,
        **{route: 0 for route in ROUTES},
        "random": 0,
    }
    hard_budget = int(round(negatives_per_query * hard_negative_ratio))
    per_group = hard_budget // 5
    quotas = {"multi_source": per_group, **{route: per_group for route in ROUTES}}
    quotas["popularity"] += hard_budget - sum(quotas.values())

    positive_users = frame.loc[frame["label"] == 1, "query_user_id"].unique()
    eligible = frame.loc[frame["query_user_id"].isin(positive_users)]
    for _, group in eligible.groupby("query_user_id", sort=False):
        positives = group.loc[group["label"] == 1].copy()
        negatives = group.loc[group["label"] == 0].copy()
        if negatives.empty:
            continue
        negatives["_tie"] = rng.random(len(negatives))
        negatives["_min_rank"] = negatives[
            [f"{route}_rank" for route in ROUTES]
        ].min(axis=1)
        chosen: set[int] = set()
        chosen_frames = []

        def take(candidates: pd.DataFrame, count: int, source: str) -> None:
            available = candidates.loc[~candidates.index.isin(chosen)]
            selected = available.head(count).copy()
            if selected.empty:
                return
            selected["negative_source"] = source
            selected["negative_weight"] = {
                "multi_source": 1.5,
                "itemcf": 1.3,
                "transition": 1.2,
                "content": 1.1,
                "popularity": 1.1,
                "random": 1.0,
            }[source]
            chosen.update(selected.index.tolist())
            chosen_frames.append(selected)
            selected_groups[source] += len(selected)

        multi = negatives.loc[negatives["source_count"] >= 2].sort_values(
            ["source_count", "_min_rank", "_tie"],
            ascending=[False, True, True],
            kind="stable",
        )
        take(multi, quotas["multi_source"], "multi_source")
        for route in ROUTES:
            candidates = negatives.loc[negatives[f"{route}_hit"] == 1].sort_values(
                [f"{route}_rank", f"{route}_score", "_tie"],
                ascending=[True, False, True],
                kind="stable",
            )
            take(candidates, quotas[route], route)
        remaining = negatives.loc[~negatives.index.isin(chosen)].sort_values(
            "_tie", kind="stable"
        )
        take(remaining, negatives_per_query - len(chosen), "random")

        positives["negative_source"] = "positive"
        positives["negative_weight"] = 1.0
        selected = pd.concat(chosen_frames, ignore_index=False)
        pieces.append(pd.concat([positives, selected], ignore_index=False))

    sampled = pd.concat(pieces, ignore_index=True)
    sampled = sampled.drop(columns=["_tie", "_min_rank"], errors="ignore")
    report = {
        "queries": int(sampled["query_user_id"].nunique()),
        "rows": len(sampled),
        "positives": int(sampled["label"].sum()),
        "negative_sources": selected_groups,
    }
    return sampled, report


class QueryBatchSampler(Sampler[list[int]]):
    """Batch complete query groups so pairwise losses never cross queries."""

    def __init__(self, query_ids: np.ndarray, target_rows: int, seed: int) -> None:
        self.groups = [
            indices.to_numpy(dtype=np.int64)
            for _, indices in pd.Series(np.arange(len(query_ids))).groupby(query_ids, sort=False)
        ]
        self.target_rows = target_rows
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = rng.permutation(len(self.groups))
        batch: list[int] = []
        for group_index in order:
            group = self.groups[int(group_index)].tolist()
            if batch and len(batch) + len(group) > self.target_rows:
                yield batch
                batch = []
            batch.extend(group)
        if batch:
            yield batch

    def __len__(self) -> int:
        return max(1, math.ceil(sum(len(group) for group in self.groups) / self.target_rows))


def query_pairwise_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    query_ids: torch.Tensor,
    negative_weights: torch.Tensor,
    mode: str = "uniform",
    temperature: float = 1.0,
) -> torch.Tensor:
    positive_mask = labels.eq(1)
    negative_mask = labels.eq(0)
    if not positive_mask.any() or not negative_mask.any():
        return logits.sum() * 0.0
    group_count = int(query_ids.max().item()) + 1
    positive_sum = torch.zeros(group_count, device=logits.device, dtype=logits.dtype)
    positive_count = torch.zeros(group_count, device=logits.device, dtype=logits.dtype)
    positive_sum.scatter_add_(0, query_ids[positive_mask], logits[positive_mask])
    positive_count.scatter_add_(
        0, query_ids[positive_mask], torch.ones_like(logits[positive_mask])
    )
    positive_mean = positive_sum / positive_count.clamp_min(1.0)
    negative_queries = query_ids[negative_mask]
    losses = torch.nn.functional.softplus(
        logits[negative_mask] - positive_mean[negative_queries]
    )
    weights = negative_weights[negative_mask]
    if mode == "score_weighted":
        detached = logits[negative_mask].detach()
        maximum = torch.full(
            (group_count,), -torch.inf, device=logits.device, dtype=logits.dtype
        )
        maximum.scatter_reduce_(
            0, negative_queries, detached, reduce="amax", include_self=True
        )
        exponentials = torch.exp(
            (detached - maximum[negative_queries]) / temperature
        )
        denominator = torch.zeros(
            group_count, device=logits.device, dtype=logits.dtype
        )
        counts = torch.zeros_like(denominator)
        denominator.scatter_add_(0, negative_queries, exponentials)
        counts.scatter_add_(0, negative_queries, torch.ones_like(exponentials))
        focus = exponentials / denominator[negative_queries].clamp_min(1e-9)
        weights = weights * focus * counts[negative_queries]
    elif mode != "uniform":
        raise ValueError(f"unknown pairwise mode: {mode}")
    return (losses * weights).mean()


def query_listwise_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    query_ids: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy over every sampled candidate list in a query.

    For queries with multiple positives, the target is a uniform distribution over
    their positive items. Queries without a positive are ignored.
    """
    positive_mask = labels.eq(1)
    if not positive_mask.any():
        return logits.sum() * 0.0
    group_count = int(query_ids.max().item()) + 1
    maximum = torch.full(
        (group_count,), -torch.inf, device=logits.device, dtype=logits.dtype
    )
    maximum.scatter_reduce_(0, query_ids, logits, reduce="amax", include_self=True)
    shifted_exponentials = torch.exp(logits - maximum[query_ids])
    denominator = torch.zeros(
        group_count, device=logits.device, dtype=logits.dtype
    )
    denominator.scatter_add_(0, query_ids, shifted_exponentials)
    log_partition = maximum + torch.log(denominator.clamp_min(1e-9))

    positive_sum = torch.zeros_like(denominator)
    positive_count = torch.zeros_like(denominator)
    positive_sum.scatter_add_(0, query_ids[positive_mask], logits[positive_mask])
    positive_count.scatter_add_(
        0, query_ids[positive_mask], torch.ones_like(logits[positive_mask])
    )
    active = positive_count.gt(0)
    positive_mean = positive_sum[active] / positive_count[active]
    return (log_partition[active] - positive_mean).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--train-candidate-dir", type=Path, default=Path("outputs/multichannel_train_v2_fine"))
    parser.add_argument("--validation-candidate-dir", type=Path, default=Path("outputs/multichannel_validation_v2_fine"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--negatives-per-query", type=int, default=50)
    parser.add_argument("--pairwise-weight", type=float, default=0.1)
    parser.add_argument(
        "--ranking-loss", choices=["pairwise", "listwise"], default="pairwise"
    )
    parser.add_argument(
        "--pairwise-mode", choices=["uniform", "score_weighted"], default="uniform"
    )
    parser.add_argument("--pairwise-temperature", type=float, default=1.0)
    parser.add_argument("--hard-negative-ratio", type=float, default=0.5)
    parser.add_argument("--query-relative-features", action="store_true")
    parser.add_argument("--duration-advantage-aux", action="store_true")
    parser.add_argument("--funnel-click-long", action="store_true")
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=Path("data/raw/KuaiRand-Pure/data"),
    )
    parser.add_argument("--target-start-date", type=int, default=20220418)
    parser.add_argument("--target-end-date", type=int, default=20220421)
    parser.add_argument("--auxiliary-weight", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fit-end-date", type=int, default=20220417)
    parser.add_argument("--validation-fit-end-date", type=int, default=20220421)
    parser.add_argument("--max-train-queries", type=int, default=0)
    parser.add_argument("--max-validation-queries", type=int, default=0)
    args = parser.parse_args()
    if args.duration_advantage_aux and args.funnel_click_long:
        raise ValueError("duration auxiliary task and click-long funnel are mutually exclusive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    dense_columns = [column for column in BASE_FEATURE_COLUMNS if column != "history_length"]
    dense_columns.extend(
        column for column in FEATURE_SET_EXTRAS["fine"] if column != "candidate_log_duration"
    )
    if args.query_relative_features:
        dense_columns.extend(QUERY_RELATIVE_COLUMNS)
    load_columns = [*BASE_FEATURE_COLUMNS, *FEATURE_SET_EXTRAS["fine"]]
    train, train_queries = load_candidates(args.train_candidate_dir, load_columns)
    validation, validation_queries = load_candidates(args.validation_candidate_dir, load_columns)
    if args.query_relative_features:
        train = add_query_relative_features(train)
        validation = add_query_relative_features(validation)
    if args.max_train_queries:
        keep = train_queries["query_user_id"].head(args.max_train_queries)
        train = train.loc[train["query_user_id"].isin(keep)]
    if args.max_validation_queries:
        keep = validation_queries["query_user_id"].head(args.max_validation_queries)
        validation = validation.loc[validation["query_user_id"].isin(keep)]
        validation_queries = validation_queries.loc[validation_queries["query_user_id"].isin(keep)]
    sampled, sampling_report = route_hard_sample(
        train, args.negatives_per_query, args.seed, args.hard_negative_ratio
    )
    auxiliary_values = np.zeros(len(sampled), dtype=np.float32)
    auxiliary_mask = np.zeros(len(sampled), dtype=np.bool_)
    funnel_label_corrections = 0
    if args.funnel_click_long:
        click_labels = load_pair_click_labels(
            args.raw_data_dir.resolve(), args.target_start_date, args.target_end_date
        )
        sampled_index = pd.MultiIndex.from_frame(
            sampled[["query_user_id", "video_id"]],
            names=["user_id", "video_id"],
        )
        mapped = click_labels.reindex(sampled_index).fillna(0).to_numpy(dtype=np.float32)
        main_labels = sampled["label"].to_numpy(dtype=np.float32, copy=False)
        funnel_label_corrections = int(((main_labels == 1) & (mapped == 0)).sum())
        auxiliary_values = np.maximum(mapped, main_labels)
        auxiliary_mask = np.ones(len(sampled), dtype=np.bool_)
    elif args.duration_advantage_aux:
        advantage = load_duration_advantage(
            args.raw_data_dir.resolve(), args.target_start_date, args.target_end_date
        )
        sampled_index = pd.MultiIndex.from_frame(
            sampled[["query_user_id", "video_id"]],
            names=["user_id", "video_id"],
        )
        mapped = advantage.reindex(sampled_index).to_numpy(dtype=np.float32)
        auxiliary_mask = ~np.isnan(mapped)
        auxiliary_values = np.nan_to_num(mapped, nan=0.5).astype(np.float32)

    store = build_feature_store(args.data_dir.resolve())
    train_history = build_user_histories(
        args.data_dir, args.train_fit_end_date, store["user_count"], 50
    )
    validation_history = build_user_histories(
        args.data_dir, args.validation_fit_end_date, store["user_count"], 50
    )
    train_cat, train_num, train_y = make_arrays(sampled, store, dense_columns, False)
    users = sampled["query_user_id"].to_numpy(dtype=np.int64, copy=False)
    query_ids, _ = pd.factorize(sampled["query_user_id"], sort=False)
    weights = sampled["negative_weight"].to_numpy(dtype=np.float32)
    mean = train_num.mean(axis=0, keepdims=True)
    std = train_num.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    train_num = (train_num - mean) / std

    cardinalities, dimensions = architecture(store)
    target_parameter_count = 734_372
    hidden_candidates = range(380, 421)
    if args.funnel_click_long:
        model_class = FunnelCandidateDIN
    elif args.duration_advantage_aux:
        model_class = MultiTaskCandidateDIN
    else:
        model_class = CandidateDIN
    hidden_size = min(
        hidden_candidates,
        key=lambda size: abs(
            sum(
                parameter.numel()
                for parameter in model_class(
                    cardinalities, dimensions, train_num.shape[1], hidden_size=size
                ).parameters()
            )
            - target_parameter_count
        ),
    )
    torch.manual_seed(args.seed)
    model = model_class(
        cardinalities, dimensions, train_num.shape[1], hidden_size=hidden_size
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    dataset = TensorDataset(
        torch.from_numpy(train_cat),
        torch.from_numpy(train_num),
        torch.from_numpy(train_history[users]),
        torch.from_numpy(train_y),
        torch.from_numpy(query_ids.astype(np.int64)),
        torch.from_numpy(weights),
        torch.from_numpy(auxiliary_values),
        torch.from_numpy(auxiliary_mask),
    )
    loader = DataLoader(
        dataset,
        batch_sampler=QueryBatchSampler(query_ids, args.batch_size, args.seed),
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    pointwise_criterion = nn.BCEWithLogitsLoss()
    epoch_results = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = point_total = pair_total = auxiliary_total = 0.0
        auxiliary_seen = 0
        seen = 0
        for (
            categorical,
            numeric,
            history,
            label,
            query_id,
            negative_weight,
            auxiliary_target,
            auxiliary_observed,
        ) in loader:
            categorical = categorical.to(device)
            numeric = numeric.to(device)
            history = history.to(device)
            label = label.to(device)
            query_id = query_id.to(device)
            negative_weight = negative_weight.to(device)
            auxiliary_target = auxiliary_target.to(device)
            auxiliary_observed = auxiliary_observed.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.funnel_click_long:
                click_logits, _, joint_probability = model.forward_funnel(
                    categorical, numeric, history
                )
                logits = torch.logit(joint_probability.clamp(1e-6, 1 - 1e-6))
                auxiliary_logits = click_logits
                point_loss = F.binary_cross_entropy(joint_probability, label)
            elif args.duration_advantage_aux:
                logits, auxiliary_logits = model.forward_multitask(
                    categorical, numeric, history
                )
                point_loss = pointwise_criterion(logits, label)
            else:
                logits = model(categorical, numeric, history)
                auxiliary_logits = logits
                point_loss = pointwise_criterion(logits, label)
            if args.ranking_loss == "pairwise":
                ranking_loss = query_pairwise_loss(
                    logits,
                    label,
                    query_id,
                    negative_weight,
                    mode=args.pairwise_mode,
                    temperature=args.pairwise_temperature,
                )
            else:
                ranking_loss = query_listwise_loss(logits, label, query_id)
            if auxiliary_observed.any():
                auxiliary_loss = F.binary_cross_entropy_with_logits(
                    auxiliary_logits[auxiliary_observed],
                    auxiliary_target[auxiliary_observed],
                )
            else:
                auxiliary_loss = logits.sum() * 0.0
            loss = (
                point_loss
                + args.pairwise_weight * ranking_loss
                + args.auxiliary_weight * auxiliary_loss
            )
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(label)
            point_total += float(point_loss.item()) * len(label)
            pair_total += float(ranking_loss.item()) * len(label)
            auxiliary_total += float(auxiliary_loss.item()) * int(auxiliary_observed.sum())
            auxiliary_seen += int(auxiliary_observed.sum())
            seen += len(label)
        epoch_result = {
            "epoch": epoch,
            "loss": total / seen,
            "pointwise_bce": point_total / seen,
            "ranking_loss": pair_total / seen,
            "auxiliary_loss": auxiliary_total / max(auxiliary_seen, 1),
            "auxiliary_observations": auxiliary_seen,
        }
        epoch_results.append(epoch_result)
        print(json.dumps(epoch_result))

    predictions = predict_in_chunks(
        model,
        validation,
        store,
        dense_columns,
        False,
        validation_history,
        mean,
        std,
        args.batch_size,
        device,
    )
    metrics = ranking_metrics(validation, validation_queries, predictions, (10, 50))
    active_changes = []
    if args.hard_negative_ratio > 0:
        active_changes.append("route-aware hard negatives")
    if args.pairwise_weight > 0:
        active_changes.append(f"query-{args.ranking_loss} auxiliary loss")
    if args.query_relative_features:
        active_changes.append("query-relative retrieval-score features")
    if args.duration_advantage_aux:
        active_changes.append("duration-conditioned watch-advantage auxiliary task")
    if args.funnel_click_long:
        active_changes.append("ESMM-style click-to-long-view funnel")
    report = {
        "status": "development_only",
        "model": (
            "ESMM-style Funnel DIN"
            if args.funnel_click_long
            else "parameter-matched DIN"
        ),
        "training_change": " plus ".join(active_changes) if active_changes else "strict BCE control",
        "ranking_loss": args.ranking_loss,
        "pairwise_weight": args.pairwise_weight,
        "pairwise_mode": args.pairwise_mode,
        "pairwise_temperature": args.pairwise_temperature,
        "hard_negative_ratio": args.hard_negative_ratio,
        "query_relative_features": args.query_relative_features,
        "query_relative_columns": QUERY_RELATIVE_COLUMNS if args.query_relative_features else [],
        "duration_advantage_aux": args.duration_advantage_aux,
        "funnel_click_long": args.funnel_click_long,
        "funnel_click_positive_rows": int(auxiliary_values.sum()) if args.funnel_click_long else 0,
        "funnel_label_corrections": funnel_label_corrections,
        "auxiliary_weight": args.auxiliary_weight,
        "auxiliary_label_period": [args.target_start_date, args.target_end_date],
        "auxiliary_observed_rows": int(auxiliary_mask.sum()),
        "auxiliary_observed_fraction": float(auxiliary_mask.mean()),
        "hidden_size": hidden_size,
        "sampling": sampling_report,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_target": target_parameter_count,
        "train_fit_end_date": args.train_fit_end_date,
        "validation_fit_end_date": args.validation_fit_end_date,
        "epochs": epoch_results,
        "elapsed_seconds": time.perf_counter() - started,
        "validation_metrics": metrics,
        "guardrail": "The previously read V2 final temporal test is not evaluated or used for this post-hoc exploration.",
    }
    torch.save(model.state_dict(), output_dir / "model.pt")
    if args.funnel_click_long:
        np.savez(
            output_dir / "model.normalization.npz", mean=mean, std=std,
            dense_columns=dense_columns, hidden_size=hidden_size,
        )
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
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
