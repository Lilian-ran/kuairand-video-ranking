"""Train DIN or Field RankMixer on the fixed V2 multi-channel candidate pool.

The script deliberately exposes candidate absolute duration as an ablation switch.
This prevents the long-view label shortcut from being silently mixed with interest
modeling gains.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate_candidate_baselines import ranking_metrics
from rankmixer import CompactRankMixerBlock
from run_mlp_baseline import FeatureEncoder, build_feature_store
from train_candidate_ranker import (
    BASE_FEATURE_COLUMNS,
    FEATURE_SET_EXTRAS,
    load_candidates,
    sample_training_rows,
)


CAT_NAMES = (
    "user_id",
    "video_id",
    "user_active_degree",
    "register_days_range",
    "onehot_feat3",
    "author",
    "video_type",
    "upload_type",
    "music_type",
    "primary_tag",
)
CAT_DIMS = [16, 16, 4, 4, 8, 12, 4, 8, 4, 8]


def architecture(store: dict) -> tuple[list[int], list[int]]:
    cardinalities = [
        store["user_count"] + 1,
        store["item_count"] + 1,
        store["user_cardinalities"]["user_active_degree"],
        store["user_cardinalities"]["register_days_range"],
        store["user_cardinalities"]["onehot_feat3"],
        store["item_cardinalities"]["author"],
        store["item_cardinalities"]["video_type"],
        store["item_cardinalities"]["upload_type"],
        store["item_cardinalities"]["music_type"],
        store["item_cardinalities"]["primary_tag"],
    ]
    return cardinalities, CAT_DIMS


def build_user_histories(
    processed_dir: Path, fit_end_date: int, user_count: int, max_history: int
) -> np.ndarray:
    columns = ["user_id", "video_id", "date", "time_ms", "long_view"]
    paths = [processed_dir / "train.parquet", processed_dir / "validation.parquet"]
    if (processed_dir / "test.parquet").exists():
        paths.append(processed_dir / "test.parquet")
    frame = pd.concat(
        [
            pq.read_table(path, columns=columns, filters=[
                ("date", "<=", fit_end_date), ("long_view", "=", 1),
            ]).to_pandas()
            for path in paths
        ],
        ignore_index=True,
    )
    frame = frame.sort_values(["user_id", "time_ms"], kind="stable")
    histories = np.zeros((user_count, max_history), dtype=np.int64)
    for user_id, group in frame.groupby("user_id", sort=False):
        seen: set[int] = set()
        reversed_unique = []
        for video_id in reversed(group["video_id"].astype(int).tolist()):
            if video_id not in seen:
                reversed_unique.append(video_id + 1)
                seen.add(video_id)
            if len(reversed_unique) == max_history:
                break
        ordered = list(reversed(reversed_unique))
        if ordered:
            histories[int(user_id), -len(ordered) :] = ordered
    return histories


def make_arrays(
    frame: pd.DataFrame,
    store: dict,
    dense_columns: list[str],
    include_absolute_duration: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = frame["query_user_id"].to_numpy(dtype=np.int64, copy=False)
    items = frame["video_id"].to_numpy(dtype=np.int64, copy=False)
    categorical = np.stack(
        [
            users + 1,
            items + 1,
            store["user_categories"]["user_active_degree"][users],
            store["user_categories"]["register_days_range"][users],
            store["user_categories"]["onehot_feat3"][users],
            store["item_categories"]["author"][items],
            store["item_categories"]["video_type"][items],
            store["item_categories"]["upload_type"][items],
            store["item_categories"]["music_type"][items],
            store["item_categories"]["primary_tag"][items],
        ],
        axis=1,
    ).astype(np.int64)
    item_numeric = store["item_numeric"][items, 1:2]
    parts = [
        (frame["history_length"].to_numpy(dtype=np.float32) / 50.0)[:, None],
        store["user_numeric"][users],
        item_numeric,
    ]
    if include_absolute_duration:
        parts.append(store["item_numeric"][items, :1])
    if dense_columns:
        parts.append(
            frame[dense_columns]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .to_numpy(dtype=np.float32)
        )
    numeric = np.concatenate(parts, axis=1).astype(np.float32)
    labels = frame["label"].to_numpy(dtype=np.float32, copy=False)
    return categorical, numeric, labels


class CandidateDIN(nn.Module):
    def __init__(
        self,
        cardinalities: list[int],
        dimensions: list[int],
        numeric_size: int,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = FeatureEncoder(cardinalities, dimensions, numeric_size)
        item_dim = dimensions[1]
        self.attention = nn.Sequential(
            nn.Linear(item_dim * 4, 64), nn.PReLU(), nn.Linear(64, 32), nn.PReLU(), nn.Linear(32, 1)
        )
        self.output = nn.Sequential(
            nn.Linear(self.encoder.output_size + item_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def encode(self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor):
        fields = [layer(categorical[:, index]) for index, layer in enumerate(self.encoder.embeddings)]
        candidate = fields[1]
        historical = self.encoder.embeddings[1](history)
        expanded = candidate.unsqueeze(1).expand_as(historical)
        attention_input = torch.cat(
            [historical, expanded, historical - expanded, historical * expanded], dim=-1
        )
        scores = self.attention(attention_input).squeeze(-1)
        mask = history.ne(0)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1) * mask
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-9)
        interest = torch.sum(historical * weights.unsqueeze(-1), dim=1)
        encoded = torch.cat([*fields, numeric], dim=1)
        return fields, encoded, interest

    def forward(self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor):
        _, encoded, interest = self.encode(categorical, numeric, history)
        return self.output(torch.cat([encoded, interest], dim=1)).squeeze(1)


class CandidateFieldRankMixer(CandidateDIN):
    """Field-aware dual route with a dedicated retrieval-signal token."""

    TOKEN_DIM = 14

    def __init__(
        self,
        cardinalities: list[int],
        dimensions: list[int],
        numeric_size: int,
        structural_numeric_size: int,
    ) -> None:
        super().__init__(cardinalities, dimensions, numeric_size)
        del self.output
        self.structural_numeric_size = structural_numeric_size
        self.field_projections = nn.ModuleList(
            [nn.Linear(dimension, self.TOKEN_DIM) for dimension in dimensions]
        )
        self.history_projection = nn.Linear(dimensions[1] + 1, self.TOKEN_DIM)
        self.user_projection = nn.Linear(4, self.TOKEN_DIM)
        self.item_projection = nn.Linear(structural_numeric_size - 5, self.TOKEN_DIM)
        candidate_feature_size = numeric_size - structural_numeric_size
        self.candidate_projection = nn.Linear(candidate_feature_size, self.TOKEN_DIM)
        self.num_tokens = len(dimensions) + 4
        self.rankmixer = CompactRankMixerBlock(
            num_tokens=self.num_tokens, token_dim=self.TOKEN_DIM, expansion=2, dropout=0.1
        )
        shallow_size = self.encoder.output_size + dimensions[1]
        self.shallow = nn.Sequential(nn.Linear(shallow_size, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU())
        self.deep = nn.Sequential(
            nn.Linear(self.num_tokens * self.TOKEN_DIM, 64), nn.ReLU(), nn.Dropout(0.1)
        )
        self.fusion = nn.Linear(128, 1)

    def forward(self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor):
        fields, encoded, interest = self.encode(categorical, numeric, history)
        tokens = [
            projection(field)
            for projection, field in zip(self.field_projections, fields, strict=True)
        ]
        tokens.extend(
            [
                self.history_projection(torch.cat([interest, numeric[:, :1]], dim=1)),
                self.user_projection(numeric[:, 1:5]),
                self.item_projection(numeric[:, 5 : self.structural_numeric_size]),
                self.candidate_projection(numeric[:, self.structural_numeric_size :]),
            ]
        )
        mixed = self.rankmixer(torch.stack(tokens, dim=1)).reshape(len(numeric), -1)
        return self.fusion(torch.cat([self.shallow(torch.cat([encoded, interest], dim=1)), self.deep(mixed)], dim=1)).squeeze(1)


class CandidateMultiRouteRankMixer(CandidateDIN):
    """Keep four retrieval routes separate until after token mixing."""

    def __init__(
        self,
        cardinalities: list[int],
        dimensions: list[int],
        numeric_size: int,
        structural_numeric_size: int,
    ) -> None:
        super().__init__(cardinalities, dimensions, numeric_size)
        del self.output
        self.structural_numeric_size = structural_numeric_size
        candidate_size = numeric_size - structural_numeric_size
        if candidate_size < 13:
            raise ValueError("multi-route RankMixer requires 13 base retrieval features")
        self.has_match_token = candidate_size > 13
        self.num_tokens = len(dimensions) + 3 + 1 + 4 + int(self.has_match_token)
        self.token_dim = self.num_tokens
        self.field_projections = nn.ModuleList(
            [nn.Linear(dimension, self.token_dim) for dimension in dimensions]
        )
        self.history_projection = nn.Linear(dimensions[1] + 1, self.token_dim)
        self.user_projection = nn.Linear(4, self.token_dim)
        self.item_projection = nn.Linear(structural_numeric_size - 5, self.token_dim)
        self.source_count_projection = nn.Linear(1, self.token_dim)
        self.route_projections = nn.ModuleList([nn.Linear(3, self.token_dim) for _ in range(4)])
        if self.has_match_token:
            self.match_projection = nn.Linear(candidate_size - 13, self.token_dim)
        self.rankmixer = CompactRankMixerBlock(
            num_tokens=self.num_tokens, token_dim=self.token_dim, expansion=2, dropout=0.1
        )
        shallow_size = self.encoder.output_size + dimensions[1]
        self.shallow = nn.Sequential(
            nn.Linear(shallow_size, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU()
        )
        self.deep = nn.Sequential(
            nn.Linear(self.num_tokens * self.token_dim, 64), nn.ReLU(), nn.Dropout(0.1)
        )
        self.fusion = nn.Linear(128, 1)

    def forward(self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor):
        fields, encoded, interest = self.encode(categorical, numeric, history)
        candidate = numeric[:, self.structural_numeric_size :]
        tokens = [
            projection(field)
            for projection, field in zip(self.field_projections, fields, strict=True)
        ]
        tokens.extend(
            [
                self.history_projection(torch.cat([interest, numeric[:, :1]], dim=1)),
                self.user_projection(numeric[:, 1:5]),
                self.item_projection(numeric[:, 5 : self.structural_numeric_size]),
                self.source_count_projection(candidate[:, :1]),
            ]
        )
        for route, projection in enumerate(self.route_projections):
            route_features = candidate[:, [1 + route, 5 + route, 9 + route]]
            tokens.append(projection(route_features))
        if self.has_match_token:
            tokens.append(self.match_projection(candidate[:, 13:]))
        mixed = self.rankmixer(torch.stack(tokens, dim=1)).reshape(len(numeric), -1)
        shallow = self.shallow(torch.cat([encoded, interest], dim=1))
        return self.fusion(torch.cat([shallow, self.deep(mixed)], dim=1)).squeeze(1)


@torch.inference_mode()
def predict_in_chunks(
    model: nn.Module,
    frame: pd.DataFrame,
    store: dict,
    dense_columns: list[str],
    include_absolute_duration: bool,
    histories: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        categorical, numeric, _ = make_arrays(
            batch, store, dense_columns, include_absolute_duration
        )
        numeric = (numeric - mean) / std
        users = batch["query_user_id"].to_numpy(dtype=np.int64, copy=False)
        logits = model(
            torch.from_numpy(categorical).to(device),
            torch.from_numpy(numeric).to(device),
            torch.from_numpy(histories[users]).to(device),
        )
        predictions.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(predictions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--train-candidate-dir", type=Path, default=Path("outputs/multichannel_train_v2_fine"))
    parser.add_argument("--validation-candidate-dir", type=Path, default=Path("outputs/multichannel_validation_v2_fine"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=["din", "din_parameter_matched", "field_rankmixer", "multi_route_rankmixer"],
        default="din",
    )
    parser.add_argument("--feature-set", choices=list(FEATURE_SET_EXTRAS), default="base")
    parser.add_argument("--absolute-duration", choices=["exclude", "include"], default="exclude")
    parser.add_argument("--negatives-per-query", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fit-end-date", type=int, default=20220417)
    parser.add_argument("--validation-fit-end-date", type=int, default=20220421)
    parser.add_argument("--max-train-queries", type=int, default=0)
    parser.add_argument("--max-validation-queries", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    include_duration = args.absolute_duration == "include"
    dense_columns = [column for column in BASE_FEATURE_COLUMNS if column != "history_length"]
    dense_columns.extend(
        column
        for column in FEATURE_SET_EXTRAS[args.feature_set]
        if column != "candidate_log_duration"
    )

    load_columns = [*BASE_FEATURE_COLUMNS, *FEATURE_SET_EXTRAS[args.feature_set]]
    train, train_queries = load_candidates(args.train_candidate_dir, load_columns)
    validation, validation_queries = load_candidates(args.validation_candidate_dir, load_columns)
    if args.max_train_queries:
        keep = train_queries["query_user_id"].head(args.max_train_queries)
        train = train.loc[train["query_user_id"].isin(keep)]
        train_queries = train_queries.loc[train_queries["query_user_id"].isin(keep)]
    if args.max_validation_queries:
        keep = validation_queries["query_user_id"].head(args.max_validation_queries)
        validation = validation.loc[validation["query_user_id"].isin(keep)]
        validation_queries = validation_queries.loc[validation_queries["query_user_id"].isin(keep)]
    sampled = sample_training_rows(train, args.negatives_per_query, args.seed)

    store = build_feature_store(args.data_dir.resolve())
    train_history = build_user_histories(
        args.data_dir, args.train_fit_end_date, store["user_count"], 50
    )
    validation_history = build_user_histories(
        args.data_dir, args.validation_fit_end_date, store["user_count"], 50
    )
    train_cat, train_num, train_y = make_arrays(sampled, store, dense_columns, include_duration)
    train_users = sampled["query_user_id"].to_numpy(dtype=np.int64, copy=False)
    mean = train_num.mean(axis=0, keepdims=True)
    std = train_num.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    train_num = (train_num - mean) / std

    cardinalities, dimensions = architecture(store)
    structural_numeric_size = 7 if include_duration else 6
    if args.model == "din":
        model: nn.Module = CandidateDIN(cardinalities, dimensions, train_num.shape[1])
    elif args.model == "din_parameter_matched":
        model = CandidateDIN(cardinalities, dimensions, train_num.shape[1], hidden_size=410)
    elif args.model == "field_rankmixer":
        model = CandidateFieldRankMixer(
            cardinalities, dimensions, train_num.shape[1], structural_numeric_size
        )
    else:
        model = CandidateMultiRouteRankMixer(
            cardinalities, dimensions, train_num.shape[1], structural_numeric_size
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_cat),
            torch.from_numpy(train_num),
            torch.from_numpy(train_history[train_users]),
            torch.from_numpy(train_y),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    started = time.perf_counter()
    epoch_losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        rows = 0
        for categorical, numeric, history, label in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(categorical.to(device), numeric.to(device), history.to(device))
            loss = criterion(logits, label.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(label)
            rows += len(label)
        epoch_losses.append(loss_sum / rows)
        print(f"epoch={epoch} train_bce={epoch_losses[-1]:.6f}")

    predictions = predict_in_chunks(
        model,
        validation,
        store,
        dense_columns,
        include_duration,
        validation_history,
        mean,
        std,
        args.batch_size,
        device,
    )
    metrics = ranking_metrics(validation, validation_queries, predictions, (10, 50))
    report = {
        "status": "pilot" if args.max_train_queries or args.max_validation_queries else "full_validation",
        "model": args.model,
        "feature_set": args.feature_set,
        "absolute_duration": args.absolute_duration,
        "dense_features": dense_columns,
        "train_rows": len(sampled),
        "validation_rows": len(validation),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "epochs": args.epochs,
        "train_fit_end_date": args.train_fit_end_date,
        "validation_fit_end_date": args.validation_fit_end_date,
        "epoch_train_bce": epoch_losses,
        "elapsed_seconds": time.perf_counter() - started,
        "validation_metrics": metrics,
        "guardrail": "V2 validation only; V1 locked test and random-test are not used.",
    }
    torch.save(model.state_dict(), output_dir / "model.pt")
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
