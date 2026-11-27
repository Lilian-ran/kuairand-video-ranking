"""Run a compact MLP ranking baseline on the frozen KuaiRand validation split."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from rankmixer import CompactRankMixerBlock


INTERACTION_COLUMNS = [
    "user_id",
    "video_id",
    "video_idx",
    "date",
    "hourmin",
    "tab",
    "history_len",
    "long_view",
]


def factorize(values: pd.Series) -> tuple[np.ndarray, int]:
    normalized = values.astype("string").fillna("__MISSING__")
    codes, uniques = pd.factorize(normalized, sort=True)
    return codes.astype(np.int64) + 1, len(uniques) + 1


def load_rows(path: Path, limit: int) -> tuple[pd.DataFrame, np.ndarray]:
    table = pq.read_table(path, columns=[*INTERACTION_COLUMNS, "history_video_idxs"])
    if limit > 0:
        table = table.slice(0, min(limit, table.num_rows))
    history_array = table["history_video_idxs"].combine_chunks()
    histories = history_array.values.to_numpy(zero_copy_only=False).reshape(len(table), -1).astype(np.int64)
    return table.drop(["history_video_idxs"]).to_pandas(), histories


def build_feature_store(processed_dir: Path) -> dict:
    users = pq.read_table(processed_dir / "user_features.parquet").to_pandas().sort_values("user_id")
    videos = pq.read_table(processed_dir / "video_features.parquet").to_pandas().sort_values("video_id")
    if not np.array_equal(users["user_id"].to_numpy(), np.arange(len(users))):
        raise ValueError("user feature table is not contiguous by user_id")
    if not np.array_equal(videos["video_id"].to_numpy(), np.arange(len(videos))):
        raise ValueError("video feature table is not contiguous by video_id")

    user_categories = {}
    user_cardinalities = {}
    for column in ["user_active_degree", "register_days_range", "onehot_feat3"]:
        user_categories[column], user_cardinalities[column] = factorize(users[column])

    item_categories = {}
    item_cardinalities = {}
    item_source = {
        "author": videos["author_id"],
        "video_type": videos["video_type"],
        "upload_type": videos["upload_type"],
        "music_type": videos["music_type"],
        "primary_tag": videos["tag"].astype("string").str.split(",").str[0],
    }
    for column, values in item_source.items():
        item_categories[column], item_cardinalities[column] = factorize(values)

    user_numeric = np.stack(
        [
            np.log1p(pd.to_numeric(users[column], errors="coerce").fillna(0).clip(lower=0).to_numpy())
            for column in ["follow_user_num", "fans_user_num", "friend_user_num", "register_days"]
        ],
        axis=1,
    ).astype(np.float32)
    duration = pd.to_numeric(videos["video_duration"], errors="coerce").fillna(0).clip(lower=0)
    width = pd.to_numeric(videos["server_width"], errors="coerce").fillna(0).clip(lower=0)
    height = pd.to_numeric(videos["server_height"], errors="coerce").fillna(0).clip(lower=0)
    item_numeric = np.stack(
        [
            np.log1p(duration.to_numpy()),
            np.divide(width.to_numpy(), np.maximum(height.to_numpy(), 1)),
        ],
        axis=1,
    ).astype(np.float32)
    return {
        "user_categories": user_categories,
        "user_cardinalities": user_cardinalities,
        "item_categories": item_categories,
        "item_cardinalities": item_cardinalities,
        "user_numeric": user_numeric,
        "item_numeric": item_numeric,
        "user_count": len(users),
        "item_count": len(videos),
    }


def make_features(frame: pd.DataFrame, store: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = frame["user_id"].to_numpy(dtype=np.int64, copy=False)
    videos = frame["video_id"].to_numpy(dtype=np.int64, copy=False)
    dates = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d")
    hours = (frame["hourmin"].to_numpy(dtype=np.int64, copy=False) // 100).clip(0, 23)
    weekdays = dates.dt.day_of_week.to_numpy(dtype=np.int64, copy=False)

    categorical = np.stack(
        [
            users + 1,
            frame["video_idx"].to_numpy(dtype=np.int64, copy=False),
            frame["tab"].to_numpy(dtype=np.int64, copy=False) + 1,
            hours + 1,
            weekdays + 1,
            store["user_categories"]["user_active_degree"][users],
            store["user_categories"]["register_days_range"][users],
            store["user_categories"]["onehot_feat3"][users],
            store["item_categories"]["author"][videos],
            store["item_categories"]["video_type"][videos],
            store["item_categories"]["upload_type"][videos],
            store["item_categories"]["music_type"][videos],
            store["item_categories"]["primary_tag"][videos],
        ],
        axis=1,
    ).astype(np.int64)
    history_length = frame["history_len"].to_numpy(dtype=np.float32, copy=False)[:, None] / 50.0
    numeric = np.concatenate(
        [history_length, store["user_numeric"][users], store["item_numeric"][videos]], axis=1
    ).astype(np.float32)
    labels = frame["long_view"].to_numpy(dtype=np.float32, copy=False)
    return categorical, numeric, labels


class FeatureEncoder(nn.Module):
    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, dimension, padding_idx=0) for cardinality, dimension in zip(cardinalities, dimensions, strict=True)]
        )
        self.output_size = sum(dimensions) + numeric_size

    def forward(self, categorical: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        embedded = [layer(categorical[:, index]) for index, layer in enumerate(self.embeddings)]
        return torch.cat([*embedded, numeric], dim=1)


class RankingMLP(nn.Module):
    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__()
        self.encoder = FeatureEncoder(cardinalities, dimensions, numeric_size)
        self.network = nn.Sequential(
            nn.Linear(self.encoder.output_size, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.network(self.encoder(categorical, numeric)).squeeze(1)


class CrossNetworkV2(nn.Module):
    def __init__(self, input_size: int, layers: int = 3) -> None:
        super().__init__()
        self.weights = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(layers)])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        crossed = inputs
        for layer in self.weights:
            crossed = inputs * layer(crossed) + crossed
        return crossed


class RankingDCNv2(nn.Module):
    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__()
        self.encoder = FeatureEncoder(cardinalities, dimensions, numeric_size)
        input_size = self.encoder.output_size
        self.cross = CrossNetworkV2(input_size, layers=3)
        self.deep = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.output = nn.Linear(input_size + 64, 1)

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        encoded = self.encoder(categorical, numeric)
        return self.output(torch.cat([self.cross(encoded), self.deep(encoded)], dim=1)).squeeze(1)


class RankingDIN(nn.Module):
    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__()
        self.encoder = FeatureEncoder(cardinalities, dimensions, numeric_size)
        item_dimension = dimensions[1]
        self.attention = nn.Sequential(
            nn.Linear(item_dimension * 4, 64),
            nn.PReLU(),
            nn.Linear(64, 32),
            nn.PReLU(),
            nn.Linear(32, 1),
        )
        self.network = nn.Sequential(
            nn.Linear(self.encoder.output_size + item_dimension, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def _encode_with_interest(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None
    ) -> torch.Tensor:
        if history is None:
            raise ValueError("DIN requires history_video_idxs")
        encoded = self.encoder(categorical, numeric)
        item_embedding = self.encoder.embeddings[1]
        candidate = item_embedding(categorical[:, 1])
        historical = item_embedding(history)
        expanded_candidate = candidate.unsqueeze(1).expand_as(historical)
        attention_input = torch.cat(
            [historical, expanded_candidate, historical - expanded_candidate, historical * expanded_candidate],
            dim=-1,
        )
        scores = self.attention(attention_input).squeeze(-1)
        mask = history.ne(0)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1) * mask
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-9)
        interest = torch.sum(historical * weights.unsqueeze(-1), dim=1)
        return torch.cat([encoded, interest], dim=1)

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.network(self._encode_with_interest(categorical, numeric, history)).squeeze(1)


class RankingDINDualMLPMatched(RankingDIN):
    """Parameter-matched control: two plain DIN-MLP streams without RankMixer."""

    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__(cardinalities, dimensions, numeric_size)
        del self.network
        input_size = self.encoder.output_size + dimensions[1]

        def make_stream() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(input_size, 136),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(136, 64),
                nn.ReLU(),
            )

        self.stream_one = make_stream()
        self.stream_two = make_stream()
        self.fusion = nn.Linear(128, 1)

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        features = self._encode_with_interest(categorical, numeric, history)
        first = self.stream_one(features)
        second = self.stream_two(features)
        return self.fusion(torch.cat([first, second], dim=1)).squeeze(1)


class RankingDINRankMixer(nn.Module):
    """DIN interest pooling followed by six semantic RankMixer tokens."""

    NUM_TOKENS = 6
    TOKEN_DIM = 24
    POOLING = "mean"

    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__()
        if numeric_size != 7:
            raise ValueError(f"expected seven numerical inputs, got {numeric_size}")
        self.encoder = FeatureEncoder(cardinalities, dimensions, numeric_size)
        item_dimension = dimensions[1]
        self.attention = nn.Sequential(
            nn.Linear(item_dimension * 4, 64),
            nn.PReLU(),
            nn.Linear(64, 32),
            nn.PReLU(),
            nn.Linear(32, 1),
        )

        self.user_id_projection = nn.Linear(dimensions[0], self.TOKEN_DIM)
        self.item_id_projection = nn.Linear(dimensions[1], self.TOKEN_DIM)
        self.user_projection = nn.Linear(sum(dimensions[5:8]) + 5, self.TOKEN_DIM)
        self.item_projection = nn.Linear(sum(dimensions[8:13]) + 2, self.TOKEN_DIM)
        self.context_projection = nn.Linear(sum(dimensions[2:5]), self.TOKEN_DIM)
        self.interest_projection = nn.Linear(item_dimension, self.TOKEN_DIM)
        self.rankmixer = CompactRankMixerBlock(
            num_tokens=self.NUM_TOKENS,
            token_dim=self.TOKEN_DIM,
            expansion=2,
            dropout=0.1,
        )
        self.output = nn.Sequential(
            nn.Linear(self.TOKEN_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def _encode_fields_interest(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        if history is None:
            raise ValueError("DIN-RankMixer requires history_video_idxs")
        fields = [layer(categorical[:, index]) for index, layer in enumerate(self.encoder.embeddings)]
        encoded = torch.cat([*fields, numeric], dim=1)
        item_embedding = self.encoder.embeddings[1]
        candidate = fields[1]
        historical = item_embedding(history)
        expanded_candidate = candidate.unsqueeze(1).expand_as(historical)
        attention_input = torch.cat(
            [historical, expanded_candidate, historical - expanded_candidate, historical * expanded_candidate],
            dim=-1,
        )
        scores = self.attention(attention_input).squeeze(-1)
        mask = history.ne(0)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1) * mask
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-9)
        interest = torch.sum(historical * weights.unsqueeze(-1), dim=1)
        return fields, encoded, interest

    def _encode_rankmixer_inputs(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fields, encoded, interest = self._encode_fields_interest(categorical, numeric, history)
        tokens = torch.stack(
            [
                self.user_id_projection(fields[0]),
                self.item_id_projection(fields[1]),
                self.user_projection(torch.cat([*fields[5:8], numeric[:, :5]], dim=1)),
                self.item_projection(torch.cat([*fields[8:13], numeric[:, 5:]], dim=1)),
                self.context_projection(torch.cat(fields[2:5], dim=1)),
                self.interest_projection(interest),
            ],
            dim=1,
        )
        return encoded, interest, tokens

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        _, _, tokens = self._encode_rankmixer_inputs(categorical, numeric, history)
        mixed_tokens = self.rankmixer(tokens)
        mixed = mixed_tokens.mean(dim=1)
        return self.output(mixed).squeeze(1)


class RankingDINRankMixerFlat(RankingDINRankMixer):
    """Ablation that preserves all mixed tokens instead of mean pooling."""

    POOLING = "flatten"

    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__(cardinalities, dimensions, numeric_size)
        self.output = nn.Sequential(
            nn.Linear(self.NUM_TOKENS * self.TOKEN_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        _, _, tokens = self._encode_rankmixer_inputs(categorical, numeric, history)
        mixed = self.rankmixer(tokens).reshape(tokens.shape[0], -1)
        return self.output(mixed).squeeze(1)


class RankingDINDualRankMixer(RankingDINRankMixer):
    """SeRankMixer-inspired two-route model with shared embeddings and DIN interest.

    The shallow route retains the uncompressed feature vector used by DIN. The
    deep route applies RankMixer to six semantic tokens. Concatenation provides
    a deliberately simple fusion baseline before testing a learned gate.
    """

    POOLING = "dual_concat"

    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__(cardinalities, dimensions, numeric_size)
        del self.output
        item_dimension = dimensions[1]
        self.shallow_route = nn.Sequential(
            nn.Linear(self.encoder.output_size + item_dimension, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.deep_route = nn.Sequential(
            nn.Linear(self.NUM_TOKENS * self.TOKEN_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.fusion = nn.Linear(128, 1)

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        encoded, interest, tokens = self._encode_rankmixer_inputs(categorical, numeric, history)
        shallow = self.shallow_route(torch.cat([encoded, interest], dim=1))
        deep = self.deep_route(self.rankmixer(tokens).reshape(tokens.shape[0], -1))
        return self.fusion(torch.cat([shallow, deep], dim=1)).squeeze(1)


class RankingDINFieldRankMixer(RankingDINRankMixer):
    """Parameter-matched dual model with one token per semantic feature field.

    Thirteen categorical fields remain independent. DIN interest plus history
    length, four user numerical fields, and two item numerical fields form the
    remaining three tokens, for sixteen tokens in total.
    """

    NUM_TOKENS = 16
    TOKEN_DIM = 16
    POOLING = "dual_concat_field"

    def __init__(self, cardinalities: list[int], dimensions: list[int], numeric_size: int) -> None:
        super().__init__(cardinalities, dimensions, numeric_size)
        for name in (
            "user_id_projection",
            "item_id_projection",
            "user_projection",
            "item_projection",
            "context_projection",
            "interest_projection",
            "rankmixer",
            "output",
        ):
            delattr(self, name)

        self.field_projections = nn.ModuleList(
            [nn.Linear(dimension, self.TOKEN_DIM) for dimension in dimensions]
        )
        item_dimension = dimensions[1]
        self.history_projection = nn.Linear(item_dimension + 1, self.TOKEN_DIM)
        self.user_numeric_projection = nn.Linear(4, self.TOKEN_DIM)
        self.item_numeric_projection = nn.Linear(2, self.TOKEN_DIM)
        self.rankmixer = CompactRankMixerBlock(
            num_tokens=self.NUM_TOKENS,
            token_dim=self.TOKEN_DIM,
            expansion=2,
            dropout=0.1,
        )
        self.shallow_route = nn.Sequential(
            nn.Linear(self.encoder.output_size + item_dimension, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.deep_route = nn.Sequential(
            nn.Linear(self.NUM_TOKENS * self.TOKEN_DIM, 28),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.fusion = nn.Linear(64 + 28, 1)

    def _encode_rankmixer_inputs(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fields, encoded, interest = self._encode_fields_interest(categorical, numeric, history)
        tokens = [
            projection(field)
            for projection, field in zip(self.field_projections, fields, strict=True)
        ]
        tokens.extend(
            [
                self.history_projection(torch.cat([interest, numeric[:, :1]], dim=1)),
                self.user_numeric_projection(numeric[:, 1:5]),
                self.item_numeric_projection(numeric[:, 5:]),
            ]
        )
        return encoded, interest, torch.stack(tokens, dim=1)

    def forward(
        self, categorical: torch.Tensor, numeric: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        encoded, interest, tokens = self._encode_rankmixer_inputs(categorical, numeric, history)
        shallow = self.shallow_route(torch.cat([encoded, interest], dim=1))
        deep = self.deep_route(self.rankmixer(tokens).reshape(tokens.shape[0], -1))
        return self.fusion(torch.cat([shallow, deep], dim=1)).squeeze(1)


MODEL_CLASSES = {
    "mlp": RankingMLP,
    "dcnv2": RankingDCNv2,
    "din": RankingDIN,
    "din_dual_mlp_matched": RankingDINDualMLPMatched,
    "din_rankmixer": RankingDINRankMixer,
    "din_rankmixer_flat": RankingDINRankMixerFlat,
    "din_rankmixer_dual": RankingDINDualRankMixer,
    "din_rankmixer_field_dual": RankingDINFieldRankMixer,
}


def architecture_config(store: dict) -> tuple[list[int], list[int]]:
    cardinalities = [
        store["user_count"] + 1,
        store["item_count"] + 1,
        16,
        25,
        8,
        store["user_cardinalities"]["user_active_degree"],
        store["user_cardinalities"]["register_days_range"],
        store["user_cardinalities"]["onehot_feat3"],
        store["item_cardinalities"]["author"],
        store["item_cardinalities"]["video_type"],
        store["item_cardinalities"]["upload_type"],
        store["item_cardinalities"]["music_type"],
        store["item_cardinalities"]["primary_tag"],
    ]
    dimensions = [16, 16, 4, 4, 4, 4, 4, 8, 12, 4, 8, 4, 8]
    return cardinalities, dimensions


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probabilities = []
    labels = []
    losses = []
    criterion = nn.BCEWithLogitsLoss()
    for categorical, numeric, history, label in loader:
        categorical = categorical.to(device)
        numeric = numeric.to(device)
        history = history.to(device)
        label = label.to(device)
        logits = model(categorical, numeric, history)
        losses.append(float(criterion(logits, label).item()) * len(label))
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(label.cpu().numpy())
    y_true = np.concatenate(labels)
    y_prob = np.concatenate(probabilities)
    return y_true, y_prob, sum(losses) / len(y_true)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=[
            "mlp",
            "dcnv2",
            "din",
            "din_dual_mlp_matched",
            "din_rankmixer",
            "din_rankmixer_flat",
            "din_rankmixer_dual",
            "din_rankmixer_field_dual",
        ],
        default="mlp",
    )
    parser.add_argument("--max-train-rows", type=int, default=200_000)
    parser.add_argument("--max-validation-rows", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_dir = args.data_dir.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    store = build_feature_store(data_dir)
    train_frame, train_history = load_rows(data_dir / "train.parquet", args.max_train_rows)
    validation_frame, valid_history = load_rows(data_dir / "validation.parquet", args.max_validation_rows)
    train_cat, train_num, train_y = make_features(train_frame, store)
    valid_cat, valid_num, valid_y = make_features(validation_frame, store)
    mean = train_num.mean(axis=0, keepdims=True)
    std = train_num.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    train_num = (train_num - mean) / std
    valid_num = (valid_num - mean) / std

    cardinalities, dimensions = architecture_config(store)
    model_class = MODEL_CLASSES[args.model]
    model = model_class(cardinalities, dimensions, train_num.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_cat),
            torch.from_numpy(train_num),
            torch.from_numpy(train_history),
            torch.from_numpy(train_y),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    valid_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(valid_cat),
            torch.from_numpy(valid_num),
            torch.from_numpy(valid_history),
            torch.from_numpy(valid_y),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    started = time.perf_counter()
    epoch_results = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for categorical, numeric, history, label in train_loader:
            categorical = categorical.to(device)
            numeric = numeric.to(device)
            history = history.to(device)
            label = label.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(categorical, numeric, history)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(label)
            seen += len(label)
        y_true, y_prob, validation_bce = predict(model, valid_loader, device)
        metrics = {
            "epoch": epoch,
            "train_bce": loss_sum / seen,
            "validation_bce": validation_bce,
            "validation_auc": float(roc_auc_score(y_true, y_prob)),
            "validation_logloss": float(log_loss(y_true, y_prob, labels=[0, 1])),
            "prediction_mean": float(y_prob.mean()),
        }
        epoch_results.append(metrics)
        print(json.dumps(metrics, indent=2))

    elapsed = time.perf_counter() - started
    constant = np.full_like(valid_y, train_y.mean(), dtype=np.float64)
    result = {
        "status": "pilot" if args.max_train_rows > 0 else "full_baseline",
        "model": args.model.upper(),
        "primary_label": "long_view",
        "device": str(device),
        "train_rows": len(train_y),
        "validation_rows": len(valid_y),
        "train_positive_rate": float(train_y.mean()),
        "validation_positive_rate": float(valid_y.mean()),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": elapsed,
        "epochs": epoch_results,
        "constant_baseline": {
            "auc": 0.5,
            "logloss": float(log_loss(valid_y, constant, labels=[0, 1])),
        },
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
        "note": "Validation only. Test and random-test predictions were not computed.",
    }
    if args.model in {
        "din_rankmixer",
        "din_rankmixer_flat",
        "din_rankmixer_dual",
        "din_rankmixer_field_dual",
    }:
        rankmixer_class = MODEL_CLASSES[args.model]
        result["rankmixer"] = {
            "num_tokens": rankmixer_class.NUM_TOKENS,
            "token_dim": rankmixer_class.TOKEN_DIM,
            "layers": 1,
            "expansion": 2,
            "pooling": rankmixer_class.POOLING,
            "token_mixing": "parameter-free H=T reshape/transpose",
            "ffn": "independent per-token GELU FFN",
        }
    torch.save(model.state_dict(), output_dir / "model.pt")
    (output_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote results to {output_dir}")


if __name__ == "__main__":
    main()
