"""Build leakage-safe ranking splits and behavior histories from KuaiRand-Pure."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


INTERACTION_COLUMNS = [
    "user_id",
    "video_id",
    "date",
    "hourmin",
    "time_ms",
    "tab",
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "is_profile_enter",
    "is_rand",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def make_prefix_histories(
    frame: pd.DataFrame, max_history: int, user_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return histories before each row plus each user's final training history."""
    histories = np.zeros((len(frame), max_history), dtype=np.int32)
    lengths = np.zeros(len(frame), dtype=np.int16)
    state = [deque(maxlen=max_history) for _ in range(user_count)]

    users = frame["user_id"].to_numpy(dtype=np.int32, copy=False)
    videos = frame["video_id"].to_numpy(dtype=np.int32, copy=False) + 1
    positives = frame["long_view"].to_numpy(dtype=np.int8, copy=False)
    for row_index, (user, video, positive) in enumerate(zip(users, videos, positives, strict=True)):
        history = state[int(user)]
        length = len(history)
        lengths[row_index] = length
        if length:
            histories[row_index, max_history - length :] = history
        if positive:
            history.append(int(video))

    final_histories = np.zeros((user_count, max_history), dtype=np.int32)
    final_lengths = np.zeros(user_count, dtype=np.int16)
    for user, history in enumerate(state):
        length = len(history)
        final_lengths[user] = length
        if length:
            final_histories[user, max_history - length :] = history
    return histories, lengths, final_histories, final_lengths


def make_fixed_list(values: np.ndarray) -> pa.FixedSizeListArray:
    width = values.shape[1]
    flattened = pa.array(values.reshape(-1), type=pa.int32())
    return pa.FixedSizeListArray.from_arrays(flattened, width)


def write_interactions(
    frame: pd.DataFrame,
    histories: np.ndarray,
    lengths: np.ndarray,
    path: Path,
) -> None:
    base = frame.loc[:, INTERACTION_COLUMNS].copy()
    base.insert(2, "video_idx", base["video_id"].to_numpy(dtype=np.int32) + 1)
    base["history_len"] = lengths
    table = pa.Table.from_pandas(base, preserve_index=False)
    table = table.append_column("history_video_idxs", make_fixed_list(histories))
    pq.write_table(table, path, compression="zstd", use_dictionary=True)


def label_summary(frame: pd.DataFrame) -> dict[str, int | float]:
    return {
        "rows": len(frame),
        "users": int(frame["user_id"].nunique()),
        "items": int(frame["video_id"].nunique()),
        "date_min": int(frame["date"].min()),
        "date_max": int(frame["date"].max()),
        "click_rate": float(frame["is_click"].mean()),
        "long_view_rate": float(frame["long_view"].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--max-history", type=int, default=50)
    parser.add_argument("--validation-end", type=int, default=20220429)
    args = parser.parse_args()

    if args.max_history <= 0:
        raise ValueError("--max-history must be positive")
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    unexpected = [path for path in output_dir.iterdir() if path.name != ".gitkeep"]
    if unexpected:
        raise RuntimeError(f"output directory must be empty: {output_dir}")

    train_path = data_dir / "log_standard_4_08_to_4_21_pure.csv"
    future_path = data_dir / "log_standard_4_22_to_5_08_pure.csv"
    random_path = data_dir / "log_random_4_22_to_5_08_pure.csv"
    source_paths = [
        train_path,
        future_path,
        random_path,
        data_dir / "user_features_pure.csv",
        data_dir / "video_features_basic_pure.csv",
    ]

    print("reading interaction logs")
    train = pd.read_csv(train_path)
    future = pd.read_csv(future_path)
    random_future = pd.read_csv(random_path)
    train["_source_row"] = np.arange(len(train), dtype=np.int64)
    train = train.sort_values(["time_ms", "_source_row"], kind="stable").drop(columns="_source_row")
    future = future.sort_values("time_ms", kind="stable")
    random_future = random_future.sort_values("time_ms", kind="stable")

    if int(train["date"].max()) >= int(future["date"].min()):
        raise ValueError("training and future dates overlap")
    if not set(train["is_rand"].unique()).issubset({0}):
        raise ValueError("standard training log contains random rows")
    if not set(future["is_rand"].unique()).issubset({0}):
        raise ValueError("standard future log contains random rows")
    if not set(random_future["is_rand"].unique()).issubset({1}):
        raise ValueError("random future log contains standard rows")

    user_count = max(
        int(train["user_id"].max()),
        int(future["user_id"].max()),
        int(random_future["user_id"].max()),
    ) + 1
    print("building prefix histories for training rows")
    train_histories, train_lengths, frozen_histories, frozen_lengths = make_prefix_histories(
        train, args.max_history, user_count
    )

    validation = future.loc[future["date"] <= args.validation_end].copy()
    test = future.loc[future["date"] > args.validation_end].copy()
    if validation.empty or test.empty:
        raise ValueError("validation boundary produced an empty split")

    print("writing train/validation/test/random_test parquet files")
    write_interactions(train, train_histories, train_lengths, output_dir / "train.parquet")
    del train_histories
    for name, frame in [
        ("validation", validation),
        ("test", test),
        ("random_test", random_future),
    ]:
        users = frame["user_id"].to_numpy(dtype=np.int32, copy=False)
        write_interactions(
            frame,
            frozen_histories[users],
            frozen_lengths[users],
            output_dir / f"{name}.parquet",
        )

    user_features = pd.read_csv(data_dir / "user_features_pure.csv")
    video_features = pd.read_csv(data_dir / "video_features_basic_pure.csv")
    pq.write_table(pa.Table.from_pandas(user_features, preserve_index=False), output_dir / "user_features.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(video_features, preserve_index=False), output_dir / "video_features.parquet", compression="zstd")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(data_dir),
        "source_sha256": {path.name: sha256(path) for path in source_paths},
        "protocol": {
            "primary_label": "long_view",
            "auxiliary_label": "is_click",
            "validation_end": args.validation_end,
            "max_history": args.max_history,
            "padding_idx": 0,
            "video_idx": "raw video_id + 1",
            "train_history": "strict prefix of earlier long_view=1 rows",
            "evaluation_history": "frozen long_view=1 history from the training period only",
            "random_test_usage": "locked stress test; do not tune on it",
        },
        "splits": {
            "train": label_summary(train),
            "validation": label_summary(validation),
            "test": label_summary(test),
            "random_test": label_summary(random_future),
            "random_test_tab1": label_summary(random_future.loc[random_future["tab"] == 1]),
        },
        "history": {
            "train_empty_rate": float((train_lengths == 0).mean()),
            "train_mean_length": float(train_lengths.mean()),
            "train_max_length": int(train_lengths.max()),
            "frozen_users_with_history": int((frozen_lengths > 0).sum()),
            "frozen_empty_user_rate": float((frozen_lengths == 0).mean()),
            "frozen_mean_length": float(frozen_lengths.mean()),
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest["splits"], ensure_ascii=False, indent=2))
    print(f"prepared dataset: {output_dir}")


if __name__ == "__main__":
    main()
