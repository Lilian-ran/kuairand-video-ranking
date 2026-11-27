"""Validate processed KuaiRand ranking files against the frozen protocol."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def history_matrix(batch, column: str, width: int) -> np.ndarray:
    array = batch.column(batch.schema.get_field_index(column))
    return array.values.to_numpy(zero_copy_only=False).reshape(len(batch), width)


def column_numpy(batch, column: str) -> np.ndarray:
    return batch.column(batch.schema.get_field_index(column)).to_numpy(zero_copy_only=False)


def check_common(path: Path, width: int, expected_random: int, min_date: int, max_date: int) -> int:
    parquet = pq.ParquetFile(path)
    rows = 0
    for batch in parquet.iter_batches(batch_size=65_536):
        histories = history_matrix(batch, "history_video_idxs", width)
        lengths = column_numpy(batch, "history_len").astype(np.int64)
        videos = column_numpy(batch, "video_id").astype(np.int64)
        video_idxs = column_numpy(batch, "video_idx").astype(np.int64)
        dates = column_numpy(batch, "date").astype(np.int64)
        is_rand = column_numpy(batch, "is_rand").astype(np.int64)
        long_view = column_numpy(batch, "long_view").astype(np.int64)
        is_click = column_numpy(batch, "is_click").astype(np.int64)

        if not np.array_equal(video_idxs, videos + 1):
            raise AssertionError(f"video_idx mismatch in {path.name}")
        if not np.array_equal((histories != 0).sum(axis=1), lengths):
            raise AssertionError(f"history_len mismatch in {path.name}")
        if (histories < 0).any() or (histories > 7_583).any():
            raise AssertionError(f"history item out of range in {path.name}")
        transitions = np.diff((histories != 0).astype(np.int8), axis=1)
        if (transitions < 0).any():
            raise AssertionError(f"history is not left padded in {path.name}")
        if not np.isin(long_view, [0, 1]).all() or not np.isin(is_click, [0, 1]).all():
            raise AssertionError(f"non-binary label in {path.name}")
        if not (is_rand == expected_random).all():
            raise AssertionError(f"unexpected is_rand in {path.name}")
        if dates.min() < min_date or dates.max() > max_date:
            raise AssertionError(f"date outside split in {path.name}")
        rows += len(batch)
    return rows


def validate_train_prefixes(path: Path, width: int, user_count: int) -> None:
    state = [deque(maxlen=width) for _ in range(user_count)]
    parquet = pq.ParquetFile(path)
    previous_time = -1
    for batch in parquet.iter_batches(batch_size=32_768):
        histories = history_matrix(batch, "history_video_idxs", width)
        users = column_numpy(batch, "user_id").astype(np.int64)
        videos = column_numpy(batch, "video_idx").astype(np.int64)
        positives = column_numpy(batch, "long_view").astype(np.int64)
        times = column_numpy(batch, "time_ms").astype(np.int64)
        if times.min() < previous_time:
            raise AssertionError("training rows are not globally time sorted")
        previous_time = int(times.max())

        for index, (user, video, positive) in enumerate(zip(users, videos, positives, strict=True)):
            expected = np.zeros(width, dtype=np.int32)
            current = state[int(user)]
            if current:
                expected[width - len(current) :] = current
            if not np.array_equal(histories[index], expected):
                raise AssertionError(f"incorrect training prefix history for user {user}")
            if positive:
                current.append(int(video))


def frozen_histories_from_train(path: Path, width: int, user_count: int) -> np.ndarray:
    raw = pd.read_csv(path, usecols=["user_id", "video_id", "time_ms", "long_view"])
    raw["_row"] = np.arange(len(raw), dtype=np.int64)
    raw = raw.sort_values(["time_ms", "_row"], kind="stable")
    state = [deque(maxlen=width) for _ in range(user_count)]
    for user, video, positive in zip(raw["user_id"], raw["video_id"], raw["long_view"], strict=True):
        if positive:
            state[int(user)].append(int(video) + 1)
    expected = np.zeros((user_count, width), dtype=np.int32)
    for user, history in enumerate(state):
        if history:
            expected[user, width - len(history) :] = history
    return expected


def validate_frozen(path: Path, expected: np.ndarray, width: int) -> None:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=65_536):
        users = column_numpy(batch, "user_id").astype(np.int64)
        actual = history_matrix(batch, "history_video_idxs", width)
        if not np.array_equal(actual, expected[users]):
            raise AssertionError(f"evaluation history is not frozen in {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-data-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    args = parser.parse_args()

    raw_dir = args.raw_data_dir.resolve()
    processed = args.processed_dir.resolve()
    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    width = int(manifest["protocol"]["max_history"])
    user_count = 27_285

    expected_rows = {name: int(info["rows"]) for name, info in manifest["splits"].items() if name != "random_test_tab1"}
    checks = {
        "train": (0, 20220409, 20220421),
        "validation": (0, 20220422, 20220429),
        "test": (0, 20220430, 20220508),
        "random_test": (1, 20220422, 20220508),
    }
    for name, (is_rand, min_date, max_date) in checks.items():
        rows = check_common(processed / f"{name}.parquet", width, is_rand, min_date, max_date)
        if rows != expected_rows[name]:
            raise AssertionError(f"row count mismatch for {name}: {rows} != {expected_rows[name]}")
        print(f"common checks passed: {name} ({rows:,} rows)")

    validate_train_prefixes(processed / "train.parquet", width, user_count)
    print("strict training prefix histories passed")
    frozen = frozen_histories_from_train(
        raw_dir / "log_standard_4_08_to_4_21_pure.csv", width, user_count
    )
    for name in ["validation", "test", "random_test"]:
        validate_frozen(processed / f"{name}.parquet", frozen, width)
        print(f"frozen evaluation histories passed: {name}")

    print("all processed data checks passed")


if __name__ == "__main__":
    main()
