"""Fetch and maintain master Statcast pitcher and batter parquet files.

The script stores two queryable pitch-level datasets:

* data/cache/pitchers/pitcher.parquet
* data/cache/batters/batter.parquet

Only dates outside the existing parquet coverage are downloaded from pybaseball.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pybaseball as pyb


Role = Literal["pitcher", "batter"]

DEFAULT_CACHE_ROOT = Path("data") / "cache"
PITCHER_FILE = DEFAULT_CACHE_ROOT / "pitchers" / "pitcher.parquet"
BATTER_FILE = DEFAULT_CACHE_ROOT / "batters" / "batter.parquet"
DEDUPE_KEYS = ["game_pk", "at_bat_number", "pitch_number"]
RESERVED_PLAYER_SLOTS = 10_000


def parse_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value), "%Y-%m-%d").date()


def date_str(value: date) -> str:
    return value.strftime("%Y-%m-%d")


def role_path(role: Role, cache_root: Path = DEFAULT_CACHE_ROOT) -> Path:
    dirname = "pitchers" if role == "pitcher" else "batters"
    filename = "pitcher.parquet" if role == "pitcher" else "batter.parquet"
    return cache_root / dirname / filename


def meta_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def coverage_from_frame(df: pd.DataFrame) -> tuple[date | None, date | None]:
    if df.empty or "game_date" not in df.columns:
        return None, None
    dates = pd.to_datetime(df["game_date"], errors="coerce").dropna()
    if dates.empty:
        return None, None
    return dates.min().date(), dates.max().date()


def missing_ranges(
    request_start: date,
    request_end: date,
    coverage_start: date | None,
    coverage_end: date | None,
) -> list[tuple[date, date]]:
    if coverage_start is None or coverage_end is None:
        return [(request_start, request_end)]

    ranges: list[tuple[date, date]] = []
    if request_start < coverage_start:
        ranges.append((request_start, coverage_start - timedelta(days=1)))
    if request_end > coverage_end:
        ranges.append((coverage_end + timedelta(days=1), request_end))
    return [(start, end) for start, end in ranges if start <= end]


def merge_ranges(ranges: list[tuple[date, date]]) -> list[tuple[date, date]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + timedelta(days=1):
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys = [key for key in DEDUPE_KEYS if key in df.columns]
    if not keys:
        return df.drop_duplicates()
    return df.drop_duplicates(subset=keys, keep="last")


def filter_date_range(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    if df.empty or "game_date" not in df.columns:
        return df.copy()
    dates = pd.to_datetime(df["game_date"], errors="coerce")
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    return df.loc[mask].copy()


def normalize_player_name_lookup(ids: pd.Series) -> dict[int, str]:
    player_ids = (
        pd.to_numeric(ids, errors="coerce")
        .dropna()
        .astype(int)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    if not player_ids:
        return {}

    try:
        lookup = pyb.playerid_reverse_lookup(player_ids, key_type="mlbam")
    except Exception as exc:  # pybaseball lookup occasionally fails independently.
        print(f"[names] reverse lookup failed: {exc}")
        return {}

    if lookup.empty or "key_mlbam" not in lookup.columns:
        return {}

    first_col = "name_first" if "name_first" in lookup.columns else None
    last_col = "name_last" if "name_last" in lookup.columns else None
    if first_col is None or last_col is None:
        return {}

    names: dict[int, str] = {}
    for row in lookup.itertuples(index=False):
        player_id = getattr(row, "key_mlbam")
        first = getattr(row, first_col) or ""
        last = getattr(row, last_col) or ""
        full_name = f"{first} {last}".strip()
        if pd.notna(player_id) and full_name:
            names[int(player_id)] = full_name
    return names


def add_player_names(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    frame = df.copy()
    if "player_name" in frame.columns:
        frame["pitcher_name"] = frame["player_name"]
    elif "pitcher" in frame.columns:
        pitcher_names = normalize_player_name_lookup(frame["pitcher"])
        frame["pitcher_name"] = (
            pd.to_numeric(frame["pitcher"], errors="coerce")
            .map(lambda value: pitcher_names.get(int(value), None) if pd.notna(value) else None)
        )

    if "batter" in frame.columns:
        batter_names = normalize_player_name_lookup(frame["batter"])
        frame["batter_name"] = (
            pd.to_numeric(frame["batter"], errors="coerce")
            .map(lambda value: batter_names.get(int(value), None) if pd.notna(value) else None)
        )

    return frame


def add_game_appearance_ids(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    frame = df.copy()
    for col in ("game_pk", "pitcher", "batter", "inning", "at_bat_number"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("Int64")

    def make_id(columns: list[str]) -> pd.Series:
        present = [col for col in columns if col in frame.columns]
        if len(present) != len(columns):
            return pd.Series(pd.NA, index=frame.index, dtype="string")
        return frame[present].astype("string").agg("_".join, axis=1)

    frame["pitcher_game_id"] = make_id(["game_pk", "pitcher"])
    frame["batter_game_id"] = make_id(["game_pk", "batter"])
    frame["pitcher_inning_id"] = make_id(["game_pk", "pitcher", "inning"])
    frame["batter_plate_appearance_id"] = make_id(
        ["game_pk", "batter", "at_bat_number"]
    )

    if {"game_pk", "pitcher", "inning"}.issubset(frame.columns):
        innings = (
            frame.dropna(subset=["game_pk", "pitcher", "inning"])
            .groupby(["game_pk", "pitcher"])["inning"]
            .agg(lambda values: ",".join(str(int(v)) for v in sorted(set(values))))
            .rename("pitcher_game_innings")
            .reset_index()
        )
        frame = frame.merge(innings, on=["game_pk", "pitcher"], how="left")

    if {"game_pk", "batter", "inning"}.issubset(frame.columns):
        innings = (
            frame.dropna(subset=["game_pk", "batter", "inning"])
            .groupby(["game_pk", "batter"])["inning"]
            .agg(lambda values: ",".join(str(int(v)) for v in sorted(set(values))))
            .rename("batter_game_innings")
            .reset_index()
        )
        frame = frame.merge(innings, on=["game_pk", "batter"], how="left")

    return frame


def enrich_statcast(df: pd.DataFrame) -> pd.DataFrame:
    frame = add_player_names(df)
    frame = add_game_appearance_ids(frame)
    if "game_date" in frame.columns:
        frame["game_date"] = pd.to_datetime(frame["game_date"], errors="coerce")
    return frame


def role_frame(df: pd.DataFrame, role: Role) -> pd.DataFrame:
    if df.empty or role not in df.columns:
        return df.iloc[0:0].copy()
    return df.loc[df[role].notna()].copy()


def _player_vocab(df: pd.DataFrame, column: str) -> list[int]:
    if df.empty or column not in df.columns:
        return []
    return (
        pd.to_numeric(df[column], errors="coerce")
        .dropna()
        .astype(int)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )


def add_one_hot_indices(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Store stable one-hot slots and reserved widths without dense parquet columns."""
    frame = df.copy()
    pitcher_ids = _player_vocab(frame, "pitcher")
    batter_ids = _player_vocab(frame, "batter")
    pitcher_map = {player_id: idx for idx, player_id in enumerate(pitcher_ids)}
    batter_map = {player_id: idx for idx, player_id in enumerate(batter_ids)}

    if "pitcher" in frame.columns:
        frame["pitcher_one_hot_index"] = (
            pd.to_numeric(frame["pitcher"], errors="coerce")
            .map(lambda value: pitcher_map.get(int(value), -1) if pd.notna(value) else -1)
            .astype("int32")
        )
        frame["pitcher_one_hot_width"] = len(pitcher_ids) + RESERVED_PLAYER_SLOTS

    if "batter" in frame.columns:
        frame["batter_one_hot_index"] = (
            pd.to_numeric(frame["batter"], errors="coerce")
            .map(lambda value: batter_map.get(int(value), -1) if pd.notna(value) else -1)
            .astype("int32")
        )
        frame["batter_one_hot_width"] = len(batter_ids) + RESERVED_PLAYER_SLOTS

    metadata = {
        "reserved_player_slots": RESERVED_PLAYER_SLOTS,
        "pitcher_one_hot_width": len(pitcher_ids) + RESERVED_PLAYER_SLOTS,
        "batter_one_hot_width": len(batter_ids) + RESERVED_PLAYER_SLOTS,
        "pitcher_vocab_size": len(pitcher_ids),
        "batter_vocab_size": len(batter_ids),
    }
    return frame, metadata


def write_meta(path: Path, df: pd.DataFrame, extra: dict[str, Any] | None = None) -> None:
    start, end = coverage_from_frame(df)
    metadata: dict[str, Any] = {
        "path": str(path),
        "row_count": int(len(df)),
        "coverage_start": date_str(start) if start else None,
        "coverage_end": date_str(end) if end else None,
        "last_updated": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        metadata.update(extra)
    with open(meta_path(path), "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def save_master(path: Path, local: pd.DataFrame, fetched: pd.DataFrame) -> pd.DataFrame:
    if fetched.empty:
        merged = local
    elif local.empty:
        merged = fetched
    else:
        merged = pd.concat([local, fetched], ignore_index=True)
    merged = dedupe(merged)
    if "game_date" in merged.columns:
        merged["game_date"] = pd.to_datetime(merged["game_date"], errors="coerce")
        merged = merged.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"])
    merged, one_hot_meta = add_one_hot_indices(merged)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(path, index=False)
    write_meta(path, merged, one_hot_meta)
    return merged


def fetch_missing_statcast(ranges: list[tuple[date, date]]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for start, end in ranges:
        print(f"[fetch] pybaseball.statcast {date_str(start)} -> {date_str(end)}")
        remote = pyb.statcast(date_str(start), date_str(end), verbose=True)
        if not remote.empty:
            frames.append(remote)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_baseball_data(
    start_dt: str | date,
    end_dt: str | date,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    force_refresh: bool = False,
) -> dict[Role, pd.DataFrame]:
    start = parse_date(start_dt)
    end = parse_date(end_dt)
    if start > end:
        raise ValueError(f"start date {start} must be <= end date {end}")

    pyb.cache.enable()

    paths = {
        "pitcher": role_path("pitcher", cache_root),
        "batter": role_path("batter", cache_root),
    }
    local = {
        role: pd.DataFrame() if force_refresh else load_parquet(path)
        for role, path in paths.items()
    }

    needed: list[tuple[date, date]] = []
    for role, frame in local.items():
        coverage_start, coverage_end = coverage_from_frame(frame)
        gaps = missing_ranges(start, end, coverage_start, coverage_end)
        if gaps:
            gap_text = ", ".join(f"{date_str(a)} -> {date_str(b)}" for a, b in gaps)
            print(f"[cache] {role} missing: {gap_text}")
        else:
            print(f"[cache] {role} covered: {coverage_start} -> {coverage_end}")
        needed.extend(gaps)

    fetch_ranges = merge_ranges(needed)
    fetched = enrich_statcast(fetch_missing_statcast(fetch_ranges))

    result: dict[Role, pd.DataFrame] = {}
    for role, path in paths.items():
        updated = save_master(path, local[role], role_frame(fetched, role))
        result[role] = filter_date_range(updated, start, end)
        print(f"[write] {path} rows={len(updated):,}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch incremental Statcast pitching and hitting master parquets."
    )
    parser.add_argument("--start-dt", required=True, help="YYYY-MM-DD start date")
    parser.add_argument("--end-dt", required=True, help="YYYY-MM-DD end date")
    parser.add_argument(
        "--cache-root",
        default=str(DEFAULT_CACHE_ROOT),
        help="Directory that will contain pitchers/ and batters/ cache folders.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore existing parquet files and download the full requested range.",
    )
    args = parser.parse_args()

    frames = fetch_baseball_data(
        start_dt=args.start_dt,
        end_dt=args.end_dt,
        cache_root=Path(args.cache_root),
        force_refresh=args.force_refresh,
    )
    print(
        "[done] requested-window rows: "
        f"pitcher={len(frames['pitcher']):,}, batter={len(frames['batter']):,}"
    )


if __name__ == "__main__":
    main()
