"""Train pitcher and batter LSTM models from cached Statcast parquet files.

Performance notes
-----------------
Parquet is loaded once up front.  The training bottleneck is feature
construction inside build_samples(), not disk I/O.  FrameIndex pre-computes
player/game lookups and matchup history so per-pitch work avoids full-frame
scans.  Static player stats are memoized across batches.

tqdm progress bars are shown at three levels:
  * outer epoch bar   -- overall training progress
  * game-batch bar    -- batches processed inside each epoch
  * pitch-batch bar   -- gradient steps inside each game batch (disabled by
                        default to avoid flooding; enable with --verbose)

One-hot player encodings have been removed. The pitcher_static and
batter_static vectors now contain only the 11 + 11 career/season stat
features (22 floats each), which dramatically reduces the LSTM input
width and parameter count.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from baseball_data_loader import BaseballTrainingDataLoader
from baseball_models import BatterLSTM, PitcherLSTM
from classs_test import (
    BATTER_SEQUENCE_NAMES,
    BATTER_STATIC_NAMES,
    CURRENT_PITCH_NAMES,
    GAME_STATE_NAMES,
    PITCH_SEQUENCE_NAMES,
    PITCHER_STATIC_NAMES,
    batter_static,
    pitch_type_maps,
    pitcher_static,
    safe_num,
)


SEQUENCE_LEN = 8
STATCAST_FIRST_DATE = date(2015, 4, 5)


class _ArrayRow:
    """Lightweight row view over column arrays -- avoids pandas per-row overhead."""

    __slots__ = ("_arrays", "_i")

    def __init__(self, arrays: dict[str, np.ndarray], i: int) -> None:
        self._arrays = arrays
        self._i = i

    def __getattr__(self, name: str) -> Any:
        try:
            return self._arrays[name][self._i]
        except KeyError as exc:
            raise AttributeError(name) from exc


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    device: str = "cpu"
    epochs: int = 1000
    games_per_batch: int = 256
    pitch_batch_size: int = 256
    learning_rate: float = 5e-4
    l2_weight: float = 1.0
    validation_fraction: float = 0.2
    output_dir: Path = Path("artifacts") / "players"
    max_pitch_rows_per_game_batch: int = 4096
    skip_freshness_check: bool = False
    history_start: date = STATCAST_FIRST_DATE
    verbose: bool = False
    prebuild_game_context: bool = True
    log_timings: bool = True


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

def log_timing(label: str, started: float) -> float:
    elapsed = time.perf_counter() - started
    print(f"[timing] {label}: {elapsed:.2f}s", flush=True)
    return elapsed


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def print_model_summary(
    pitcher_model: PitcherLSTM,
    batter_model: BatterLSTM,
    pitcher_static_dim: int,
    batter_static_dim: int,
    num_pitch_types: int,
    num_events: int,
) -> None:
    p_ctx = pitcher_static_dim + batter_static_dim + len(GAME_STATE_NAMES)
    p_lstm_in = p_ctx + len(PITCH_SEQUENCE_NAMES)
    b_ctx = pitcher_static_dim + batter_static_dim + len(GAME_STATE_NAMES) + len(CURRENT_PITCH_NAMES)
    b_lstm_in = b_ctx + len(BATTER_SEQUENCE_NAMES)
    hidden = pitcher_model.pitch_lstm.hidden_size
    p_lstm_params = sum(p.numel() for p in pitcher_model.pitch_lstm.parameters())
    b_lstm_params = sum(p.numel() for p in batter_model.batter_lstm.parameters())
    p_head_params = count_params(pitcher_model) - p_lstm_params
    b_head_params = count_params(batter_model) - b_lstm_params

    print(
        f"[model] pitcher_static_dim={pitcher_static_dim}  "
        f"batter_static_dim={batter_static_dim}  "
        f"(career+season stats only, no one-hot)",
        flush=True,
    )
    print(
        f"[model] PitcherLSTM: hidden={hidden} layers={pitcher_model.pitch_lstm.num_layers}  "
        f"lstm_input={p_lstm_in}  lstm_params={p_lstm_params:,}  head_params={p_head_params:,}  "
        f"total={count_params(pitcher_model):,}",
        flush=True,
    )
    print(
        f"[model] BatterLSTM:  hidden={hidden} layers={batter_model.batter_lstm.num_layers}  "
        f"lstm_input={b_lstm_in}  lstm_params={b_lstm_params:,}  head_params={b_head_params:,}  "
        f"total={count_params(batter_model):,}",
        flush=True,
    )
    print(
        f"[model] Output heads -- pitch_types={num_pitch_types} zones=14 events={num_events}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Data-freshness helpers
# ---------------------------------------------------------------------------

def _parquet_coverage_end(path: Path) -> date | None:
    if not path.exists():
        return None
    try:
        import pyarrow.parquet as pq
        if "game_date" not in set(pq.read_schema(path).names):
            return None
        frame = pd.read_parquet(path, columns=["game_date"])
        dates = pd.to_datetime(frame["game_date"], errors="coerce").dropna()
        return dates.max().date() if not dates.empty else None
    except Exception as exc:
        print(f"[freshness] Could not read {path}: {exc}")
        return None


def ensure_data_current(config: TrainingConfig, cache_root: Path = Path("data") / "cache") -> None:
    if config.skip_freshness_check:
        print("[freshness] Skipping freshness check.")
        return

    target_end = date.today() - timedelta(days=1)
    pitcher_end = _parquet_coverage_end(cache_root / "pitchers" / "pitcher.parquet")
    batter_end  = _parquet_coverage_end(cache_root / "batters"  / "batter.parquet")

    if pitcher_end is None and batter_end is None:
        fetch_start = config.history_start
        print(f"[freshness] No cache found -- fetching {fetch_start} -> {target_end}.")
    else:
        covered = min(pitcher_end or target_end, batter_end or target_end)
        if covered >= target_end:
            print(f"[freshness] Data is current through {covered}. No fetch needed.")
            return
        fetch_start = covered + timedelta(days=1)
        print(f"[freshness] Parquet covered through {covered} -- fetching {fetch_start} -> {target_end}.")

    if fetch_start > target_end:
        print("[freshness] Nothing to fetch.")
        return

    try:
        from fetch_baseball_data import fetch_baseball_data  # type: ignore
    except ImportError as exc:
        raise ImportError("fetch_baseball_data.py not on PYTHONPATH.") from exc

    fetch_baseball_data(start_dt=fetch_start, end_dt=target_end, cache_root=cache_root, force_refresh=False)
    print(f"[freshness] Fetch complete -- data now current through {target_end}.")


# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------

def label_maps(frame: pd.DataFrame) -> tuple[dict[str, int], list[str], dict[str, int], list[str]]:
    pitch_type_to_idx, pitch_labels = pitch_type_maps(frame)
    event_labels = sorted(frame["events"].fillna("no_event").astype(str).unique().tolist())
    event_to_idx = {lbl: i for i, lbl in enumerate(event_labels)}
    return pitch_type_to_idx, pitch_labels, event_to_idx, event_labels


# ---------------------------------------------------------------------------
# Frame index  (built ONCE per training run)
# ---------------------------------------------------------------------------

class FrameIndex:
    def __init__(self, frame: pd.DataFrame, *, log_timings: bool = True) -> None:
        print("[index] Building frame index ...", flush=True)
        t_total = time.perf_counter()
        self.frame = frame
        self._empty = frame.iloc[0:0]

        t0 = time.perf_counter()
        self.dates: pd.Series = pd.to_datetime(frame["game_date"], errors="coerce")
        if log_timings:
            log_timing("index.parse_dates", t0)

        self.by_pitcher: dict[Any, pd.DataFrame] = {}
        self.by_batter:  dict[Any, pd.DataFrame] = {}
        self._pitcher_dates: dict[Any, np.ndarray] = {}
        self._batter_dates:  dict[Any, np.ndarray] = {}

        t0 = time.perf_counter()
        for pid, grp in frame.groupby("pitcher", sort=False):
            sorted_grp = grp.sort_values("game_date")
            self.by_pitcher[pid] = sorted_grp
            self._pitcher_dates[pid] = pd.to_datetime(
                sorted_grp["game_date"], errors="coerce"
            ).to_numpy(dtype="datetime64[ns]")
        if log_timings:
            log_timing(f"index.by_pitcher ({len(self.by_pitcher)} players)", t0)

        t0 = time.perf_counter()
        for bid, grp in frame.groupby("batter", sort=False):
            sorted_grp = grp.sort_values("game_date")
            self.by_batter[bid] = sorted_grp
            self._batter_dates[bid] = pd.to_datetime(
                sorted_grp["game_date"], errors="coerce"
            ).to_numpy(dtype="datetime64[ns]")
        if log_timings:
            log_timing(f"index.by_batter ({len(self.by_batter)} players)", t0)

        t0 = time.perf_counter()
        self.by_game: dict[Any, pd.DataFrame] = {}
        for gid, grp in frame.groupby("game_pk", sort=False):
            self.by_game[gid] = grp.sort_index()
        if log_timings:
            log_timing(f"index.by_game ({len(self.by_game)} games)", t0)

        t0 = time.perf_counter()
        self._matchup_history = self._build_matchup_history(frame)
        if log_timings:
            log_timing("index.matchup_history", t0)

        self._pa_foul_lookup: dict[Any, dict[tuple[int, int], int]] = {}
        self._game_seq_by_index: dict[Any, dict[Any, tuple[np.ndarray, np.ndarray]]] = {}
        self._game_context_ready: set[Any] = set()
        self._static_cache: dict[tuple, np.ndarray] = {}

        print(f"[index] Done -- {len(self.by_pitcher)} pitchers, "
              f"{len(self.by_batter)} batters, {len(self.by_game)} games.", flush=True)
        if log_timings:
            log_timing("index.total", t_total)

    @staticmethod
    def _build_matchup_history(frame: pd.DataFrame) -> dict[tuple[str, str], list[tuple]]:
        needed = {"home_team", "away_team", "home_score", "away_score", "game_date", "game_pk"}
        if not needed.issubset(frame.columns):
            return {}
        finals = (
            frame.sort_index()
            .groupby("game_pk", sort=False)
            .tail(1)
            .sort_values("game_date")
        )
        history: dict[tuple[str, str], list[tuple]] = defaultdict(list)
        for row in finals.itertuples(index=False):
            home_team = getattr(row, "home_team", None)
            away_team = getattr(row, "away_team", None)
            game_date = getattr(row, "game_date", None)
            if pd.isna(home_team) or pd.isna(away_team) or pd.isna(game_date):
                continue
            key = tuple(sorted((str(home_team), str(away_team))))
            history[key].append((
                pd.Timestamp(game_date).value,
                str(home_team),
                str(away_team),
                safe_num(getattr(row, "home_score", 0)),
                safe_num(getattr(row, "away_score", 0)),
            ))
        return history

    def _ensure_pa_foul_lookup(self, game_pk: Any) -> None:
        if game_pk in self._pa_foul_lookup:
            return
        game = self.by_game.get(game_pk)
        lookup: dict[tuple[int, int], int] = {}
        if game is None or game.empty:
            self._pa_foul_lookup[game_pk] = lookup
            return
        if "at_bat_number" not in game.columns or "pitch_number" not in game.columns:
            self._pa_foul_lookup[game_pk] = lookup
            return
        for ab_num, grp in game.groupby("at_bat_number", sort=False):
            grp = grp.sort_values("pitch_number")
            ab_key = int(safe_num(ab_num))
            pitch_nums = pd.to_numeric(grp["pitch_number"], errors="coerce").fillna(0).astype(int).to_numpy()
            descriptions = grp.get("description", pd.Series("", index=grp.index)).fillna("").astype(str)
            is_foul = descriptions.str.contains("foul", case=False, regex=False).to_numpy(dtype=bool)
            fouls_before = np.concatenate([[0], np.cumsum(is_foul, dtype=np.int32)[:-1]])
            for pitch_num, foul_count in zip(pitch_nums, fouls_before):
                lookup[(ab_key, int(pitch_num))] = int(foul_count)
        self._pa_foul_lookup[game_pk] = lookup

    def _ensure_game_sequences(self, game_pk: Any, pitch_type_to_idx: dict[str, int]) -> None:
        if game_pk in self._game_seq_by_index:
            return
        game = self.by_game.get(game_pk)
        seq_cache: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
        if game is None or game.empty:
            self._game_seq_by_index[game_pk] = seq_cache
            return
        seq_cols = set(PITCH_SEQUENCE_NAMES + BATTER_SEQUENCE_NAMES + ["pitch_type"])
        arrays = {
            col: game[col].to_numpy()
            for col in game.columns
            if col in seq_cols or col in {"pitcher", "batter"}
        }
        pitcher_priors: dict[Any, deque] = defaultdict(lambda: deque(maxlen=SEQUENCE_LEN))
        batter_priors:  dict[Any, deque] = defaultdict(lambda: deque(maxlen=SEQUENCE_LEN))
        for i, row_idx in enumerate(game.index.to_numpy()):
            row = _ArrayRow(arrays, i)
            pitcher_id = arrays["pitcher"][i]
            batter_id  = arrays["batter"][i]
            seq_cache[row_idx] = (
                sequence_from_pitch_rows(pitcher_priors[pitcher_id], PITCH_SEQUENCE_NAMES, pitch_type_to_idx),
                sequence_from_pitch_rows(batter_priors[batter_id],  BATTER_SEQUENCE_NAMES, pitch_type_to_idx),
            )
            pitcher_priors[pitcher_id].append(row)
            batter_priors[batter_id].append(row)
        self._game_seq_by_index[game_pk] = seq_cache

    def warm_games(
        self,
        game_pks: list[Any],
        pitch_type_to_idx: dict[str, int],
        *,
        log_timings: bool = False,
        label: str = "warm_games",
    ) -> None:
        t0 = time.perf_counter()
        new_games = 0
        for game_pk in game_pks:
            if game_pk in self._game_context_ready:
                continue
            self._ensure_pa_foul_lookup(game_pk)
            self._ensure_game_sequences(game_pk, pitch_type_to_idx)
            self._game_context_ready.add(game_pk)
            new_games += 1
        if log_timings and new_games:
            log_timing(f"{label} ({new_games} new / {len(game_pks)} requested)", t0)

    def _slice_before(self, df: pd.DataFrame, dates: np.ndarray, cutoff: Any) -> pd.DataFrame:
        if df is None or df.empty:
            return self._empty
        end = int(np.searchsorted(dates, pd.Timestamp(cutoff).to_datetime64(), side="left"))
        return df.iloc[:end] if end else self._empty

    def pitcher_before(self, pid: Any, cutoff: Any) -> pd.DataFrame:
        return self._slice_before(
            self.by_pitcher.get(pid),
            self._pitcher_dates.get(pid, np.array([], dtype="datetime64[ns]")),
            cutoff,
        )

    def batter_before(self, bid: Any, cutoff: Any) -> pd.DataFrame:
        return self._slice_before(
            self.by_batter.get(bid),
            self._batter_dates.get(bid, np.array([], dtype="datetime64[ns]")),
            cutoff,
        )

    def season_slice(self, history: pd.DataFrame, dates: np.ndarray, season_start: Any) -> pd.DataFrame:
        if history.empty:
            return self._empty
        start = int(np.searchsorted(dates, pd.Timestamp(season_start).to_datetime64(), side="left"))
        return history.iloc[start:] if start < len(history) else self._empty

    def game_rows(self, game_pk: Any) -> pd.DataFrame:
        return self.by_game.get(game_pk, self._empty)

    def series_standing(self, row: Any) -> tuple[float, float]:
        home_team = row.home_team if hasattr(row, "home_team") else row.get("home_team")
        away_team = row.away_team if hasattr(row, "away_team") else row.get("away_team")
        game_date = row.game_date if hasattr(row, "game_date") else row.get("game_date")
        if pd.isna(home_team) or pd.isna(away_team) or pd.isna(game_date):
            return 0.0, 0.0
        key = tuple(sorted((str(home_team), str(away_team))))
        history = self._matchup_history.get(key)
        if not history:
            return 0.0, 0.0
        cutoff = pd.Timestamp(game_date).value
        lower  = cutoff - int(pd.Timedelta(days=10).value)
        home_wins = away_wins = 0.0
        for ts, g_home, g_away, home_score, away_score in history:
            if ts < lower or ts >= cutoff:
                continue
            if home_score == away_score:
                continue
            winner = g_home if home_score > away_score else g_away
            if winner == str(home_team):
                home_wins += 1.0
            elif winner == str(away_team):
                away_wins += 1.0
        return home_wins, away_wins

    def cached_pitcher_static(self, pid: Any, cutoff: Any, season_start: Any) -> np.ndarray:
        cutoff_key = pd.Timestamp(cutoff).value
        season_key = pd.Timestamp(season_start).value
        cache_key = ("pitcher", pid, cutoff_key, season_key)
        cached = self._static_cache.get(cache_key)
        if cached is not None:
            return cached
        career = self.pitcher_before(pid, cutoff)
        dates  = self._pitcher_dates.get(pid, np.array([], dtype="datetime64[ns]"))
        season = self.season_slice(career, dates[:len(career)], season_start)
        # Stats only — no one-hot
        stats = np.concatenate([pitcher_static(career), pitcher_static(season)])
        self._static_cache[cache_key] = stats
        return stats

    def cached_batter_static(self, bid: Any, cutoff: Any, season_start: Any) -> np.ndarray:
        cutoff_key = pd.Timestamp(cutoff).value
        season_key = pd.Timestamp(season_start).value
        cache_key = ("batter", bid, cutoff_key, season_key)
        cached = self._static_cache.get(cache_key)
        if cached is not None:
            return cached
        career = self.batter_before(bid, cutoff)
        dates  = self._batter_dates.get(bid, np.array([], dtype="datetime64[ns]"))
        season = self.season_slice(career, dates[:len(career)], season_start)
        # Stats only — no one-hot
        stats = np.concatenate([batter_static(career), batter_static(season)])
        self._static_cache[cache_key] = stats
        return stats


# ---------------------------------------------------------------------------
# Sample construction
# ---------------------------------------------------------------------------

def sequence_from_pitch_rows(
    pitch_rows: deque | list,
    columns: list[str],
    pitch_type_to_idx: dict[str, int],
    length: int = SEQUENCE_LEN,
) -> np.ndarray:
    values = np.zeros((length, len(columns)), dtype=np.float32)
    if not pitch_rows:
        return values
    tail   = list(pitch_rows)[-length:]
    offset = length - len(tail)
    for row_idx, row in enumerate(tail, start=offset):
        for col_idx, col in enumerate(columns):
            if col == "pitch_type_code":
                values[row_idx, col_idx] = float(
                    pitch_type_to_idx.get(str(getattr(row, "pitch_type", "")), 0)
                )
            else:
                values[row_idx, col_idx] = safe_num(getattr(row, col, 0))
    return values


def row_vector_fast(row: Any, columns: list[str], pitch_type_to_idx: dict[str, int]) -> np.ndarray:
    values = []
    for col in columns:
        if col == "pitch_type_code":
            values.append(float(pitch_type_to_idx.get(str(getattr(row, "pitch_type", "")), 0)))
        else:
            values.append(safe_num(getattr(row, col, 0)))
    return np.array(values, dtype=np.float32)


def game_state_fast(index: FrameIndex, row: Any) -> np.ndarray:
    game_pk   = row.game_pk   if hasattr(row, "game_pk")   else row.get("game_pk")
    ab_num    = int(safe_num(row.at_bat_number  if hasattr(row, "at_bat_number")  else row.get("at_bat_number")))
    pitch_num = int(safe_num(row.pitch_number   if hasattr(row, "pitch_number")   else row.get("pitch_number")))
    fouls     = index._pa_foul_lookup.get(game_pk, {}).get((ab_num, pitch_num), 0)
    home_wins, away_wins = index.series_standing(row)
    inning_topbot = row.inning_topbot if hasattr(row, "inning_topbot") else row.get("inning_topbot")
    return np.array([
        safe_num(row.balls         if hasattr(row, "balls")         else row.get("balls")),
        safe_num(row.strikes       if hasattr(row, "strikes")       else row.get("strikes")),
        float(fouls),
        safe_num(row.outs_when_up  if hasattr(row, "outs_when_up")  else row.get("outs_when_up")),
        safe_num(row.inning        if hasattr(row, "inning")        else row.get("inning")),
        1.0 if str(inning_topbot or "").lower() == "top" else 0.0,
        safe_num(row.home_score    if hasattr(row, "home_score")    else row.get("home_score")),
        safe_num(row.away_score    if hasattr(row, "away_score")    else row.get("away_score")),
        safe_num(row.bat_score     if hasattr(row, "bat_score")     else row.get("bat_score")),
        safe_num(row.fld_score     if hasattr(row, "fld_score")     else row.get("fld_score")),
        safe_num(row.pitch_number  if hasattr(row, "pitch_number")  else row.get("pitch_number")),
        home_wins,
        away_wins,
    ], dtype=np.float32)


def build_samples(
    game_batch: pd.DataFrame,
    pitch_type_to_idx: dict[str, int],
    event_to_idx: dict[str, int],
    max_rows: int,
    index: FrameIndex,
    *,
    log_timings: bool = False,
) -> dict[str, torch.Tensor]:
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    rows = game_batch.dropna(subset=["pitch_type"])
    if len(rows) > max_rows:
        rows = rows.sample(n=max_rows, random_state=0).sort_index()
    if rows.empty:
        raise ValueError("No pitch rows in this game batch.")
    if log_timings:
        log_timing(f"build_samples.select_rows ({len(rows)} pitches)", t0)

    index.warm_games(
        rows["game_pk"].drop_duplicates().tolist(),
        pitch_type_to_idx,
        log_timings=log_timings,
        label="build_samples.warm_games",
    )

    pitcher_static_values, batter_static_values = [], []
    game_state_values, pitch_sequence_values, batter_sequence_values = [], [], []
    current_pitch_values = []
    pitch_type_targets, zone_targets, pitcher_cont_targets = [], [], []
    batter_event_targets, batter_cont_targets = [], []

    t0 = time.perf_counter()
    for row in rows.itertuples():
        row_idx    = row.Index
        game_date  = row.game_date
        pitcher_id = row.pitcher
        batter_id  = row.batter
        game_pk    = row.game_pk
        season_start = pd.Timestamp(year=int(pd.Timestamp(game_date).year), month=1, day=1)

        # Stats only -- no one-hot vectors prepended
        p_stats = index.cached_pitcher_static(pitcher_id, game_date, season_start)
        b_stats = index.cached_batter_static(batter_id,  game_date, season_start)
        pitcher_static_values.append(p_stats)
        batter_static_values.append(b_stats)

        pitch_seq, batter_seq = index._game_seq_by_index[game_pk][row_idx]
        game_state_values.append(game_state_fast(index, row))
        pitch_sequence_values.append(pitch_seq)
        batter_sequence_values.append(batter_seq)
        current_pitch_values.append(row_vector_fast(row, CURRENT_PITCH_NAMES, pitch_type_to_idx))

        pitch_type_targets.append(pitch_type_to_idx[str(row.pitch_type)])
        zone_targets.append(max(0, min(13, int(safe_num(getattr(row, "zone", 0))) - 1)))
        pitcher_cont_targets.append([safe_num(getattr(row, name, 0)) for name in PitcherLSTM.continuous_outputs])
        event = row.events if pd.notna(getattr(row, "events", None)) else "no_event"
        batter_event_targets.append(event_to_idx[str(event)])
        batter_cont_targets.append([safe_num(getattr(row, name, 0)) for name in BatterLSTM.continuous_outputs])

    if log_timings:
        log_timing(
            f"build_samples.feature_loop ({len(rows)} pitches, static_cache={len(index._static_cache):,})",
            t0,
        )

    t0 = time.perf_counter()
    out = {
        "pitcher_static":  torch.tensor(np.asarray(pitcher_static_values), dtype=torch.float32),
        "batter_static":   torch.tensor(np.asarray(batter_static_values),  dtype=torch.float32),
        "game_state":      torch.tensor(np.asarray(game_state_values),     dtype=torch.float32),
        "pitch_sequence":  torch.tensor(np.asarray(pitch_sequence_values), dtype=torch.float32),
        "batter_sequence": torch.tensor(np.asarray(batter_sequence_values),dtype=torch.float32),
        "current_pitch":   torch.tensor(np.asarray(current_pitch_values),  dtype=torch.float32),
        "pitch_type":      torch.tensor(pitch_type_targets,                dtype=torch.long),
        "zone":            torch.tensor(zone_targets,                      dtype=torch.long),
        "pitcher_cont":    torch.tensor(np.asarray(pitcher_cont_targets),  dtype=torch.float32),
        "batter_event":    torch.tensor(batter_event_targets,              dtype=torch.long),
        "batter_cont":     torch.tensor(np.asarray(batter_cont_targets),   dtype=torch.float32),
    }
    if log_timings:
        log_timing("build_samples.tensor_pack", t0)
        log_timing("build_samples.total", t_total)
    return out


# ---------------------------------------------------------------------------
# Mini-batch helpers
# ---------------------------------------------------------------------------

def batches(samples: dict[str, torch.Tensor], batch_size: int, device: torch.device):
    n = samples["pitch_type"].shape[0]
    order = torch.randperm(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield {k: v[idx].to(device) for k, v in samples.items()}


def loss_for_batch(
    pitcher_model: PitcherLSTM,
    batter_model: BatterLSTM,
    batch: dict[str, torch.Tensor],
    mle_loss: nn.Module,
    l2_loss: nn.Module,
    l2_weight: float,
) -> torch.Tensor:
    p = pitcher_model(batch["pitcher_static"], batch["batter_static"], batch["game_state"], batch["pitch_sequence"])
    b = batter_model( batch["pitcher_static"], batch["batter_static"], batch["game_state"], batch["current_pitch"], batch["batter_sequence"])
    return (
        mle_loss(p.pitch_type_logits, batch["pitch_type"])
        + mle_loss(p.zone_logits,     batch["zone"])
        + mle_loss(b.event_logits,    batch["batter_event"])
        + l2_weight * l2_loss(p.continuous, batch["pitcher_cont"])
        + l2_weight * l2_loss(b.continuous, batch["batter_cont"])
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    frame: pd.DataFrame,
    game_ids: list[int],
    loader: BaseballTrainingDataLoader,
    pitcher_model: PitcherLSTM,
    batter_model: BatterLSTM,
    pitch_type_to_idx: dict[str, int],
    event_to_idx: dict[str, int],
    config: TrainingConfig,
    device: torch.device,
    index: FrameIndex,
) -> float:
    pitcher_model.eval()
    batter_model.eval()
    mle_loss = nn.CrossEntropyLoss()
    l2_loss  = nn.MSELoss()
    losses: list[float] = []

    with torch.no_grad():
        for game_batch in loader.iter_game_batches(frame, game_ids,
                                                   games_per_batch=config.games_per_batch,
                                                   shuffle=False):
            try:
                samples = build_samples(game_batch, pitch_type_to_idx,
                                        event_to_idx, config.max_pitch_rows_per_game_batch, index)
            except ValueError:
                continue
            for batch in batches(samples, config.pitch_batch_size, device):
                losses.append(float(loss_for_batch(pitcher_model, batter_model, batch,
                                                   mle_loss, l2_loss, config.l2_weight).item()))

    return float(np.mean(losses)) if losses else float("inf")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(config: TrainingConfig) -> dict[str, list[float]]:
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    cache_root = Path("data") / "cache"
    t0 = time.perf_counter()
    ensure_data_current(config, cache_root=cache_root)
    if config.log_timings:
        log_timing("freshness_check", t0)

    loader = BaseballTrainingDataLoader(
        device=config.device,
        num_games=config.games_per_batch,
        source="pitcher",
        batch_size=config.games_per_batch,
        shuffle=True,
    )
    t0 = time.perf_counter()
    frame = loader.load_training_frame()
    if config.log_timings:
        log_timing("load_parquet", t0)

    t0 = time.perf_counter()
    train_games, val_games = loader.split_games(frame, config.validation_fraction)
    if config.log_timings:
        log_timing("split_games", t0)

    t0 = time.perf_counter()
    pitch_type_to_idx, pitch_labels, event_to_idx, event_labels = label_maps(frame)
    if config.log_timings:
        log_timing("label_maps", t0)

    print(f"[train] rows={len(frame):,}  train_games={len(train_games)}  val_games={len(val_games)}")

    index = FrameIndex(frame, log_timings=config.log_timings)

    if config.prebuild_game_context:
        t0 = time.perf_counter()
        index.warm_games(
            train_games + val_games,
            pitch_type_to_idx,
            log_timings=config.log_timings,
            label="prebuild_game_context",
        )
        if config.log_timings:
            print(f"[timing] prebuild_game_context.ready_games={len(index._game_context_ready):,}", flush=True)

    t0 = time.perf_counter()
    first_samples = build_samples(
        frame[frame["game_pk"].isin(train_games[:1])],
        pitch_type_to_idx, event_to_idx, max_rows=64, index=index,
        log_timings=config.log_timings,
    )
    if config.log_timings:
        log_timing("probe_first_samples", t0)

    pitcher_static_dim = first_samples["pitcher_static"].shape[1]
    batter_static_dim  = first_samples["batter_static"].shape[1]

    t0 = time.perf_counter()
    pitcher_model = PitcherLSTM(
        pitcher_static_dim=pitcher_static_dim,
        batter_static_dim=batter_static_dim,
        game_state_dim=len(GAME_STATE_NAMES),
        pitch_sequence_dim=len(PITCH_SEQUENCE_NAMES),
        num_pitch_types=len(pitch_labels),
        num_zones=14,
    ).to(device)

    batter_model = BatterLSTM(
        pitcher_static_dim=pitcher_static_dim,
        batter_static_dim=batter_static_dim,
        game_state_dim=len(GAME_STATE_NAMES),
        pitch_input_dim=len(CURRENT_PITCH_NAMES),
        batter_sequence_dim=len(BATTER_SEQUENCE_NAMES),
        num_events=len(event_labels),
    ).to(device)
    if config.log_timings:
        log_timing("init_models", t0)

    total_params = count_params(pitcher_model) + count_params(batter_model)
    print(f"[train] pitcher+batter params: {total_params:,}")
    print_model_summary(
        pitcher_model, batter_model,
        pitcher_static_dim, batter_static_dim,
        len(pitch_labels), len(event_labels),
    )

    optimizer = torch.optim.AdamW(
        list(pitcher_model.parameters()) + list(batter_model.parameters()),
        lr=config.learning_rate,
    )
    mle_loss = nn.CrossEntropyLoss()
    l2_loss  = nn.MSELoss()

    config.output_dir.mkdir(parents=True, exist_ok=True)
    with open(config.output_dir / "labels.json", "w", encoding="utf-8") as fh:
        json.dump({"pitch_types": pitch_labels, "events": event_labels}, fh, indent=2)

    best_val = float("inf")
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    num_game_batches = max(1, len(train_games) // config.games_per_batch)

    epoch_bar = tqdm(range(1, config.epochs + 1), desc="Epochs", unit="epoch")

    for epoch in epoch_bar:
        pitcher_model.train()
        batter_model.train()
        train_losses: list[float] = []

        batch_iter = loader.iter_game_batches(
            frame, train_games,
            games_per_batch=config.games_per_batch,
            shuffle=True,
        )
        game_bar = tqdm(
            batch_iter,
            total=num_game_batches,
            desc=f"  Ep {epoch:04d} batches",
            unit="gbatch",
            leave=False,
        )

        for batch_no, game_batch in enumerate(game_bar, start=1):
            try:
                t_build = time.perf_counter()
                samples = build_samples(
                    game_batch, pitch_type_to_idx, event_to_idx,
                    config.max_pitch_rows_per_game_batch, index,
                    log_timings=config.log_timings and batch_no == 1 and epoch == 1,
                )
                if config.log_timings and batch_no == 1 and epoch == 1:
                    log_timing("epoch1_batch1.build_samples", t_build)
            except ValueError:
                continue

            pitch_iter = batches(samples, config.pitch_batch_size, device)
            if config.verbose:
                n_pitch_batches = max(1, samples["pitch_type"].shape[0] // config.pitch_batch_size)
                pitch_iter = tqdm(pitch_iter, total=n_pitch_batches,
                                  desc="    pitches", unit="pbatch", leave=False)

            t_forward = time.perf_counter()
            for batch in pitch_iter:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for_batch(pitcher_model, batter_model, batch,
                                      mle_loss, l2_loss, config.l2_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(pitcher_model.parameters()) + list(batter_model.parameters()),
                    max_norm=5.0,
                )
                optimizer.step()
                train_losses.append(float(loss.item()))
            if config.log_timings and batch_no == 1 and epoch == 1:
                log_timing("epoch1_batch1.forward_backward", t_forward)

            if train_losses:
                game_bar.set_postfix(loss=f"{train_losses[-1]:.4f}")

        train_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        t_eval = time.perf_counter()
        val_loss = evaluate(
            frame, val_games, loader, pitcher_model, batter_model,
            pitch_type_to_idx, event_to_idx, config, device, index,
        )
        if config.log_timings and epoch == 1:
            log_timing("epoch1.evaluate", t_eval)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        epoch_bar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"model_state": pitcher_model.state_dict(), "val_loss": val_loss, "epoch": epoch},
                config.output_dir / "best_pitcher.pt",
            )
            torch.save(
                {"model_state": batter_model.state_dict(), "val_loss": val_loss, "epoch": epoch},
                config.output_dir / "best_batter.pt",
            )
            tqdm.write(f"  epoch={epoch:04d}  new best val={best_val:.6f} -- checkpoints saved.")

        plot_history(history, config.output_dir / "training_error.png")
        with open(config.output_dir / "history.json", "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)

    return history


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_history(history: dict[str, list[float]], path: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, history["train_loss"], label="Training loss")
    ax.plot(epochs, history["val_loss"],   label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MLE + L2/MSE loss")
    ax.set_title("Training Error by Epoch")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train pitcher and batter LSTM models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device",                        default="cpu")
    parser.add_argument("--epochs",           type=int,   default=1000)
    parser.add_argument("--games-per-batch",  type=int,   default=256)
    parser.add_argument("--pitch-batch-size", type=int,   default=256)
    parser.add_argument("--learning-rate",    type=float, default=5e-4)
    parser.add_argument("--l2-weight",        type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--output-dir",       default=str(Path("artifacts") / "players"))
    parser.add_argument("--max-pitch-rows-per-game-batch", type=int, default=4096)
    parser.add_argument("--skip-freshness-check", action="store_true")
    parser.add_argument("--history-start",    default=str(STATCAST_FIRST_DATE))
    parser.add_argument("--verbose",          action="store_true",
                        help="Show per-pitch-batch tqdm bar (very noisy).")
    parser.add_argument("--no-prebuild-game-context", action="store_true",
                        help="Skip one-time prebuild of per-game foul/sequence lookups.")
    parser.add_argument("--no-log-timings", action="store_true",
                        help="Disable [timing] section logs.")
    args = parser.parse_args()

    train(TrainingConfig(
        device=args.device,
        epochs=args.epochs,
        games_per_batch=args.games_per_batch,
        pitch_batch_size=args.pitch_batch_size,
        learning_rate=args.learning_rate,
        l2_weight=args.l2_weight,
        validation_fraction=args.validation_fraction,
        output_dir=Path(args.output_dir),
        max_pitch_rows_per_game_batch=args.max_pitch_rows_per_game_batch,
        skip_freshness_check=args.skip_freshness_check,
        history_start=(
            args.history_start if isinstance(args.history_start, date)
            else date.fromisoformat(args.history_start)
        ),
        verbose=args.verbose,
        prebuild_game_context=not args.no_prebuild_game_context,
        log_timings=not args.no_log_timings,
    ))


if __name__ == "__main__":
    main()