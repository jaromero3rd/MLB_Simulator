"""Training data loader for cached Statcast master parquet files.

load_training_frame() now checks whether the on-disk parquet is current
through yesterday and, if not, calls fetch_baseball_data() automatically
to fill the gap before returning the frame.  Pass auto_update=False to
suppress the check and load whatever is cached.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator, Literal

import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset


Source = Literal["pitcher", "batter"]

DEFAULT_CACHE_ROOT = Path("data") / "cache"

TRAINING_COLUMNS = [
    "game_date",
    "game_pk",
    "pitcher",
    "batter",
    "pitcher_one_hot_index",
    "batter_one_hot_index",
    "pitcher_one_hot_width",
    "batter_one_hot_width",
    "pitch_type",
    "zone",
    "plate_x",
    "plate_z",
    "release_speed",
    "pfx_x",
    "pfx_z",
    "release_spin_rate",
    "description",
    "events",
    "balls",
    "strikes",
    "inning",
    "inning_topbot",
    "outs_when_up",
    "home_score",
    "away_score",
    "bat_score",
    "fld_score",
    "at_bat_number",
    "pitch_number",
    "launch_speed",
    "launch_angle",
    "hit_distance_sc",
    "estimated_woba_using_speedangle",
    "woba_value",
    "delta_pitcher_run_exp",
    "home_team",
    "away_team",
]

DEFAULT_NUMERIC_COLUMNS = [
    "release_speed",
    "release_pos_x",
    "release_pos_y",
    "release_pos_z",
    "pfx_x",
    "pfx_z",
    "plate_x",
    "plate_z",
    "vx0",
    "vy0",
    "vz0",
    "ax",
    "ay",
    "az",
    "sz_top",
    "sz_bot",
    "release_spin_rate",
    "release_extension",
    "effective_speed",
    "spin_axis",
    "balls",
    "strikes",
    "outs_when_up",
    "inning",
    "at_bat_number",
    "pitch_number",
    "home_score",
    "away_score",
    "bat_score",
    "fld_score",
    "n_thruorder_pitcher",
    "n_priorpa_thisgame_player_at_bat",
]

DEFAULT_CATEGORICAL_COLUMNS = [
    "pitcher",
    "batter",
    "stand",
    "p_throws",
    "inning_topbot",
    "home_team",
    "away_team",
]

# Statcast data starts here; used when no cache exists yet.
_STATCAST_FIRST_DATE = date(2015, 4, 5)


# ---------------------------------------------------------------------------
# Coverage helpers
# ---------------------------------------------------------------------------

def _parquet_coverage_end(path: Path) -> date | None:
    """Return the latest game_date in *path*, or None if the file is absent."""
    if not path.exists():
        return None
    try:
        schema_names = set(pq.read_schema(path).names)
        if "game_date" not in schema_names:
            return None
        frame = pd.read_parquet(path, columns=["game_date"])
        if frame.empty:
            return None
        dates = pd.to_datetime(frame["game_date"], errors="coerce").dropna()
        return dates.max().date() if not dates.empty else None
    except Exception as exc:
        print(f"[loader/coverage] Could not inspect {path}: {exc}")
        return None


def _ensure_parquet_current(
    parquet_path: Path,
    cache_root: Path,
    history_start: date = _STATCAST_FIRST_DATE,
) -> None:
    """Fetch missing date ranges so the parquet is current through yesterday.

    This is an incremental operation: fetch_baseball_data() inspects the
    existing parquet and only downloads dates that are not yet present.
    """
    target_end = date.today() - timedelta(days=1)
    covered_end = _parquet_coverage_end(parquet_path)

    if covered_end is None:
        fetch_start = history_start
        print(
            f"[loader] No cached data at {parquet_path}. "
            f"Fetching {fetch_start} → {target_end}."
        )
    elif covered_end >= target_end:
        print(f"[loader] Parquet is current through {covered_end}. No fetch needed.")
        return
    else:
        fetch_start = covered_end + timedelta(days=1)
        print(
            f"[loader] Parquet covered through {covered_end}. "
            f"Fetching {fetch_start} → {target_end}."
        )

    if fetch_start > target_end:
        print("[loader] Nothing to fetch.")
        return

    try:
        from fetch_baseball_data import fetch_baseball_data  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "fetch_baseball_data module not found on PYTHONPATH. "
            "Ensure fetch_baseball_data.py is in the same directory."
        ) from exc

    fetch_baseball_data(
        start_dt=fetch_start,
        end_dt=target_end,
        cache_root=cache_root,
        force_refresh=False,
    )
    print(f"[loader] Data now current through {target_end}.")


# ---------------------------------------------------------------------------
# Encoded batch container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EncodedBatch:
    """Container for encoded tensors and the source rows used to build them."""

    features: torch.Tensor
    targets: torch.Tensor
    frame: pd.DataFrame
    feature_columns: list[str]
    target_labels: list[str]


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class BaseballTrainingDataLoader:
    """Load complete games from Statcast parquet files for model training.

    Parameters
    ----------
    device:
        Torch device string: ``"cpu"``, ``"cuda"``, or ``"cuda:0"``.
    num_games:
        Number of unique ``game_pk`` values to sample from the parquet.
    source:
        Which master parquet to read (``"pitcher"`` or ``"batter"``).
    cache_root:
        Root directory containing the ``pitchers/`` and ``batters/`` sub-folders.
    batch_size:
        Mini-batch size used by :meth:`dataloader`.
    shuffle:
        Whether to shuffle rows inside :meth:`dataloader` and game order inside
        :meth:`iter_game_batches`.
    random_state:
        Seed for reproducible sampling.
    auto_update:
        When ``True`` (default), :meth:`load_training_frame` will automatically
        fetch any missing Statcast data before returning the frame so the
        dataset is always current through yesterday.
    history_start:
        The earliest date to fetch when no cached data exists.
    """

    def __init__(
        self,
        device: str = "cpu",
        num_games: int = 10,
        source: Source = "pitcher",
        cache_root: str | Path = DEFAULT_CACHE_ROOT,
        batch_size: int = 256,
        shuffle: bool = True,
        random_state: int = 42,
        auto_update: bool = True,
        history_start: date = _STATCAST_FIRST_DATE,
    ) -> None:
        if num_games <= 0:
            raise ValueError("num_games must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.device = self._resolve_device(device)
        self.num_games = num_games
        self.source = source
        self.cache_root = Path(cache_root)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.random_state = random_state
        self.auto_update = auto_update
        self.history_start = history_start

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        requested = torch.device(device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        if requested.type not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu', 'cuda', or a CUDA device like 'cuda:0'.")
        return requested

    @property
    def parquet_path(self) -> Path:
        folder = "pitchers" if self.source == "pitcher" else "batters"
        filename = "pitcher.parquet" if self.source == "pitcher" else "batter.parquet"
        return self.cache_root / folder / filename

    # ------------------------------------------------------------------
    # Coverage / staleness
    # ------------------------------------------------------------------

    def coverage_end(self) -> date | None:
        """Return the latest game_date in the parquet, or None if absent."""
        return _parquet_coverage_end(self.parquet_path)

    def is_current(self) -> bool:
        """Return True if the parquet is current through yesterday."""
        end = self.coverage_end()
        return end is not None and end >= date.today() - timedelta(days=1)

    def update(self) -> None:
        """Incrementally fetch any missing data up through yesterday."""
        _ensure_parquet_current(
            self.parquet_path,
            cache_root=self.cache_root,
            history_start=self.history_start,
        )

    # ------------------------------------------------------------------
    # Frame loaders
    # ------------------------------------------------------------------

    def load_frame(self) -> pd.DataFrame:
        """Return rows from ``num_games`` sampled games (encode-style columns)."""
        if not self.parquet_path.exists():
            raise FileNotFoundError(
                f"Missing {self.parquet_path}. Run fetch_baseball_data.py first."
            )

        columns = self._existing_columns()
        frame = pd.read_parquet(self.parquet_path, columns=columns)
        if "game_pk" not in frame.columns:
            raise ValueError(f"{self.parquet_path} does not contain a game_pk column.")
        if "pitch_type" not in frame.columns:
            raise ValueError(f"{self.parquet_path} does not contain a pitch_type column.")

        games = pd.Series(frame["game_pk"]).dropna().drop_duplicates()
        if games.empty:
            raise ValueError(f"{self.parquet_path} has no game_pk values.")

        selected_games = games.sample(
            n=min(self.num_games, len(games)),
            random_state=self.random_state,
        )
        selected = frame.loc[frame["game_pk"].isin(selected_games)].copy()
        selected = selected.dropna(subset=["pitch_type"])
        sort_cols = [
            c for c in ["game_date", "game_pk", "at_bat_number", "pitch_number"]
            if c in selected.columns
        ]
        if sort_cols:
            selected = selected.sort_values(sort_cols)
        return selected.reset_index(drop=True)

    def _existing_columns(self) -> list[str]:
        existing = set(pq.read_schema(self.parquet_path).names)
        requested = [
            "game_date",
            "game_pk",
            "pitch_type",
            *DEFAULT_NUMERIC_COLUMNS,
            *DEFAULT_CATEGORICAL_COLUMNS,
        ]
        return [c for c in dict.fromkeys(requested) if c in existing]

    def load_training_frame(self, auto_update: bool | None = None) -> pd.DataFrame:
        """Load the full pitch-level frame with one-hot indices for LSTM training.

        Parameters
        ----------
        auto_update:
            Override the instance-level ``auto_update`` flag for this call.
            Pass ``False`` to load whatever is cached without triggering a fetch.

        Returns
        -------
        pd.DataFrame
            All rows sorted by ``game_date / game_pk / at_bat_number / pitch_number``.
            The parquet will have been updated through yesterday before this
            returns (unless ``auto_update`` is ``False``).
        """
        should_update = self.auto_update if auto_update is None else auto_update

        if should_update:
            _ensure_parquet_current(
                self.parquet_path,
                cache_root=self.cache_root,
                history_start=self.history_start,
            )

        if not self.parquet_path.exists():
            raise FileNotFoundError(
                f"Missing {self.parquet_path}. Run fetch_baseball_data.py first."
            )

        existing = set(pq.read_schema(self.parquet_path).names)
        columns = [c for c in TRAINING_COLUMNS if c in existing]
        frame = pd.read_parquet(self.parquet_path, columns=columns)

        if "game_pk" not in frame.columns:
            raise ValueError(f"{self.parquet_path} does not contain game_pk.")
        if "pitch_type" not in frame.columns:
            raise ValueError(f"{self.parquet_path} does not contain pitch_type.")

        frame["game_date"] = pd.to_datetime(frame["game_date"], errors="coerce")
        sort_cols = [
            c for c in ["game_date", "game_pk", "at_bat_number", "pitch_number"]
            if c in frame.columns
        ]
        if sort_cols:
            frame = frame.sort_values(sort_cols)

        coverage = self.coverage_end()
        print(
            f"[loader] Loaded {len(frame):,} rows "
            f"(coverage through {coverage})."
        )
        return frame.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Encoding / DataLoader helpers (unchanged from original)
    # ------------------------------------------------------------------

    def encode(self) -> EncodedBatch:
        """Encode selected games into feature and target tensors on ``self.device``."""
        frame = self.load_frame()

        numeric_cols = [c for c in DEFAULT_NUMERIC_COLUMNS if c in frame.columns]
        categorical_cols = [c for c in DEFAULT_CATEGORICAL_COLUMNS if c in frame.columns]

        numeric = (
            frame[numeric_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .astype("float32")
        )

        encoded_categories: list[pd.Series] = []
        encoded_names: list[str] = []
        for col in categorical_cols:
            codes = (
                frame[col]
                .astype("string")
                .fillna("<missing>")
                .astype("category")
                .cat.codes
            )
            encoded_categories.append(codes.astype("float32"))
            encoded_names.append(f"{col}_code")

        if encoded_categories:
            categorical = pd.concat(encoded_categories, axis=1)
            categorical.columns = encoded_names
            features_df = pd.concat([numeric, categorical], axis=1)
        else:
            features_df = numeric

        target_categories = frame["pitch_type"].astype("string").astype("category")
        targets = target_categories.cat.codes.astype("int64")

        features_tensor = torch.tensor(
            features_df.to_numpy(dtype="float32"),
            dtype=torch.float32,
            device=self.device,
        )
        targets_tensor = torch.tensor(
            targets.to_numpy(),
            dtype=torch.long,
            device=self.device,
        )
        return EncodedBatch(
            features=features_tensor,
            targets=targets_tensor,
            frame=frame,
            feature_columns=list(features_df.columns),
            target_labels=list(target_categories.cat.categories),
        )

    def dataset(self) -> TensorDataset:
        """Return a TensorDataset for the selected games."""
        encoded = self.encode()
        return TensorDataset(encoded.features, encoded.targets)

    def dataloader(self) -> DataLoader:
        """Return a PyTorch DataLoader for the selected games."""
        return DataLoader(
            self.dataset(),
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=0,
        )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def meta(self) -> dict:
        meta_file = self.parquet_path.with_suffix(".meta.json")
        if not meta_file.exists():
            return {}
        with open(meta_file, encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------
    # Train / val split and game-level batching
    # ------------------------------------------------------------------

    def split_games(
        self,
        frame: pd.DataFrame,
        validation_fraction: float = 0.2,
    ) -> tuple[list[int], list[int]]:
        games = (
            pd.to_numeric(frame["game_pk"], errors="coerce")
            .dropna()
            .astype(int)
            .drop_duplicates()
        )
        games = games.sample(frac=1.0, random_state=self.random_state).tolist()
        if not games:
            raise ValueError("No games available for training.")
        val_count = max(1, int(len(games) * validation_fraction))
        return games[val_count:], games[:val_count]

    def iter_game_batches(
        self,
        frame: pd.DataFrame,
        game_ids: list[int],
        games_per_batch: int | None = None,
        shuffle: bool | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yield DataFrames each containing ``games_per_batch`` complete games."""
        games_per_batch = games_per_batch or self.batch_size
        should_shuffle = self.shuffle if shuffle is None else shuffle
        ids = list(game_ids)
        if should_shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.random_state)
            order = torch.randperm(len(ids), generator=generator).tolist()
            ids = [ids[i] for i in order]
        for start in range(0, len(ids), games_per_batch):
            batch_ids = set(ids[start : start + games_per_batch])
            yield frame.loc[frame["game_pk"].isin(batch_ids)].copy()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load cached MLB training data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0")
    parser.add_argument("--num-games", type=int, default=10)
    parser.add_argument("--source", choices=["pitcher", "batter"], default="pitcher")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument(
        "--no-auto-update",
        action="store_true",
        help="Skip the automatic data freshness check.",
    )
    args = parser.parse_args()

    loader = BaseballTrainingDataLoader(
        device=args.device,
        num_games=args.num_games,
        source=args.source,
        batch_size=args.batch_size,
        cache_root=args.cache_root,
        auto_update=not args.no_auto_update,
    )

    encoded = loader.encode()
    batches_dl = loader.dataloader()
    first_features, first_targets = next(iter(batches_dl))

    print(f"source:               {args.source}")
    print(f"device:               {loader.device}")
    print(f"games requested:      {args.num_games}")
    print(f"rows loaded:          {len(encoded.frame):,}")
    print(f"feature shape:        {tuple(encoded.features.shape)}")
    print(f"target classes:       {len(encoded.target_labels)}")
    print(f"first batch features: {tuple(first_features.shape)}")
    print(f"first batch targets:  {tuple(first_targets.shape)}")
    print(f"parquet coverage end: {loader.coverage_end()}")


if __name__ == "__main__":
    main()