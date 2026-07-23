# MLB Simulator

LSTM models trained on MLB Statcast pitch-level data to predict pitcher behavior (pitch type, location, velocity, spin) and batter outcomes (exit velocity, launch angle, hit distance, plate-appearance events).

## Features

- **Incremental Statcast cache** — downloads only missing date ranges into local parquet files
- **Pitcher LSTM** — pitch type, strike-zone location, and continuous pitch metrics
- **Batter LSTM** — batted-ball metrics and event classification
- **Training pipeline** — game-batch training with validation checkpoints
- **Evaluation report** — interactive HTML report with Plotly charts

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- ~2 GB disk space for a multi-year Statcast cache (varies by date range)
- Optional: CUDA GPU for faster training (`--device cuda`)

## Setup

```bash
git clone <your-repo-url>
cd MLB_simulator

uv sync
```

This creates `.venv/` and installs all dependencies from `uv.lock`.

## Quick start

### 1. Fetch Statcast data

Download pitch-level data into `data/cache/`:

```bash
uv run python fetch_baseball_data.py --start-dt 2021-06-01 --end-dt 2025-12-31
```

This writes:

- `data/cache/pitchers/pitcher.parquet`
- `data/cache/batters/batter.parquet`

Only gaps in existing coverage are downloaded on subsequent runs.

### 2. Smoke test (single game)

Run a forward pass on one game to verify models and feature engineering:

```bash
uv run python classs_test.py
```

Outputs go to `artifacts/smoke_players/`.

### 3. Train models

```bash
uv run python training_players.py --epochs 50 --device cpu
```

Checkpoints saved to `artifacts/players/`:

- `best_pitcher.pt`
- `best_batter.pt`
- `labels.json` — pitch-type and event label maps
- `history.json` — train/val loss per epoch
- `training_error.png`

Common flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 1000 | Training epochs |
| `--device` | `cpu` | `cpu`, `cuda`, or `cuda:0` |
| `--games-per-batch` | 256 | Games per training batch |
| `--pitch-batch-size` | 256 | Pitches per gradient step |
| `--learning-rate` | 5e-4 | Adam learning rate |
| `--output-dir` | `artifacts/players` | Checkpoint directory |
| `--skip-freshness-check` | off | Skip auto Statcast update before training |

The data loader auto-updates cached parquet through yesterday unless `--skip-freshness-check` is passed to training.

### 4. Evaluate trained models

```bash
uv run python evaluate_models.py --num-games 1000 --output evaluation_report.html
```

Generates an HTML report with pitch-type breakdowns, location scatter plots, zone confusion matrices, batter exit-velocity charts, and event accuracy.

Optional: serve the report locally:

```bash
uv run python evaluate_models.py --serve
```

## Project layout

```
MLB_simulator/
├── fetch_baseball_data.py   # Download/update Statcast parquet cache
├── baseball_data_loader.py  # Load cache, encode features, DataLoader helpers
├── baseball_models.py       # PitcherLSTM and BatterLSTM definitions
├── classs_test.py           # Single-game smoke test + feature helpers
├── training_players.py      # Full training loop
├── evaluate_models.py       # Model evaluation + HTML report
├── data/cache/
│   ├── pitchers/            # pitcher.parquet (+ .meta.json)
│   └── batters/             # batter.parquet (+ .meta.json)
└── artifacts/
    ├── players/             # Trained checkpoints (gitignored)
    └── smoke_players/       # Smoke-test outputs
```

## Data sources

Pitch and batted-ball data comes from [Baseball Savant / Statcast](https://baseballsavant.mlb.com/) via [pybaseball](https://github.com/jldbc/pybaseball).

Cached parquet files and trained `.pt` checkpoints are **not** committed to git (GitHub file size limits). Fetch data and train locally, or use [Git LFS](https://git-lfs.com/) if you need to version large artifacts.

## Models

### PitcherLSTM

Predicts next pitch from:

- Pitcher static stats (11 features: velocity, strike rate, K/BB proxies, etc.)
- Batter static stats (11 features: launch metrics, wOBA proxy, etc.)
- Game state (count, inning, score, series context)
- Prior pitch sequence (8 pitches)

Outputs: pitch-type logits, zone logits (14 zones), continuous metrics (plate location, speed, movement, spin).

### BatterLSTM

Predicts batted-ball outcome from the same context plus current pitch features.

Outputs: event logits (single, double, HR, out, etc.) and continuous metrics (exit velo, launch angle, distance, xwOBA).

## License

MIT
