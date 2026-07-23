"""One-game smoke test for the pitcher and batter model classes."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from baseball_models import BatterLSTM, PitcherLSTM


CACHE_PATH = Path("data") / "cache" / "pitchers" / "pitcher.parquet"
SEQUENCE_LEN = 8

PITCHER_STATIC_NAMES = [
    "pitches",
    "avg_release_speed",
    "strike_rate",
    "ball_rate",
    "foul_rate",
    "whiff_rate",
    "zone_rate",
    "bb_per_9_proxy",
    "k_per_9_proxy",
    "hr_per_9_proxy",
    "era_proxy",
]
BATTER_STATIC_NAMES = [
    "pitches_seen",
    "avg_launch_speed",
    "avg_launch_angle",
    "hard_hit_rate",
    "barrel_proxy_rate",
    "walk_rate",
    "strikeout_rate",
    "woba",
    "slg_proxy",
    "war_proxy",
]
GAME_STATE_NAMES = [
    "balls",
    "strikes",
    "fouls_in_pa",
    "outs_when_up",
    "inning",
    "is_top_inning",
    "home_score",
    "away_score",
    "bat_score",
    "fld_score",
    "pitch_number",
    "current_series_home_wins",
    "current_series_away_wins",
]
PITCH_SEQUENCE_NAMES = [
    "release_speed",
    "plate_x",
    "plate_z",
    "pfx_x",
    "pfx_z",
    "release_spin_rate",
    "zone",
    "pitch_type_code",
    "balls",
    "strikes",
]
BATTER_SEQUENCE_NAMES = [
    "launch_speed",
    "launch_angle",
    "hit_distance_sc",
    "estimated_woba_using_speedangle",
    "pitch_type_code",
    "release_speed",
    "plate_x",
    "plate_z",
]
CURRENT_PITCH_NAMES = [
    "release_speed",
    "plate_x",
    "plate_z",
    "pfx_x",
    "pfx_z",
    "release_spin_rate",
    "zone",
    "pitch_type_code",
]
PITCHER_ACTUAL_NAMES = PitcherLSTM.continuous_outputs
BATTER_ACTUAL_NAMES = BatterLSTM.continuous_outputs


def prefixed(prefix: str, names: list[str]) -> list[str]:
    return [f"{prefix}_{name}" for name in names]


def safe_num(value: object, default: float = 0.0) -> float:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return default
    return float(number)


def mean_num(frame: pd.DataFrame, col: str) -> float:
    if frame.empty or col not in frame.columns:
        return 0.0
    values = pd.to_numeric(frame[col], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else 0.0


def rate(frame: pd.DataFrame, mask: pd.Series | np.ndarray) -> float:
    if frame.empty:
        return 0.0
    return float(np.asarray(mask).sum() / max(len(frame), 1))


def pitch_type_maps(frame: pd.DataFrame) -> tuple[dict[str, int], list[str]]:
    labels = sorted(frame["pitch_type"].dropna().astype(str).unique().tolist())
    return {label: idx for idx, label in enumerate(labels)}, labels


def event_maps(frame: pd.DataFrame) -> tuple[dict[str, int], list[str]]:
    events = frame["events"].fillna("no_event").astype(str)
    labels = sorted(events.unique().tolist())
    return {label: idx for idx, label in enumerate(labels)}, labels


def one_hot(player_id: int | float, player_ids: list[int]) -> np.ndarray:
    values = np.zeros(len(player_ids), dtype=np.float32)
    try:
        idx = player_ids.index(int(player_id))
    except ValueError:
        return values
    values[idx] = 1.0
    return values


def player_vocab(frame: pd.DataFrame, column: str) -> list[int]:
    return (
        pd.to_numeric(frame[column], errors="coerce")
        .dropna()
        .astype(int)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )


def pitcher_static(history: pd.DataFrame) -> np.ndarray:
    descriptions = history.get("description", pd.Series(dtype="string")).fillna("")
    events = history.get("events", pd.Series(dtype="string")).fillna("")
    strikes = descriptions.str.contains("strike|foul|hit_into_play", case=False, regex=True)
    balls = descriptions.str.contains("ball", case=False, regex=False)
    fouls = descriptions.str.contains("foul", case=False, regex=False)
    whiffs = descriptions.str.contains("swinging_strike", case=False, regex=False)
    zones = pd.to_numeric(history.get("zone", pd.Series(dtype="float64")), errors="coerce")
    innings_proxy = max(len(history) / 15.0, 1.0)
    walks = events.eq("walk").sum() if not events.empty else 0
    strikeouts = events.str.contains("strikeout", case=False, regex=False).sum() if not events.empty else 0
    homers = events.eq("home_run").sum() if not events.empty else 0
    run_exp = pd.to_numeric(
        history.get("delta_pitcher_run_exp", pd.Series(dtype="float64")),
        errors="coerce",
    ).fillna(0.0)
    return np.array(
        [
            float(len(history)),
            mean_num(history, "release_speed"),
            rate(history, strikes),
            rate(history, balls),
            rate(history, fouls),
            rate(history, whiffs),
            rate(history, zones.between(1, 9, inclusive="both").fillna(False)),
            float(walks * 9.0 / innings_proxy),
            float(strikeouts * 9.0 / innings_proxy),
            float(homers * 9.0 / innings_proxy),
            float(run_exp.sum() * 9.0 / innings_proxy),
        ],
        dtype=np.float32,
    )


def batter_static(history: pd.DataFrame) -> np.ndarray:
    events = history.get("events", pd.Series(dtype="string")).fillna("")
    launch_speed = pd.to_numeric(history.get("launch_speed", pd.Series(dtype="float64")), errors="coerce")
    launch_angle = pd.to_numeric(history.get("launch_angle", pd.Series(dtype="float64")), errors="coerce")
    woba = pd.to_numeric(history.get("woba_value", pd.Series(dtype="float64")), errors="coerce")
    hard_hit = launch_speed.ge(95).fillna(False)
    barrel_proxy = launch_speed.ge(98).fillna(False) & launch_angle.between(8, 32).fillna(False)
    if {"game_pk", "at_bat_number"}.issubset(history.columns):
        plate_appearances = max(
            history[["game_pk", "at_bat_number"]].drop_duplicates().shape[0],
            1,
        )
    else:
        plate_appearances = max(len(history), 1)
    walks = events.eq("walk").sum() if not events.empty else 0
    strikeouts = events.str.contains("strikeout", case=False, regex=False).sum() if not events.empty else 0
    bases = (
        events.eq("single").sum()
        + 2 * events.eq("double").sum()
        + 3 * events.eq("triple").sum()
        + 4 * events.eq("home_run").sum()
    )
    return np.array(
        [
            float(len(history)),
            float(launch_speed.mean()) if not launch_speed.dropna().empty else 0.0,
            float(launch_angle.mean()) if not launch_angle.dropna().empty else 0.0,
            rate(history, hard_hit),
            rate(history, barrel_proxy),
            float(walks / plate_appearances),
            float(strikeouts / plate_appearances),
            float(woba.mean()) if not woba.dropna().empty else 0.0,
            float(bases / plate_appearances),
            float((woba.fillna(0.0).sum() + bases * 0.05) / 10.0),
        ],
        dtype=np.float32,
    )


def series_standing(all_rows: pd.DataFrame, row: pd.Series) -> tuple[float, float]:
    needed = {"home_team", "away_team", "home_score", "away_score"}
    if not needed.issubset(all_rows.columns) or not needed.issubset(row.index):
        return 0.0, 0.0

    game_date = row["game_date"]
    home_team = row["home_team"]
    away_team = row["away_team"]
    if pd.isna(game_date) or pd.isna(home_team) or pd.isna(away_team):
        return 0.0, 0.0

    lower_bound = game_date - pd.Timedelta(days=10)
    same_matchup = all_rows[
        (all_rows["game_date"] < game_date)
        & (all_rows["game_date"] >= lower_bound)
        & (
            (
                (all_rows["home_team"] == home_team)
                & (all_rows["away_team"] == away_team)
            )
            | (
                (all_rows["home_team"] == away_team)
                & (all_rows["away_team"] == home_team)
            )
        )
    ].copy()
    if same_matchup.empty:
        return 0.0, 0.0

    finals = same_matchup.sort_values(["game_date", "at_bat_number", "pitch_number"])
    finals = finals.groupby("game_pk").tail(1)
    current_home_wins = 0
    current_away_wins = 0
    for _, game in finals.iterrows():
        home_score = safe_num(game.get("home_score"))
        away_score = safe_num(game.get("away_score"))
        if home_score == away_score:
            continue
        winning_team = game["home_team"] if home_score > away_score else game["away_team"]
        if winning_team == home_team:
            current_home_wins += 1
        elif winning_team == away_team:
            current_away_wins += 1
    return float(current_home_wins), float(current_away_wins)


def game_state(all_rows: pd.DataFrame, frame: pd.DataFrame, row: pd.Series) -> np.ndarray:
    pa = frame[
        (frame["game_pk"] == row["game_pk"])
        & (frame["at_bat_number"] == row["at_bat_number"])
        & (frame["pitch_number"] < row["pitch_number"])
    ]
    descriptions = pa.get("description", pd.Series(dtype="string")).fillna("")
    fouls = descriptions.str.contains("foul", case=False, regex=False).sum()
    home_wins, away_wins = series_standing(all_rows, row)
    return np.array(
        [
            safe_num(row.get("balls")),
            safe_num(row.get("strikes")),
            float(fouls),
            safe_num(row.get("outs_when_up")),
            safe_num(row.get("inning")),
            1.0 if str(row.get("inning_topbot", "")).lower() == "top" else 0.0,
            safe_num(row.get("home_score")),
            safe_num(row.get("away_score")),
            safe_num(row.get("bat_score")),
            safe_num(row.get("fld_score")),
            safe_num(row.get("pitch_number")),
            home_wins,
            away_wins,
        ],
        dtype=np.float32,
    )


def sequence_from_rows(
    rows: pd.DataFrame,
    columns: list[str],
    pitch_type_to_idx: dict[str, int],
    length: int = SEQUENCE_LEN,
) -> np.ndarray:
    values = np.zeros((length, len(columns)), dtype=np.float32)
    if rows.empty:
        return values
    tail = rows.tail(length).reset_index(drop=True)
    offset = length - len(tail)
    for row_idx, (_, row) in enumerate(tail.iterrows(), start=offset):
        for col_idx, col in enumerate(columns):
            if col == "pitch_type_code":
                values[row_idx, col_idx] = float(
                    pitch_type_to_idx.get(str(row.get("pitch_type")), 0)
                )
            else:
                values[row_idx, col_idx] = safe_num(row.get(col))
    return values


def row_vector(
    row: pd.Series,
    columns: list[str],
    pitch_type_to_idx: dict[str, int],
) -> np.ndarray:
    values = []
    for col in columns:
        if col == "pitch_type_code":
            values.append(float(pitch_type_to_idx.get(str(row.get("pitch_type")), 0)))
        else:
            values.append(safe_num(row.get(col)))
    return np.array(values, dtype=np.float32)


def tensor(values: np.ndarray, device: torch.device, sequence: bool = False) -> torch.Tensor:
    item = torch.tensor(values, dtype=torch.float32, device=device)
    if sequence:
        return item.unsqueeze(0)
    return item.unsqueeze(0)


def load_one_game(path: Path) -> pd.DataFrame:
    columns = [
        "game_date",
        "game_pk",
        "pitcher",
        "batter",
        "pitcher_name",
        "batter_name",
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
    df = pd.read_parquet(path, columns=columns)
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    df = df.dropna(subset=["game_date", "game_pk", "pitch_type"])
    game_counts = df.groupby("game_pk").size().sort_values(ascending=False)
    game_pk = game_counts.index[0]
    game = df.loc[df["game_pk"] == game_pk].copy()
    game = game.sort_values(["at_bat_number", "pitch_number"]).reset_index(drop=True)
    return df, game


def print_named(title: str, names: list[str], values: np.ndarray) -> None:
    print(f"\n{title}")
    for name, value in zip(names, values):
        print(f"  {name}: {value:.4f}")


def print_static_input(
    title: str,
    player_label: str,
    player_id: int,
    one_hot_values: np.ndarray,
    stat_names: list[str],
    stat_values: np.ndarray,
) -> None:
    active = np.flatnonzero(one_hot_values)
    active_text = int(active[0]) if len(active) else "missing"
    print(f"\n{title}")
    print(
        f"  {player_label}_id_one_hot: active_id={player_id}, "
        f"active_index={active_text}, width={len(one_hot_values)}"
    )
    for name, value in zip(stat_names, stat_values):
        print(f"  {name}: {value:.4f}")


def print_lstm_layout(
    title: str,
    repeated_context_names: list[str],
    repeated_context_values: np.ndarray,
    sequence_names: list[str],
    sequence_values: np.ndarray,
) -> None:
    print(f"\n{title}")
    print("  repeated into every LSTM timestep:")
    for name, value in zip(repeated_context_names, repeated_context_values):
        if "_one_hot[" in name and value == 0.0:
            continue
        print(f"    {name}: {value:.4f}")
    print("  most recent sequence timestep:")
    for name, value in zip(sequence_names, sequence_values[-1]):
        print(f"    {name}: {value:.4f}")
    print(
        "  LSTM input width per timestep: "
        f"{len(repeated_context_names) + len(sequence_names)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test pitcher/batter classes.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0")
    parser.add_argument("--parquet", default=str(CACHE_PATH))
    parser.add_argument("--plot", default="predicted_vs_real.png")
    parser.add_argument(
        "--pitch-plot",
        default="predicted_vs_actual_pitch_location.png",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch cannot see a CUDA device.")

    all_rows, game = load_one_game(Path(args.parquet))
    pitch_type_to_idx, pitch_labels = pitch_type_maps(all_rows)
    event_to_idx, event_labels = event_maps(all_rows)
    pitcher_ids = player_vocab(all_rows, "pitcher")
    batter_ids = player_vocab(all_rows, "batter")

    target_idx = min(max(SEQUENCE_LEN + 6, 0), len(game) - 1)
    row = game.iloc[target_idx]
    before_game = all_rows[all_rows["game_date"] < row["game_date"]]
    season_start = pd.Timestamp(year=int(row["game_date"].year), month=1, day=1)
    season_before_game = before_game[before_game["game_date"] >= season_start]
    pitcher_career_history = before_game[before_game["pitcher"] == row["pitcher"]]
    batter_career_history = before_game[before_game["batter"] == row["batter"]]
    pitcher_season_history = season_before_game[
        season_before_game["pitcher"] == row["pitcher"]
    ]
    batter_season_history = season_before_game[
        season_before_game["batter"] == row["batter"]
    ]
    prior_game_rows = game.iloc[:target_idx]
    pitcher_prior = prior_game_rows[prior_game_rows["pitcher"] == row["pitcher"]]
    batter_prior = prior_game_rows[prior_game_rows["batter"] == row["batter"]]

    pitcher_one_hot = one_hot(row["pitcher"], pitcher_ids)
    batter_one_hot = one_hot(row["batter"], batter_ids)
    pitcher_career_static = pitcher_static(pitcher_career_history)
    pitcher_season_static = pitcher_static(pitcher_season_history)
    batter_career_static = batter_static(batter_career_history)
    batter_season_static = batter_static(batter_season_history)
    pitcher_stat_names = [
        *prefixed("career", PITCHER_STATIC_NAMES),
        *prefixed("season", PITCHER_STATIC_NAMES),
    ]
    batter_stat_names = [
        *prefixed("career", BATTER_STATIC_NAMES),
        *prefixed("season", BATTER_STATIC_NAMES),
    ]
    pitcher_static_values = np.concatenate(
        [pitcher_one_hot, pitcher_career_static, pitcher_season_static]
    )
    batter_static_values = np.concatenate(
        [batter_one_hot, batter_career_static, batter_season_static]
    )
    game_state_values = game_state(all_rows, game, row)
    pitch_sequence_values = sequence_from_rows(
        pitcher_prior,
        PITCH_SEQUENCE_NAMES,
        pitch_type_to_idx,
    )
    batter_sequence_values = sequence_from_rows(
        batter_prior,
        BATTER_SEQUENCE_NAMES,
        pitch_type_to_idx,
    )
    current_pitch_values = row_vector(row, CURRENT_PITCH_NAMES, pitch_type_to_idx)
    pitcher_one_hot_names = [f"pitcher_id_one_hot[{player_id}]" for player_id in pitcher_ids]
    batter_one_hot_names = [f"batter_id_one_hot[{player_id}]" for player_id in batter_ids]
    pitcher_static_model_names = [
        *pitcher_one_hot_names,
        *pitcher_stat_names,
    ]
    batter_static_model_names = [
        *batter_one_hot_names,
        *batter_stat_names,
    ]
    pitcher_lstm_context_names = [
        *pitcher_static_model_names,
        *batter_static_model_names,
        *GAME_STATE_NAMES,
    ]
    pitcher_lstm_context_values = np.concatenate(
        [pitcher_static_values, batter_static_values, game_state_values]
    )
    batter_lstm_context_names = [
        *pitcher_static_model_names,
        *batter_static_model_names,
        *GAME_STATE_NAMES,
        *CURRENT_PITCH_NAMES,
    ]
    batter_lstm_context_values = np.concatenate(
        [
            pitcher_static_values,
            batter_static_values,
            game_state_values,
            current_pitch_values,
        ]
    )

    pitcher_model = PitcherLSTM(
        pitcher_static_dim=len(pitcher_static_values),
        batter_static_dim=len(batter_static_values),
        game_state_dim=len(GAME_STATE_NAMES),
        pitch_sequence_dim=len(PITCH_SEQUENCE_NAMES),
        num_pitch_types=len(pitch_labels),
        num_zones=14,
    ).to(device)
    batter_model = BatterLSTM(
        pitcher_static_dim=len(pitcher_static_values),
        batter_static_dim=len(batter_static_values),
        game_state_dim=len(GAME_STATE_NAMES),
        pitch_input_dim=len(CURRENT_PITCH_NAMES),
        batter_sequence_dim=len(BATTER_SEQUENCE_NAMES),
        num_events=len(event_labels),
    ).to(device)
    pitcher_model.eval()
    batter_model.eval()

    with torch.no_grad():
        pitcher_prediction = pitcher_model(
            tensor(pitcher_static_values, device),
            tensor(batter_static_values, device),
            tensor(game_state_values, device),
            tensor(pitch_sequence_values, device, sequence=True),
        )
        batter_prediction = batter_model(
            tensor(pitcher_static_values, device),
            tensor(batter_static_values, device),
            tensor(game_state_values, device),
            tensor(current_pitch_values, device),
            tensor(batter_sequence_values, device, sequence=True),
        )

    predicted_pitch_idx = int(pitcher_prediction.pitch_type_logits.argmax(dim=-1).item())
    predicted_zone_idx = int(pitcher_prediction.zone_logits.argmax(dim=-1).item()) + 1
    predicted_event_idx = int(batter_prediction.event_logits.argmax(dim=-1).item())
    pitcher_cont = pitcher_prediction.continuous.squeeze(0).cpu().numpy()
    batter_cont = batter_prediction.continuous.squeeze(0).cpu().numpy()
    pitcher_actual = np.array([safe_num(row.get(name)) for name in PITCHER_ACTUAL_NAMES])
    batter_actual = np.array([safe_num(row.get(name)) for name in BATTER_ACTUAL_NAMES])

    print(f"Game loaded: {int(row['game_pk'])}")
    print(f"Pitcher: {row.get('pitcher_name')} ({int(row['pitcher'])})")
    print(f"Batter: {row.get('batter_name')} ({int(row['batter'])})")
    print(f"Actual pitch type: {row.get('pitch_type')}")
    print(f"Actual event: {row.get('events') if pd.notna(row.get('events')) else 'no_event'}")

    print_static_input(
        "Pitcher static input",
        "pitcher",
        int(row["pitcher"]),
        pitcher_one_hot,
        pitcher_stat_names,
        np.concatenate([pitcher_career_static, pitcher_season_static]),
    )
    print_static_input(
        "Current batter static input",
        "batter",
        int(row["batter"]),
        batter_one_hot,
        batter_stat_names,
        np.concatenate([batter_career_static, batter_season_static]),
    )
    print_named("Current game-state input", GAME_STATE_NAMES, game_state_values)
    print_named(
        "Current pitch input for batter",
        CURRENT_PITCH_NAMES,
        current_pitch_values,
    )
    print_lstm_layout(
        "Pitcher LSTM input at every pitch",
        pitcher_lstm_context_names,
        pitcher_lstm_context_values,
        PITCH_SEQUENCE_NAMES,
        pitch_sequence_values,
    )
    print_lstm_layout(
        "Batter LSTM input at every pitch",
        batter_lstm_context_names,
        batter_lstm_context_values,
        BATTER_SEQUENCE_NAMES,
        batter_sequence_values,
    )

    print("\nPitcher model output")
    print(f"  predicted pitch_type: {pitch_labels[predicted_pitch_idx]}")
    print(f"  predicted zone: {predicted_zone_idx}")
    for name, predicted, actual in zip(PITCHER_ACTUAL_NAMES, pitcher_cont, pitcher_actual):
        print(f"  {name}: predicted={predicted:.4f}, actual={actual:.4f}")

    actual_event = row.get("events") if pd.notna(row.get("events")) else "no_event"
    print("\nBatter model output")
    print(f"  predicted event: {event_labels[predicted_event_idx]}")
    print(f"  actual event: {actual_event}")
    for name, predicted, actual in zip(BATTER_ACTUAL_NAMES, batter_cont, batter_actual):
        print(f"  {name}: predicted={predicted:.4f}, actual={actual:.4f}")

    labels = [*PITCHER_ACTUAL_NAMES, *BATTER_ACTUAL_NAMES]
    predicted = np.concatenate([pitcher_cont, batter_cont])
    actual = np.concatenate([pitcher_actual, batter_actual])
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].bar(x, predicted, color="#3b82f6")
    axes[0].set_title("Predicted Values")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[1].bar(x, actual, color="#f97316")
    axes[1].set_title("Actual Statcast Values")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    fig.suptitle("Untrained Model Predictions vs Actual Values")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=150)
    print(f"\nSaved graph: {args.plot}")

    fig, ax = plt.subplots(figsize=(6, 7))
    actual_x = safe_num(row.get("plate_x"))
    actual_z = safe_num(row.get("plate_z"))
    predicted_x = float(pitcher_cont[PITCHER_ACTUAL_NAMES.index("plate_x")])
    predicted_z = float(pitcher_cont[PITCHER_ACTUAL_NAMES.index("plate_z")])
    ax.scatter(
        [actual_x],
        [actual_z],
        s=120,
        marker="o",
        color="#f97316",
        label="Actual pitch",
    )
    ax.scatter(
        [predicted_x],
        [predicted_z],
        s=120,
        marker="x",
        color="#3b82f6",
        label="Predicted pitch",
    )
    zone_left = -0.83
    zone_right = 0.83
    zone_bottom = 1.5
    zone_top = 3.5
    ax.plot(
        [zone_left, zone_right, zone_right, zone_left, zone_left],
        [zone_bottom, zone_bottom, zone_top, zone_top, zone_bottom],
        color="black",
        linewidth=1.2,
    )
    ax.axvline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(0.0, 5.0)
    ax.set_xlabel("plate_x")
    ax.set_ylabel("plate_z")
    ax.set_title("Predicted vs Actual Pitch Location")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.pitch_plot, dpi=150)
    print(f"Saved pitch location graph: {args.pitch_plot}")


if __name__ == "__main__":
    main()
