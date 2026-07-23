"""evaluate_models.py

Run best_pitcher.pt and best_batter.pt on 1000 games and produce a
full HTML report with interactive Plotly charts covering:

  Pitcher model
  -------------
  1.  Pitch-type breakdown (count + %)
  2.  Predicted vs actual pitch location scatter (all pitches)
  3.  Per-pitch-type average location heatmap (strike zone overlay)
  4.  Per-pitch-type average speed
  5.  Predicted vs actual continuous features (release_speed, plate_x,
      plate_z, pfx_x, pfx_z, release_spin_rate) — scatter + error dist.
  6.  Zone accuracy (predicted zone vs actual zone confusion matrix)

  Batter model
  ------------
  7.  Predicted vs actual exit velocity (launch_speed) scatter
  8.  Predicted vs actual launch angle scatter
  9.  Predicted vs actual hit distance scatter
  10. Predicted vs actual estimated wOBA scatter
  11. Batter continuous feature error distributions
  12. Event classification accuracy (confusion matrix)
  13. Hit breakdown — single / double / triple / HR counts
  14. Per-hit-type average exit velo, launch angle, distance

Usage
-----
  python evaluate_models.py
  python evaluate_models.py --num-games 500 --device cuda
  python evaluate_models.py --output report.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseball_data_loader import BaseballTrainingDataLoader
from baseball_models import BatterLSTM, PitcherLSTM
from classs_test import (
    BATTER_SEQUENCE_NAMES,
    CURRENT_PITCH_NAMES,
    GAME_STATE_NAMES,
    PITCH_SEQUENCE_NAMES,
    batter_static,
    pitch_type_maps,
    pitcher_static,
    row_vector,
    safe_num,
    sequence_from_rows,
)

EXTRA_PLAYER_SLOTS = 10_000


def ensure_one_hot_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for role in ("pitcher", "batter"):
        idx_col   = f"{role}_one_hot_index"
        width_col = f"{role}_one_hot_width"
        needs = (
            idx_col   not in out.columns
            or width_col not in out.columns
            or pd.to_numeric(out.get(width_col), errors="coerce").dropna().empty
        )
        if needs:
            ids = (pd.to_numeric(out[role], errors="coerce")
                   .dropna().astype(int).drop_duplicates().sort_values().tolist())
            id_map = {pid: i for i, pid in enumerate(ids)}
            out[idx_col] = (
                pd.to_numeric(out[role], errors="coerce")
                .map(lambda v, m=id_map: m.get(int(v), -1) if pd.notna(v) else -1)
                .astype("int32")
            )
            out[width_col] = len(ids) + EXTRA_PLAYER_SLOTS
    return out


def one_hot_from_index(index: int, width: int) -> np.ndarray:
    v = np.zeros(width, dtype=np.float32)
    if 0 <= index < width:
        v[index] = 1.0
    return v


def label_maps(frame: pd.DataFrame) -> tuple[dict, list, dict, list]:
    pitch_type_to_idx, pitch_labels = pitch_type_maps(frame)
    event_labels = sorted(frame["events"].fillna("no_event").astype(str).unique().tolist())
    event_to_idx = {lbl: i for i, lbl in enumerate(event_labels)}
    return pitch_type_to_idx, pitch_labels, event_to_idx, event_labels


class FrameIndex:
    """O(1) lookups over the full training frame with cached series standing."""

    def __init__(self, frame: pd.DataFrame) -> None:
        print("[index] Building frame index ...", flush=True)
        self.frame  = frame
        self._empty = frame.iloc[0:0]

        self.by_pitcher: dict = {}
        self.by_batter:  dict = {}
        for pid, grp in frame.groupby("pitcher", sort=False):
            self.by_pitcher[pid] = grp.sort_values("game_date")
        for bid, grp in frame.groupby("batter", sort=False):
            self.by_batter[bid] = grp.sort_values("game_date")

        self.by_game: dict = {}
        for gid, grp in frame.groupby("game_pk", sort=False):
            self.by_game[gid] = grp.sort_index()

        self._by_matchup: dict = {}
        if {"home_team", "away_team", "game_date"}.issubset(frame.columns):
            for (ht, at), grp in frame.groupby(["home_team", "away_team"], sort=False):
                self._by_matchup[(str(ht), str(at))] = grp.sort_values("game_date")

        self._series_cache: dict = {}
        print(f"[index] Done -- {len(self.by_pitcher)} pitchers, "
              f"{len(self.by_batter)} batters, {len(self.by_game)} games.", flush=True)

    def pitcher_before(self, pid, cutoff):
        df = self.by_pitcher.get(pid)
        if df is None or df.empty:
            return self._empty
        return df.loc[pd.to_datetime(df["game_date"], errors="coerce") < cutoff]

    def batter_before(self, bid, cutoff):
        df = self.by_batter.get(bid)
        if df is None or df.empty:
            return self._empty
        return df.loc[pd.to_datetime(df["game_date"], errors="coerce") < cutoff]

    def game_rows(self, game_pk):
        return self.by_game.get(game_pk, self._empty)

    def series_standing(self, home_team, away_team, game_date):
        key = (home_team, away_team, str(game_date.date()))
        if key in self._series_cache:
            return self._series_cache[key]
        lower = game_date - pd.Timedelta(days=10)
        frames = []
        for k in [(home_team, away_team), (away_team, home_team)]:
            df = self._by_matchup.get(k)
            if df is not None and not df.empty:
                dates = pd.to_datetime(df["game_date"], errors="coerce")
                frames.append(df.loc[(dates < game_date) & (dates >= lower)])
        if not frames:
            self._series_cache[key] = (0.0, 0.0)
            return (0.0, 0.0)
        same = pd.concat(frames).sort_values(["game_date", "at_bat_number", "pitch_number"])
        finals = same.groupby("game_pk").tail(1)
        hw = aw = 0
        for _, g in finals.iterrows():
            hs = safe_num(g.get("home_score"))
            as_ = safe_num(g.get("away_score"))
            if hs == as_:
                continue
            winner = g["home_team"] if hs > as_ else g["away_team"]
            if winner == home_team:
                hw += 1
            elif winner == away_team:
                aw += 1
        result = (float(hw), float(aw))
        self._series_cache[key] = result
        return result


def fast_game_state(row: pd.Series, prior_pa_rows: pd.DataFrame, index: FrameIndex) -> np.ndarray:
    descs = prior_pa_rows.get("description", pd.Series(dtype="string")).fillna("")
    fouls = float(descs.str.contains("foul", case=False, regex=False).sum())
    home_team = str(row.get("home_team", ""))
    away_team = str(row.get("away_team", ""))
    game_date = row["game_date"]
    if pd.notna(game_date) and home_team and away_team:
        home_wins, away_wins = index.series_standing(home_team, away_team, game_date)
    else:
        home_wins, away_wins = 0.0, 0.0
    return np.array([
        safe_num(row.get("balls")),
        safe_num(row.get("strikes")),
        fouls,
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
    ], dtype=np.float32)

ARTIFACTS_DIR = Path("artifacts") / "players"
DEFAULT_NUM_GAMES = 1000
SEQUENCE_LEN = 8


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_models(
    artifacts_dir: Path,
    first_samples: dict[str, torch.Tensor],
    pitch_labels: list[str],
    event_labels: list[str],
    device: torch.device,
) -> tuple[PitcherLSTM, BatterLSTM]:
    pitcher_model = PitcherLSTM(
        pitcher_static_dim=first_samples["pitcher_static"].shape[1],
        batter_static_dim=first_samples["batter_static"].shape[1],
        game_state_dim=len(GAME_STATE_NAMES),
        pitch_sequence_dim=len(PITCH_SEQUENCE_NAMES),
        num_pitch_types=len(pitch_labels),
        num_zones=14,
    ).to(device)

    batter_model = BatterLSTM(
        pitcher_static_dim=first_samples["pitcher_static"].shape[1],
        batter_static_dim=first_samples["batter_static"].shape[1],
        game_state_dim=len(GAME_STATE_NAMES),
        pitch_input_dim=len(CURRENT_PITCH_NAMES),
        batter_sequence_dim=len(BATTER_SEQUENCE_NAMES),
        num_events=len(event_labels),
    ).to(device)

    p_ckpt = torch.load(artifacts_dir / "best_pitcher.pt", map_location=device)
    b_ckpt = torch.load(artifacts_dir / "best_batter.pt",  map_location=device)
    pitcher_model.load_state_dict(p_ckpt["model_state"])
    batter_model.load_state_dict(b_ckpt["model_state"])
    pitcher_model.eval()
    batter_model.eval()

    p_epoch = p_ckpt.get("epoch", "?")
    p_val   = p_ckpt.get("val_loss", float("nan"))
    b_epoch = b_ckpt.get("epoch", "?")
    b_val   = b_ckpt.get("val_loss", float("nan"))
    print(f"[load] pitcher  epoch={p_epoch}  val_loss={p_val:.4f}")
    print(f"[load] batter   epoch={b_epoch}  val_loss={b_val:.4f}")
    return pitcher_model, batter_model, p_epoch, p_val, b_epoch, b_val


# ---------------------------------------------------------------------------
# Inference over selected games
# ---------------------------------------------------------------------------

def run_inference(
    frame: pd.DataFrame,
    game_ids: list[int],
    pitcher_model: PitcherLSTM,
    batter_model: BatterLSTM,
    pitch_type_to_idx: dict[str, int],
    pitch_labels: list[str],
    event_to_idx: dict[str, int],
    event_labels: list[str],
    index: FrameIndex,
    device: torch.device,
    batch_size: int = 512,
) -> pd.DataFrame:
    """Return a flat DataFrame with one row per pitch, containing both
    actual values and model predictions."""

    game_frame = frame[frame["game_pk"].isin(set(game_ids))].copy()
    rows_df    = game_frame.dropna(subset=["pitch_type"]).reset_index()

    pitcher_width = int(pd.to_numeric(rows_df["pitcher_one_hot_width"], errors="coerce").max())
    batter_width  = int(pd.to_numeric(rows_df["batter_one_hot_width"],  errors="coerce").max())

    records = []
    print(f"[eval] Running inference on {len(rows_df):,} pitches across {len(game_ids)} games ...")

    for chunk_start in range(0, len(rows_df), batch_size):
        chunk = rows_df.iloc[chunk_start : chunk_start + batch_size]

        pitcher_static_list, batter_static_list = [], []
        game_state_list, pitch_seq_list, batter_seq_list, current_pitch_list = [], [], [], []

        for _, row in chunk.iterrows():
            orig_idx   = row["index"]
            game_date  = row["game_date"]
            pitcher_id = row["pitcher"]
            batter_id  = row["batter"]
            game_pk    = row["game_pk"]
            season_start = pd.Timestamp(year=int(game_date.year), month=1, day=1)

            pc_all = index.pitcher_before(pitcher_id, game_date)
            bc_all = index.batter_before(batter_id,  game_date)
            ps = pc_all.loc[pd.to_datetime(pc_all["game_date"], errors="coerce") >= season_start]
            bs = bc_all.loc[pd.to_datetime(bc_all["game_date"], errors="coerce") >= season_start]

            ph = one_hot_from_index(int(row.get("pitcher_one_hot_index", -1)), pitcher_width)
            bh = one_hot_from_index(int(row.get("batter_one_hot_index",  -1)), batter_width)

            p_stats = np.concatenate([pitcher_static(pc_all), pitcher_static(ps)])
            b_stats = np.concatenate([batter_static(bc_all),  batter_static(bs)])
            pitcher_static_list.append(np.concatenate([ph, p_stats]))
            batter_static_list.append( np.concatenate([bh, b_stats]))

            cur_game    = index.game_rows(game_pk)
            prior_rows  = cur_game.loc[cur_game.index < orig_idx]
            pitch_prior = prior_rows[prior_rows["pitcher"] == pitcher_id]
            bat_prior   = prior_rows[prior_rows["batter"]  == batter_id]

            at_bat   = row.get("at_bat_number")
            pitch_n  = safe_num(row.get("pitch_number"))
            if at_bat is not None and "at_bat_number" in cur_game.columns:
                prior_pa = cur_game.loc[
                    (cur_game["at_bat_number"] == at_bat)
                    & (pd.to_numeric(cur_game.get("pitch_number", pd.Series()), errors="coerce") < pitch_n)
                ]
            else:
                prior_pa = cur_game.iloc[0:0]

            game_state_list.append(fast_game_state(row, prior_pa, index))
            pitch_seq_list.append(sequence_from_rows(pitch_prior, PITCH_SEQUENCE_NAMES, pitch_type_to_idx))
            batter_seq_list.append(sequence_from_rows(bat_prior,  BATTER_SEQUENCE_NAMES, pitch_type_to_idx))
            current_pitch_list.append(row_vector(row, CURRENT_PITCH_NAMES, pitch_type_to_idx))

        def t(lst): return torch.tensor(np.asarray(lst), dtype=torch.float32, device=device)

        pitcher_static_t  = t(pitcher_static_list)
        batter_static_t   = t(batter_static_list)
        game_state_t      = t(game_state_list)
        pitch_seq_t       = t(pitch_seq_list)
        batter_seq_t      = t(batter_seq_list)
        current_pitch_t   = t(current_pitch_list)

        with torch.no_grad():
            p_pred = pitcher_model(pitcher_static_t, batter_static_t, game_state_t, pitch_seq_t)
            b_pred = batter_model( pitcher_static_t, batter_static_t, game_state_t, current_pitch_t, batter_seq_t)

        pred_pitch_idx = p_pred.pitch_type_logits.argmax(dim=-1).cpu().numpy()
        pred_zone_idx  = p_pred.zone_logits.argmax(dim=-1).cpu().numpy() + 1
        pred_event_idx = b_pred.event_logits.argmax(dim=-1).cpu().numpy()
        p_cont = p_pred.continuous.cpu().numpy()
        b_cont = b_pred.continuous.cpu().numpy()

        for i, (_, row) in enumerate(chunk.iterrows()):
            rec = {
                "game_pk":          row["game_pk"],
                "pitcher":          row["pitcher"],
                "batter":           row["batter"],
                # actuals
                "actual_pitch_type": str(row["pitch_type"]),
                "actual_zone":       safe_num(row.get("zone")),
                "actual_plate_x":    safe_num(row.get("plate_x")),
                "actual_plate_z":    safe_num(row.get("plate_z")),
                "actual_release_speed":    safe_num(row.get("release_speed")),
                "actual_pfx_x":      safe_num(row.get("pfx_x")),
                "actual_pfx_z":      safe_num(row.get("pfx_z")),
                "actual_spin_rate":  safe_num(row.get("release_spin_rate")),
                "actual_launch_speed":   safe_num(row.get("launch_speed")),
                "actual_launch_angle":   safe_num(row.get("launch_angle")),
                "actual_hit_distance":   safe_num(row.get("hit_distance_sc")),
                "actual_woba":       safe_num(row.get("estimated_woba_using_speedangle")),
                "actual_event":      str(row["events"]) if pd.notna(row.get("events")) else "no_event",
                # pitcher predictions
                "pred_pitch_type":   pitch_labels[pred_pitch_idx[i]],
                "pred_zone":         int(pred_zone_idx[i]),
                "pred_plate_x":      float(p_cont[i, PitcherLSTM.continuous_outputs.index("plate_x")]),
                "pred_plate_z":      float(p_cont[i, PitcherLSTM.continuous_outputs.index("plate_z")]),
                "pred_release_speed": float(p_cont[i, PitcherLSTM.continuous_outputs.index("release_speed")]),
                "pred_pfx_x":        float(p_cont[i, PitcherLSTM.continuous_outputs.index("pfx_x")]),
                "pred_pfx_z":        float(p_cont[i, PitcherLSTM.continuous_outputs.index("pfx_z")]),
                "pred_spin_rate":    float(p_cont[i, PitcherLSTM.continuous_outputs.index("release_spin_rate")]),
                # batter predictions
                "pred_event":        event_labels[pred_event_idx[i]],
                "pred_launch_speed": float(b_cont[i, BatterLSTM.continuous_outputs.index("launch_speed")]),
                "pred_launch_angle": float(b_cont[i, BatterLSTM.continuous_outputs.index("launch_angle")]),
                "pred_hit_distance": float(b_cont[i, BatterLSTM.continuous_outputs.index("hit_distance_sc")]),
                "pred_woba":         float(b_cont[i, BatterLSTM.continuous_outputs.index("estimated_woba_using_speedangle")]),
            }
            records.append(rec)

        if (chunk_start // batch_size) % 5 == 0:
            pct = min(100, int(100 * chunk_start / len(rows_df)))
            print(f"  {pct}% ({chunk_start:,}/{len(rows_df):,})", flush=True)

    print("[eval] Inference complete.")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

STRIKE_ZONE_SHAPE = dict(
    type="rect", x0=-0.83, x1=0.83, y0=1.5, y1=3.5,
    line=dict(color="white", width=2), fillcolor="rgba(0,0,0,0)",
    layer="above",
)

def build_report(df: pd.DataFrame, p_epoch, p_val, b_epoch, b_val) -> str:
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        from plotly.subplots import make_subplots
        import plotly.io as pio
    except ImportError:
        raise ImportError("pip install plotly")

    figs_html = []

    def section(title: str) -> str:
        return f'<h2 class="section-title">{title}</h2>'

    def fig_html(fig, title="", height=600) -> str:
        fig.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#161b22",
            font=dict(family="'IBM Plex Mono', monospace", color="#c9d1d9", size=13),
            title=dict(text=title, font=dict(size=16, color="#58a6ff")),
            margin=dict(l=70, r=40, t=80, b=70),
            height=height,
            autosize=True,
        )
        fig.update_xaxes(gridcolor="#21262d", zerolinecolor="#30363d", tickfont=dict(size=12))
        fig.update_yaxes(gridcolor="#21262d", zerolinecolor="#30363d", tickfont=dict(size=12))
        return pio.to_html(fig, full_html=False, include_plotlyjs=False,
                           div_id=None, config={"responsive": True})

    palette = px.colors.qualitative.Bold

    # ── 1. Pitch-type breakdown ──────────────────────────────────────────
    pt_counts = df["actual_pitch_type"].value_counts().reset_index()
    pt_counts.columns = ["pitch_type", "count"]
    pt_counts["pct"] = (pt_counts["count"] / pt_counts["count"].sum() * 100).round(1)
    fig1 = go.Figure(go.Bar(
        x=pt_counts["pitch_type"], y=pt_counts["count"],
        text=pt_counts["pct"].astype(str) + "%",
        textposition="outside",
        marker_color=palette[:len(pt_counts)],
    ))
    figs_html.append(section("1 · Pitch-Type Breakdown"))
    figs_html.append(fig_html(fig1, "Pitch Types Thrown (1 000 games)"))

    # ── 2. Predicted vs actual pitch location ───────────────────────────
    sample = df.sample(min(4000, len(df)), random_state=42)
    fig2 = make_subplots(1, 2, subplot_titles=["Actual Location", "Predicted Location"])
    for col_idx, (xcol, zcol, label) in enumerate([
        ("actual_plate_x", "actual_plate_z", "Actual"),
        ("pred_plate_x",   "pred_plate_z",   "Predicted"),
    ], start=1):
        fig2.add_trace(go.Scatter(
            x=sample[xcol], y=sample[zcol],
            mode="markers",
            marker=dict(size=3, opacity=0.35, color="#58a6ff" if label == "Actual" else "#f78166"),
            name=label,
        ), row=1, col=col_idx)
        for shape in [STRIKE_ZONE_SHAPE]:
            fig2.add_shape(**shape, row=1, col=col_idx)
    fig2.update_xaxes(range=[-2.5, 2.5])
    fig2.update_yaxes(range=[0, 5])
    figs_html.append(section("2 · Pitch Location — Actual vs Predicted"))
    figs_html.append(fig_html(fig2, "Pitch Location (sample of 4 000 pitches)", height=700))

    # ── 3. Per-pitch-type average location ──────────────────────────────
    loc_by_type = df.groupby("actual_pitch_type")[["actual_plate_x", "actual_plate_z"]].mean().reset_index()
    fig3 = go.Figure()
    for i, row in loc_by_type.iterrows():
        fig3.add_trace(go.Scatter(
            x=[row["actual_plate_x"]], y=[row["actual_plate_z"]],
            mode="markers+text",
            marker=dict(size=14, color=palette[i % len(palette)]),
            text=[row["actual_pitch_type"]],
            textposition="top center",
            name=row["actual_pitch_type"],
        ))
    fig3.add_shape(**STRIKE_ZONE_SHAPE)
    fig3.update_xaxes(range=[-2.5, 2.5], title="plate_x")
    fig3.update_yaxes(range=[0, 5],      title="plate_z")
    figs_html.append(section("3 · Average Location per Pitch Type"))
    figs_html.append(fig_html(fig3, "Mean Plate Location by Pitch Type"))

    # ── 4. Per-pitch-type average speed ─────────────────────────────────
    spd = df.groupby("actual_pitch_type")["actual_release_speed"].mean().sort_values(ascending=False).reset_index()
    fig4 = go.Figure(go.Bar(
        x=spd["actual_pitch_type"], y=spd["actual_release_speed"],
        text=spd["actual_release_speed"].round(1).astype(str) + " mph",
        textposition="outside",
        marker_color=palette[:len(spd)],
    ))
    fig4.update_yaxes(title="mph")
    figs_html.append(section("4 · Average Speed per Pitch Type"))
    figs_html.append(fig_html(fig4, "Average Release Speed by Pitch Type"))

    # ── 5. Pitcher continuous features: scatter + error dist ─────────────
    pitcher_feats = [
        ("actual_release_speed", "pred_release_speed", "Release Speed (mph)"),
        ("actual_plate_x",       "pred_plate_x",       "Plate X (ft)"),
        ("actual_plate_z",       "pred_plate_z",       "Plate Z (ft)"),
        ("actual_pfx_x",         "pred_pfx_x",         "pfx_x (in)"),
        ("actual_pfx_z",         "pred_pfx_z",         "pfx_z (in)"),
        ("actual_spin_rate",     "pred_spin_rate",      "Spin Rate (rpm)"),
    ]
    figs_html.append(section("5 · Pitcher Continuous Feature Accuracy"))
    for act_col, pred_col, label in pitcher_feats:
        sub = df[[act_col, pred_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if sub.empty:
            continue
        err = sub[pred_col] - sub[act_col]
        mae = err.abs().mean()
        rmse = np.sqrt((err**2).mean())

        fig = make_subplots(1, 2,
            subplot_titles=[f"Scatter: {label}", f"Error Distribution (MAE={mae:.2f} RMSE={rmse:.2f})"])
        lim = [sub[[act_col, pred_col]].min().min(), sub[[act_col, pred_col]].max().max()]
        fig.add_trace(go.Scatter(
            x=sub[act_col], y=sub[pred_col],
            mode="markers", marker=dict(size=3, opacity=0.3, color="#58a6ff"),
            name="pitches",
        ), row=1, col=1)
        fig.add_shape(type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1],
                      line=dict(color="#f78166", dash="dash"), row=1, col=1)
        fig.add_trace(go.Histogram(
            x=err, nbinsx=60, marker_color="#3fb950", opacity=0.8, name="error",
        ), row=1, col=2)
        fig.add_vline(x=0, line_color="#f78166", line_dash="dash", row=1, col=2)
        figs_html.append(fig_html(fig, label, height=700))

    # ── 6. Zone accuracy ─────────────────────────────────────────────────
    zones = df[["actual_zone", "pred_zone"]].dropna()
    zones = zones[(zones["actual_zone"] > 0) & (zones["actual_zone"] <= 14)
                & (zones["pred_zone"]   > 0) & (zones["pred_zone"]   <= 14)]
    zone_labels = [str(i) for i in range(1, 15)]
    conf = pd.crosstab(
        zones["actual_zone"].astype(int).astype(str),
        zones["pred_zone"].astype(int).astype(str),
    ).reindex(index=zone_labels, columns=zone_labels, fill_value=0)
    correct = int(np.diag(conf.values).sum())
    total   = int(conf.values.sum())
    acc     = correct / max(total, 1) * 100
    fig6 = go.Figure(go.Heatmap(
        z=conf.values, x=zone_labels, y=zone_labels,
        colorscale="Blues", showscale=True,
        text=conf.values, texttemplate="%{text}",
    ))
    fig6.update_xaxes(title="Predicted Zone")
    fig6.update_yaxes(title="Actual Zone", autorange="reversed")
    figs_html.append(section("6 · Zone Accuracy"))
    figs_html.append(fig_html(fig6, f"Zone Confusion Matrix  (accuracy={acc:.1f}%)", height=700))

    # ── 7-10. Batter continuous features ────────────────────────────────
    batter_feats = [
        ("actual_launch_speed", "pred_launch_speed", "Exit Velocity (mph)"),
        ("actual_launch_angle", "pred_launch_angle", "Launch Angle (deg)"),
        ("actual_hit_distance", "pred_hit_distance", "Hit Distance (ft)"),
        ("actual_woba",         "pred_woba",         "Estimated wOBA"),
    ]
    figs_html.append(section("7–10 · Batter Model — Continuous Feature Accuracy"))
    for act_col, pred_col, label in batter_feats:
        sub = df[[act_col, pred_col]].replace([np.inf, -np.inf], np.nan).dropna()
        sub = sub[(sub[act_col] != 0) | (sub[pred_col] != 0)]
        if sub.empty:
            continue
        err  = sub[pred_col] - sub[act_col]
        mae  = err.abs().mean()
        rmse = np.sqrt((err**2).mean())
        lim  = [sub[[act_col, pred_col]].min().min(), sub[[act_col, pred_col]].max().max()]
        fig = make_subplots(1, 2,
            subplot_titles=[f"Scatter: {label}", f"Error Distribution (MAE={mae:.2f} RMSE={rmse:.2f})"])
        fig.add_trace(go.Scatter(
            x=sub[act_col], y=sub[pred_col],
            mode="markers", marker=dict(size=3, opacity=0.3, color="#d2a8ff"),
            name="pitches",
        ), row=1, col=1)
        fig.add_shape(type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1],
                      line=dict(color="#f78166", dash="dash"), row=1, col=1)
        fig.add_trace(go.Histogram(
            x=err, nbinsx=60, marker_color="#79c0ff", opacity=0.8, name="error",
        ), row=1, col=2)
        fig.add_vline(x=0, line_color="#f78166", line_dash="dash", row=1, col=2)
        figs_html.append(fig_html(fig, label, height=700))

    # ── 11. Event classification ─────────────────────────────────────────
    ev_df = df[["actual_event", "pred_event"]].dropna()
    top_events = ev_df["actual_event"].value_counts().head(15).index.tolist()
    ev_df = ev_df[ev_df["actual_event"].isin(top_events) & ev_df["pred_event"].isin(top_events)]
    ev_conf = pd.crosstab(ev_df["actual_event"], ev_df["pred_event"]).reindex(
        index=top_events, columns=top_events, fill_value=0)
    ev_acc = int(np.diag(ev_conf.values).sum()) / max(int(ev_conf.values.sum()), 1) * 100
    fig11 = go.Figure(go.Heatmap(
        z=ev_conf.values, x=top_events, y=top_events,
        colorscale="Viridis", showscale=True,
        text=ev_conf.values, texttemplate="%{text}",
    ))
    fig11.update_xaxes(title="Predicted Event", tickangle=35)
    fig11.update_yaxes(title="Actual Event", autorange="reversed")
    figs_html.append(section("11 · Event Classification"))
    figs_html.append(fig_html(fig11, f"Event Confusion Matrix (top-15 events, accuracy={ev_acc:.1f}%)", height=800))

    # ── 12. Hit breakdown ────────────────────────────────────────────────
    hit_events = ["single", "double", "triple", "home_run"]
    hits = df[df["actual_event"].isin(hit_events)].copy()
    hit_counts = hits["actual_event"].value_counts().reindex(hit_events, fill_value=0).reset_index()
    hit_counts.columns = ["hit_type", "count"]
    fig12a = go.Figure(go.Bar(
        x=hit_counts["hit_type"], y=hit_counts["count"],
        text=hit_counts["count"], textposition="outside",
        marker_color=["#3fb950", "#58a6ff", "#d2a8ff", "#f78166"],
    ))
    figs_html.append(section("12 · Hit Analysis"))
    figs_html.append(fig_html(fig12a, "Hit Breakdown (singles / doubles / triples / HRs)"))

    if not hits.empty:
        hit_stats = hits.groupby("actual_event").agg(
            avg_exit_velo=("actual_launch_speed", "mean"),
            avg_launch_angle=("actual_launch_angle", "mean"),
            avg_distance=("actual_hit_distance", "mean"),
            avg_woba=("actual_woba", "mean"),
            count=("actual_event", "count"),
        ).reindex(hit_events).reset_index()
        hit_stats.columns = ["Hit Type", "Avg EV (mph)", "Avg LA (deg)", "Avg Dist (ft)", "Avg wOBA", "Count"]

        # EV / LA / Distance bar charts
        for col, title, color in [
            ("Avg EV (mph)",   "Average Exit Velocity by Hit Type",   "#3fb950"),
            ("Avg LA (deg)",   "Average Launch Angle by Hit Type",    "#58a6ff"),
            ("Avg Dist (ft)",  "Average Hit Distance by Hit Type",    "#d2a8ff"),
        ]:
            sub = hit_stats.dropna(subset=[col])
            figx = go.Figure(go.Bar(
                x=sub["Hit Type"], y=sub[col].round(1),
                text=sub[col].round(1), textposition="outside",
                marker_color=color,
            ))
            figx.update_yaxes(title=col)
            figs_html.append(fig_html(figx, title))

        # EV vs Launch angle coloured by hit type
        hits_clean = hits.dropna(subset=["actual_launch_speed", "actual_launch_angle"])
        if not hits_clean.empty:
            color_map = {"single": "#3fb950", "double": "#58a6ff",
                         "triple": "#d2a8ff", "home_run": "#f78166"}
            fig_ev = go.Figure()
            for ht in hit_events:
                sub = hits_clean[hits_clean["actual_event"] == ht]
                if sub.empty:
                    continue
                fig_ev.add_trace(go.Scatter(
                    x=sub["actual_launch_angle"], y=sub["actual_launch_speed"],
                    mode="markers",
                    marker=dict(size=4, opacity=0.5, color=color_map.get(ht, "#fff")),
                    name=ht,
                ))
            fig_ev.update_xaxes(title="Launch Angle (deg)")
            fig_ev.update_yaxes(title="Exit Velocity (mph)")
            figs_html.append(fig_html(fig_ev, "Exit Velocity vs Launch Angle by Hit Type", height=650))

    # ── Assemble HTML ────────────────────────────────────────────────────
    body = "\n".join(figs_html)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Baseball Model Evaluation</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;500&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  :root {{
    --bg: #0d1117; --surface: #161b22; --border: #21262d;
    --accent: #58a6ff; --accent2: #3fb950; --warn: #f78166;
    --text: #c9d1d9; --muted: #6e7681;
    --mono: 'IBM Plex Mono', monospace;
    --sans: 'IBM Plex Sans', sans-serif;
  }}
  body {{ background: var(--bg); color: var(--text); font-family: var(--sans); }}
  header {{
    padding: 48px 56px 32px;
    border-bottom: 1px solid var(--border);
    background: linear-gradient(135deg, #0d1117 60%, #161b2280);
  }}
  header h1 {{
    font-family: var(--mono); font-size: 2rem; font-weight: 600;
    color: var(--accent); letter-spacing: -0.02em;
  }}
  header p {{ color: var(--muted); font-size: 0.9rem; margin-top: 8px; font-family: var(--mono); }}
  .meta-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;
    margin: 28px 0 0;
  }}
  .meta-card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 14px 18px;
  }}
  .meta-card .label {{ font-size: 0.7rem; color: var(--muted); font-family: var(--mono); text-transform: uppercase; letter-spacing: .08em; }}
  .meta-card .value {{ font-size: 1.25rem; font-weight: 600; font-family: var(--mono); color: var(--accent); margin-top: 4px; }}
  main {{ max-width: 100%; margin: 0; padding: 40px 56px; }}
  .section-title {{
    font-family: var(--mono); font-size: 1rem; font-weight: 600;
    color: var(--accent2); border-left: 3px solid var(--accent2);
    padding-left: 12px; margin: 56px 0 20px;
    text-transform: uppercase; letter-spacing: .06em;
  }}
  .plotly-graph-div {{ border-radius: 10px; overflow: hidden; border: 1px solid var(--border); width: 100% !important; }}
  .js-plotly-plot, .plotly {{ width: 100% !important; }}
</style>
</head>
<body>
<header>
  <h1>&#9917; Baseball Model Evaluation</h1>
  <p>Pitcher + Batter LSTM · {len(df):,} pitches · 1 000 games</p>
  <div class="meta-grid">
    <div class="meta-card"><div class="label">Pitcher checkpoint</div><div class="value">Epoch {p_epoch}</div></div>
    <div class="meta-card"><div class="label">Pitcher val loss</div><div class="value">{p_val:.4f}</div></div>
    <div class="meta-card"><div class="label">Batter checkpoint</div><div class="value">Epoch {b_epoch}</div></div>
    <div class="meta-card"><div class="label">Batter val loss</div><div class="value">{b_val:.4f}</div></div>
  </div>
</header>
<main>
{body}
</main>
</body>
</html>"""
    return html


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained pitcher/batter models and produce an HTML report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num-games",     type=int,  default=DEFAULT_NUM_GAMES)
    parser.add_argument("--device",        default="cpu")
    parser.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    parser.add_argument("--output",        default="evaluation_report.html")
    parser.add_argument("--batch-size",    type=int,  default=512,
                        help="Inference mini-batch size (rows, not games).")
    parser.add_argument("--random-state",  type=int,  default=42)
    parser.add_argument("--port",          type=int,  default=8000,
                        help="Port for the local HTTP server.")
    parser.add_argument("--no-serve",      action="store_true",
                        help="Write the HTML file but do not start a server.")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")

    artifacts_dir = Path(args.artifacts_dir)
    csv_path = Path(args.output).with_suffix(".csv")

    # ── If the CSV already exists, skip inference entirely ───────────────
    if csv_path.exists():
        print(f"[eval] Found existing results at {csv_path} — skipping inference.")
        results = pd.read_csv(csv_path)
        print(f"[eval] Loaded {len(results):,} rows from CSV.")
        # Read checkpoint metadata from the saved .pt files for the header cards
        try:
            p_ckpt = torch.load(artifacts_dir / "best_pitcher.pt", map_location="cpu")
            b_ckpt = torch.load(artifacts_dir / "best_batter.pt",  map_location="cpu")
            p_epoch = p_ckpt.get("epoch", "?")
            p_val   = p_ckpt.get("val_loss", float("nan"))
            b_epoch = b_ckpt.get("epoch", "?")
            b_val   = b_ckpt.get("val_loss", float("nan"))
        except Exception:
            p_epoch = b_epoch = "?"
            p_val   = b_val   = float("nan")
    else:
        # ── Load data ────────────────────────────────────────────────────
        loader = BaseballTrainingDataLoader(
            device=args.device,
            num_games=args.num_games,
            source="pitcher",
            batch_size=args.num_games,
            shuffle=True,
            random_state=args.random_state,
            auto_update=False,
        )
        print("[eval] Loading training frame ...")
        frame = ensure_one_hot_metadata(loader.load_training_frame(auto_update=False))
        pitch_type_to_idx, pitch_labels, event_to_idx, event_labels = label_maps(frame)

        all_games = (
            pd.to_numeric(frame["game_pk"], errors="coerce")
            .dropna().astype(int).drop_duplicates()
        )
        n = min(args.num_games, len(all_games))
        game_ids = all_games.sample(n=n, random_state=args.random_state).tolist()
        print(f"[eval] Selected {len(game_ids)} games.")

        index = FrameIndex(frame)

        probe_frame  = frame[frame["game_pk"] == game_ids[0]].head(8)
        pitcher_width = int(pd.to_numeric(frame["pitcher_one_hot_width"], errors="coerce").max())
        batter_width  = int(pd.to_numeric(frame["batter_one_hot_width"],  errors="coerce").max())

        dummy_row    = probe_frame.iloc[0]
        game_date    = dummy_row["game_date"]
        season_start = pd.Timestamp(year=int(game_date.year), month=1, day=1)
        pc_all = index.pitcher_before(dummy_row["pitcher"], game_date)
        bc_all = index.batter_before( dummy_row["batter"],  game_date)
        ps = pc_all.loc[pd.to_datetime(pc_all["game_date"], errors="coerce") >= season_start]
        bs = bc_all.loc[pd.to_datetime(bc_all["game_date"], errors="coerce") >= season_start]
        ph = one_hot_from_index(int(dummy_row.get("pitcher_one_hot_index", -1)), pitcher_width)
        bh = one_hot_from_index(int(dummy_row.get("batter_one_hot_index",  -1)), batter_width)
        p_stat_vec = np.concatenate([ph, pitcher_static(pc_all), pitcher_static(ps)])
        b_stat_vec = np.concatenate([bh, batter_static(bc_all),  batter_static(bs)])

        first_samples = {
            "pitcher_static": torch.zeros(1, len(p_stat_vec)),
            "batter_static":  torch.zeros(1, len(b_stat_vec)),
        }

        pitcher_model, batter_model, p_epoch, p_val, b_epoch, b_val = load_models(
            artifacts_dir, first_samples, pitch_labels, event_labels, device,
        )

        results = run_inference(
            frame, game_ids,
            pitcher_model, batter_model,
            pitch_type_to_idx, pitch_labels,
            event_to_idx, event_labels,
            index, device,
            batch_size=args.batch_size,
        )

        results.to_csv(csv_path, index=False)
        print(f"[eval] Raw results saved to {csv_path}")

    # ── Build and write report ───────────────────────────────────────────
    print("[eval] Building HTML report ...")
    html = build_report(results, p_epoch, p_val, b_epoch, b_val)
    out_path = Path(args.output)
    out_path.write_text(html, encoding="utf-8")
    print(f"[eval] Report saved to {out_path}  ({out_path.stat().st_size // 1024} KB)")

    if not args.no_serve:
        import http.server
        import socketserver
        import threading
        import webbrowser

        port      = args.port
        directory = out_path.parent.resolve()
        filename  = out_path.name
        url       = f"http://localhost:{port}/{filename}"

        class _Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(directory), **kw)
            def log_message(self, fmt, *a):  # silence per-request noise
                pass

        with socketserver.TCPServer(("", port), _Handler) as httpd:
            httpd.allow_reuse_address = True
            print(f"[eval] Serving at {url}  (Ctrl+C to stop)")
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\n[eval] Server stopped.")


if __name__ == "__main__":
    main()