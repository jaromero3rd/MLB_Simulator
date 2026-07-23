"""Pitcher and batter LSTM model classes."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class PitcherPrediction:
    pitch_type_logits: torch.Tensor
    zone_logits: torch.Tensor
    continuous: torch.Tensor


@dataclass(frozen=True)
class BatterPrediction:
    event_logits: torch.Tensor
    continuous: torch.Tensor


class PitcherLSTM(nn.Module):
    """Predict the next pitch with full context at every LSTM timestep."""

    continuous_outputs = [
        "plate_x",
        "plate_z",
        "release_speed",
        "pfx_x",
        "pfx_z",
        "release_spin_rate",
    ]

    def __init__(
        self,
        pitcher_static_dim: int,
        batter_static_dim: int,
        game_state_dim: int,
        pitch_sequence_dim: int,
        num_pitch_types: int,
        num_zones: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pitcher_static_dim = pitcher_static_dim
        self.batter_static_dim = batter_static_dim
        self.game_state_dim = game_state_dim
        self.pitch_sequence_dim = pitch_sequence_dim
        self.num_pitch_types = num_pitch_types
        self.num_zones = num_zones
        self.hidden_dim = hidden_dim

        self.context_dim = pitcher_static_dim + batter_static_dim + game_state_dim
        self.pitch_lstm = nn.LSTM(
            input_size=self.context_dim + pitch_sequence_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, hidden_dim)
        self.pitch_type_head = nn.Linear(hidden_dim, num_pitch_types)
        self.zone_head = nn.Linear(hidden_dim, num_zones)
        self.continuous_head = nn.Linear(hidden_dim, len(self.continuous_outputs))

    def forward(
        self,
        pitcher_static: torch.Tensor,
        batter_static: torch.Tensor,
        game_state: torch.Tensor,
        pitch_sequence: torch.Tensor,
    ) -> PitcherPrediction:
        context = torch.cat([pitcher_static, batter_static, game_state], dim=-1)
        context_sequence = context.unsqueeze(1).expand(-1, pitch_sequence.size(1), -1)
        lstm_input = torch.cat([context_sequence, pitch_sequence], dim=-1)
        _, (hidden, _) = self.pitch_lstm(lstm_input)
        sequence_hidden = hidden[-1]
        shared = self.head(sequence_hidden)
        return PitcherPrediction(
            pitch_type_logits=self.pitch_type_head(shared),
            zone_logits=self.zone_head(shared),
            continuous=self.continuous_head(shared),
        )


class BatterLSTM(nn.Module):
    """Predict batted-ball/contact results with context at every LSTM timestep."""

    continuous_outputs = [
        "launch_speed",
        "launch_angle",
        "hit_distance_sc",
        "estimated_woba_using_speedangle",
    ]

    def __init__(
        self,
        pitcher_static_dim: int,
        batter_static_dim: int,
        game_state_dim: int,
        pitch_input_dim: int,
        batter_sequence_dim: int,
        num_events: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pitcher_static_dim = pitcher_static_dim
        self.batter_static_dim = batter_static_dim
        self.game_state_dim = game_state_dim
        self.pitch_input_dim = pitch_input_dim
        self.batter_sequence_dim = batter_sequence_dim
        self.num_events = num_events
        self.hidden_dim = hidden_dim

        self.context_dim = (
            pitcher_static_dim + batter_static_dim + game_state_dim + pitch_input_dim
        )
        self.batter_lstm = nn.LSTM(
            input_size=self.context_dim + batter_sequence_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, hidden_dim)
        self.event_head = nn.Linear(hidden_dim, num_events)
        self.continuous_head = nn.Linear(hidden_dim, len(self.continuous_outputs))

    def forward(
        self,
        pitcher_static: torch.Tensor,
        batter_static: torch.Tensor,
        game_state: torch.Tensor,
        current_pitch: torch.Tensor,
        batter_sequence: torch.Tensor,
    ) -> BatterPrediction:
        context = torch.cat(
            [pitcher_static, batter_static, game_state, current_pitch],
            dim=-1,
        )
        context_sequence = context.unsqueeze(1).expand(-1, batter_sequence.size(1), -1)
        lstm_input = torch.cat([context_sequence, batter_sequence], dim=-1)
        _, (hidden, _) = self.batter_lstm(lstm_input)
        sequence_hidden = hidden[-1]
        shared = self.head(sequence_hidden)
        return BatterPrediction(
            event_logits=self.event_head(shared),
            continuous=self.continuous_head(shared),
        )
