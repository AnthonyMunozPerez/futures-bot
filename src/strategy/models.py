"""Shared data models for the Blastoise DOL → MSS → IFVG strategy.

All enums and dataclasses used across swing detection, session levels,
DOL management, MSS detection, and IFVG entry logic.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum

import pandas as pd


class Bias(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NONE = "none"


class SwingType(Enum):
    SWING_HIGH = "swing_high"
    SWING_LOW = "swing_low"


class StructureType(Enum):
    HH = "higher_high"
    HL = "higher_low"
    LH = "lower_high"
    LL = "lower_low"


class DOLSide(Enum):
    UPSIDE = "upside"
    DOWNSIDE = "downside"


@dataclass
class SwingPoint:
    price: float
    timestamp: pd.Timestamp
    bar_index: int
    swing_type: SwingType
    structure: StructureType | None = None


@dataclass
class SessionLevel:
    session_name: str  # "asia" or "london"
    side: DOLSide      # UPSIDE (high) or DOWNSIDE (low)
    price: float
    timestamp: pd.Timestamp
    date_str: str      # trading date key e.g. "2026-01-15"


@dataclass
class DOLLevel:
    price: float
    side: DOLSide
    source: str        # e.g. "asia_high", "london_low", "swing_hh"
    swept: bool = False
    sweep_bar: int | None = None


@dataclass
class SweepEvent:
    level: DOLLevel
    sweep_bar: int
    sweep_timestamp: pd.Timestamp
    confirmed: bool = False
    confirmation_bar: int | None = None
    resulting_bias: Bias = Bias.NONE


@dataclass
class MSSEvent:
    bias: Bias
    break_price: float
    break_bar: int
    break_timestamp: pd.Timestamp
    broken_swing: SwingPoint


@dataclass
class IFVGZone:
    fvg_type: str       # "bullish" or "bearish" (original FVG)
    entry_type: str     # "bullish_ifvg" or "bearish_ifvg"
    top: float
    bottom: float
    body_ratio: float
    break_bar: int
    original_fvg: dict  # the raw FVG dict from active_fvgs pool


@dataclass
class PendingEntry:
    """Limit order waiting to fill on sub-bar retest of IFVG zone."""
    direction: str           # "LONG" or "SHORT" (SignalDirection.value)
    entry_price: float
    stop_loss: float
    take_profit: float
    contracts: int
    commission: float
    ifvg: IFVGZone
    fvg_dict: dict
    sweep_source: str
    mss_price: float
    bias_value: str
    created_bar: int


@dataclass
class PendingRetestEntry:
    """Limit order waiting to fill on sub-bar retest of bias-aligned FVG zone."""
    direction: str           # "LONG" or "SHORT" (SignalDirection.value)
    entry_price: float
    stop_loss: float
    take_profit: float
    contracts: int
    commission: float
    fvg_dict: dict
    sweep_source: str
    bias_value: str
    created_bar: int


@dataclass
class DailyState:
    """Per-day container for all strategy state."""
    date_str: str
    session_levels: list[SessionLevel] = field(default_factory=list)
    dol_levels: list[DOLLevel] = field(default_factory=list)
    swing_points: list[SwingPoint] = field(default_factory=list)
    sweep_events: list[SweepEvent] = field(default_factory=list)
    mss_event: MSSEvent | None = None
    bias: Bias = Bias.NONE
    active_fvgs: list[dict] = field(default_factory=list)
    ifvg_zones: list[IFVGZone] = field(default_factory=list)
    both_sides_swept: bool = False
    trade_count: int = 0
    mss_reset_count: int = 0
