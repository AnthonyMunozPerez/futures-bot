"""Deterministic synthetic OHLCV data builder for scenario testing.

Builds exact candle sequences with controlled FVG formations,
retests, and TP/SL hits. No randomness — every candle is fully
specified by the builder methods.

Usage:
    data = (
        ScenarioBuilder(start_price=21000)
        .trend_up(4, magnitude=3)
        .form_bullish_fvg(gap_size=5)
        .trend_up(2, magnitude=2)
        .wick_to(21010)  # retest into FVG zone
        .trend_up(5, magnitude=4)
        .build()
    )
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class FVGRecord:
    """Tracks an FVG created by the builder for test assertions."""
    fvg_type: str          # "bullish" or "bearish"
    top: float             # upper edge of FVG zone
    bottom: float          # lower edge of FVG zone
    midpoint: float
    candle_2_low: float    # for bullish SL calculation
    candle_2_high: float   # for bearish SL calculation
    formation_bar: int     # index of candle 2 in the data


class ScenarioBuilder:
    """Composable builder for deterministic OHLCV candle data.

    Each method appends candles and advances `current_price`.
    `build()` returns a pd.DataFrame ready for BacktestEngine.run().
    """

    def __init__(
        self,
        start_price: float = 21000.0,
        start_time: str = "2026-01-02 09:30",
        timeframe: str = "5min",
    ):
        self.current_price = start_price
        self.start_time = pd.Timestamp(start_time)
        self.timeframe = timeframe
        self.candles: list[dict] = []
        self.fvgs: list[FVGRecord] = []

    # ── Composable phase methods ──────────────────────────────────

    def trend_up(self, bars: int, magnitude: float = 3.0) -> "ScenarioBuilder":
        """Append ascending candles, each Close higher than previous.

        Each candle: Open = prev Close, Close = Open + magnitude,
        small wicks above/below (1pt each).
        """
        for _ in range(bars):
            o = self.current_price
            c = o + magnitude
            h = c + 1.0
            l = o - 1.0
            self._add_candle(o, h, l, c)
        return self

    def trend_down(self, bars: int, magnitude: float = 3.0) -> "ScenarioBuilder":
        """Append descending candles, each Close lower than previous."""
        for _ in range(bars):
            o = self.current_price
            c = o - magnitude
            h = o + 1.0
            l = c - 1.0
            self._add_candle(o, h, l, c)
        return self

    def form_bullish_fvg(self, gap_size: float = 5.0) -> "ScenarioBuilder":
        """Append 3 candles that create a bullish FVG with exact gap_size.

        Bullish FVG: C1.High < C3.Low (gap between C1 wick top and C3 wick bottom).

        C1: normal candle setting the FVG bottom (C1.High)
        C2: large bullish candle spanning the gap
        C3: candle whose Low = C1.High + gap_size (sets FVG top)
        """
        # C1: small bullish candle
        c1_open = self.current_price
        c1_close = c1_open + 2.0
        c1_high = c1_close + 0.5    # FVG bottom = C1.High
        c1_low = c1_open - 1.0
        self._add_candle(c1_open, c1_high, c1_low, c1_close)

        fvg_bottom = c1_high  # this is the bottom edge of the FVG

        # C2: big bullish candle that spans the gap
        c2_open = c1_close
        c2_close = fvg_bottom + gap_size + 3.0  # close well above the gap
        c2_high = c2_close + 1.0
        c2_low = c2_open - 0.5  # wick just below open
        self._add_candle(c2_open, c2_high, c2_low, c2_close)

        c2_bar_index = len(self.candles) - 1  # index of candle 2

        fvg_top = fvg_bottom + gap_size  # C3.Low must equal this

        # C3: candle whose Low = fvg_top (completing the gap)
        c3_open = c2_close
        c3_low = fvg_top  # sets the FVG top edge
        c3_close = c3_open + 2.0
        c3_high = c3_close + 0.5
        self._add_candle(c3_open, c3_high, c3_low, c3_close)

        self.fvgs.append(FVGRecord(
            fvg_type="bullish",
            top=fvg_top,
            bottom=fvg_bottom,
            midpoint=(fvg_top + fvg_bottom) / 2,
            candle_2_low=c2_low,
            candle_2_high=c2_high,
            formation_bar=c2_bar_index,
        ))

        return self

    def form_bearish_fvg(self, gap_size: float = 5.0) -> "ScenarioBuilder":
        """Append 3 candles that create a bearish FVG with exact gap_size.

        Bearish FVG: C1.Low > C3.High (gap between C1 wick bottom and C3 wick top).

        C1: normal candle setting the FVG top (C1.Low)
        C2: large bearish candle spanning the gap
        C3: candle whose High = C1.Low - gap_size (sets FVG bottom)
        """
        # C1: small bearish candle
        c1_open = self.current_price
        c1_close = c1_open - 2.0
        c1_low = c1_close - 0.5     # FVG top = C1.Low
        c1_high = c1_open + 1.0
        self._add_candle(c1_open, c1_high, c1_low, c1_close)

        fvg_top = c1_low  # this is the top edge of the FVG

        # C2: big bearish candle that spans the gap
        c2_open = c1_close
        c2_close = fvg_top - gap_size - 3.0  # close well below the gap
        c2_high = c2_open + 0.5  # wick just above open
        c2_low = c2_close - 1.0
        self._add_candle(c2_open, c2_high, c2_low, c2_close)

        c2_bar_index = len(self.candles) - 1

        fvg_bottom = fvg_top - gap_size  # C3.High must equal this

        # C3: candle whose High = fvg_bottom (completing the gap)
        c3_open = c2_close
        c3_high = fvg_bottom  # sets the FVG bottom edge
        c3_close = c3_open - 2.0
        c3_low = c3_close - 0.5
        self._add_candle(c3_open, c3_high, c3_low, c3_close)

        self.fvgs.append(FVGRecord(
            fvg_type="bearish",
            top=fvg_top,
            bottom=fvg_bottom,
            midpoint=(fvg_top + fvg_bottom) / 2,
            candle_2_low=c2_low,
            candle_2_high=c2_high,
            formation_bar=c2_bar_index,
        ))

        return self

    def chop(self, bars: int, range_size: float = 2.0) -> "ScenarioBuilder":
        """Append sideways candles oscillating within a range.

        Alternates up/down within range_size, keeping price roughly flat.
        """
        center = self.current_price
        for i in range(bars):
            if i % 2 == 0:
                o = self.current_price
                c = center + range_size / 2
            else:
                o = self.current_price
                c = center - range_size / 2
            h = max(o, c) + 0.5
            l = min(o, c) - 0.5
            self._add_candle(o, h, l, c)
        return self

    def wick_to(self, price: float) -> "ScenarioBuilder":
        """Append a single candle that wicks to `price` then closes near open.

        If price < current_price: candle wicks down (Low = price), closes near open.
        If price > current_price: candle wicks up (High = price), closes near open.
        """
        o = self.current_price
        c = o + 0.5  # close slightly above open (small bullish body)

        if price < o:
            # Wick down
            h = o + 1.0
            l = price
        else:
            # Wick up
            h = price
            l = o - 1.0

        self._add_candle(o, h, l, c)
        return self

    def move_to(self, price: float, bars: int = 3) -> "ScenarioBuilder":
        """Gradually move price to a target over N bars.

        Divides the distance evenly across bars with small wicks.
        """
        if bars <= 0:
            bars = 1
        step = (price - self.current_price) / bars
        for i in range(bars):
            o = self.current_price
            if i == bars - 1:
                c = price  # ensure we hit exact target on last bar
            else:
                c = o + step
            h = max(o, c) + 0.5
            l = min(o, c) - 0.5
            self._add_candle(o, h, l, c)
        return self

    def flat(self, bars: int) -> "ScenarioBuilder":
        """Append flat candles (doji-like) at the current price."""
        for _ in range(bars):
            o = self.current_price
            c = o + 0.25
            h = o + 0.5
            l = o - 0.5
            self._add_candle(o, h, l, c)
        return self

    # ── Build ─────────────────────────────────────────────────────

    def build(self) -> pd.DataFrame:
        """Return the accumulated candles as a pd.DataFrame with DatetimeIndex."""
        dates = pd.date_range(
            self.start_time,
            periods=len(self.candles),
            freq=self.timeframe,
        )
        df = pd.DataFrame(self.candles, index=dates)
        return df

    def build_1m(self) -> pd.DataFrame:
        """Build with 1min frequency (for sub-bar test data)."""
        dates = pd.date_range(
            self.start_time,
            periods=len(self.candles),
            freq="1min",
        )
        df = pd.DataFrame(self.candles, index=dates)
        return df

    def build_5m_from_1m(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build 1m data and aggregate to 5m. Returns (data_5m, data_1m)."""
        data_1m = self.build_1m()
        data_5m = data_1m.resample("5min").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()
        return data_5m, data_1m

    # ── Blastoise-specific methods ─────────────────────────────────

    def set_time(self, timestamp: str) -> "ScenarioBuilder":
        """Set the current time position for subsequent candles.

        Adjusts start_time so the next candle lands at the given timestamp.
        """
        target = pd.Timestamp(timestamp)
        # Calculate what start_time should be so the next candle = target
        n_candles = len(self.candles)
        freq = pd.tseries.frequencies.to_offset(self.timeframe)
        self.start_time = target - n_candles * freq
        return self

    def candle(self, o: float, h: float, l: float, c: float) -> "ScenarioBuilder":
        """Add a single explicit candle with exact OHLC values."""
        self._add_candle(o, h, l, c)
        return self

    def form_asia_session(
        self,
        base: float,
        high_offset: float = 50.0,
        low_offset: float = 50.0,
        bars: int = 20,
    ) -> "ScenarioBuilder":
        """Create an Asia session with defined high and low.

        Generates bars that establish a clear high and low within the
        Asia session window. Should be called when current time is ~18:00 ET.

        Args:
            base: Center price for the session.
            high_offset: Points above base for session high.
            low_offset: Points below base for session low.
            bars: Number of bars in the session.
        """
        asia_high = base + high_offset
        asia_low = base - low_offset

        # First bar: wick to session low
        self._add_candle(base, base + 5, asia_low, base - 2)

        # Middle bars: chop around base
        for _ in range(bars - 2):
            o = self.current_price
            c = o + (3 if len(self.candles) % 2 == 0 else -3)
            h = max(o, c) + 2
            l = min(o, c) - 2
            self._add_candle(o, h, l, c)

        # Last bar: wick to session high
        o = self.current_price
        self._add_candle(o, asia_high, o - 2, o + 3)

        return self

    def form_london_session(
        self,
        base: float,
        high_offset: float = 30.0,
        low_offset: float = 30.0,
        bars: int = 15,
    ) -> "ScenarioBuilder":
        """Create a London session with defined high and low."""
        london_high = base + high_offset
        london_low = base - low_offset

        self._add_candle(base, base + 5, london_low, base - 2)

        for _ in range(bars - 2):
            o = self.current_price
            c = o + (2 if len(self.candles) % 2 == 0 else -2)
            h = max(o, c) + 1.5
            l = min(o, c) - 1.5
            self._add_candle(o, h, l, c)

        o = self.current_price
        self._add_candle(o, london_high, o - 2, o + 2)

        return self

    def sweep_low(self, level: float, margin: float = 5.0) -> "ScenarioBuilder":
        """Create a bar that sweeps below a level (downside sweep).

        Wicks below the level then closes back above it.
        """
        o = self.current_price
        l = level - margin  # wick below level
        c = level + margin * 2  # close back above
        h = c + 2
        self._add_candle(o, h, l, c)
        return self

    def sweep_high(self, level: float, margin: float = 5.0) -> "ScenarioBuilder":
        """Create a bar that sweeps above a level (upside sweep).

        Wicks above the level then closes back below it.
        """
        o = self.current_price
        h = level + margin  # wick above level
        c = level - margin * 2  # close back below
        l = c - 2
        self._add_candle(o, h, l, c)
        return self

    def form_mss_bullish(self, swing_high: float) -> "ScenarioBuilder":
        """Create a bar that closes above swing_high (bullish MSS)."""
        o = self.current_price
        c = swing_high + 5
        h = c + 2
        l = o - 2
        self._add_candle(o, h, l, c)
        return self

    def form_mss_bearish(self, swing_low: float) -> "ScenarioBuilder":
        """Create a bar that closes below swing_low (bearish MSS)."""
        o = self.current_price
        c = swing_low - 5
        l = c - 2
        h = o + 2
        self._add_candle(o, h, l, c)
        return self

    def form_bearish_fvg_strong(self, gap_size: float = 50.0) -> "ScenarioBuilder":
        """Form a bearish FVG with high body ratio (for Blastoise IFVG).

        Creates a 3-candle bearish FVG where candle 2 has 90%+ body ratio.
        """
        # C1: small candle
        c1_open = self.current_price
        c1_close = c1_open - 2.0
        c1_low = c1_close - 0.5
        c1_high = c1_open + 1.0
        self._add_candle(c1_open, c1_high, c1_low, c1_close)

        fvg_top = c1_low

        # C2: large bearish candle with 90%+ body ratio
        c2_open = c1_close
        body_size = gap_size + 6.0
        c2_close = c2_open - body_size
        wick = body_size * 0.05  # 5% wick → 90.5% body ratio
        c2_high = c2_open + wick
        c2_low = c2_close - wick
        self._add_candle(c2_open, c2_high, c2_low, c2_close)

        c2_bar_index = len(self.candles) - 1
        fvg_bottom = fvg_top - gap_size

        # C3: candle whose High = fvg_bottom
        c3_open = c2_close
        c3_high = fvg_bottom
        c3_close = c3_open - 2.0
        c3_low = c3_close - 0.5
        self._add_candle(c3_open, c3_high, c3_low, c3_close)

        self.fvgs.append(FVGRecord(
            fvg_type="bearish",
            top=fvg_top,
            bottom=fvg_bottom,
            midpoint=(fvg_top + fvg_bottom) / 2,
            candle_2_low=c2_low,
            candle_2_high=c2_high,
            formation_bar=c2_bar_index,
        ))

        return self

    def form_bullish_fvg_strong(self, gap_size: float = 50.0) -> "ScenarioBuilder":
        """Form a bullish FVG with high body ratio (for Blastoise IFVG).

        Creates a 3-candle bullish FVG where candle 2 has 90%+ body ratio.
        """
        # C1: small candle
        c1_open = self.current_price
        c1_close = c1_open + 2.0
        c1_high = c1_close + 0.5
        c1_low = c1_open - 1.0
        self._add_candle(c1_open, c1_high, c1_low, c1_close)

        fvg_bottom = c1_high

        # C2: large bullish candle with 90%+ body ratio
        c2_open = c1_close
        body_size = gap_size + 6.0
        c2_close = c2_open + body_size
        wick = body_size * 0.05
        c2_high = c2_close + wick
        c2_low = c2_open - wick
        self._add_candle(c2_open, c2_high, c2_low, c2_close)

        c2_bar_index = len(self.candles) - 1
        fvg_top = fvg_bottom + gap_size

        # C3: candle whose Low = fvg_top
        c3_open = c2_close
        c3_low = fvg_top
        c3_close = c3_open + 2.0
        c3_high = c3_close + 0.5
        self._add_candle(c3_open, c3_high, c3_low, c3_close)

        self.fvgs.append(FVGRecord(
            fvg_type="bullish",
            top=fvg_top,
            bottom=fvg_bottom,
            midpoint=(fvg_top + fvg_bottom) / 2,
            candle_2_low=c2_low,
            candle_2_high=c2_high,
            formation_bar=c2_bar_index,
        ))

        return self

    def break_through_fvg_up(self, fvg_top: float) -> "ScenarioBuilder":
        """Create a bar that closes above FVG top (creates bullish IFVG)."""
        o = self.current_price
        c = fvg_top + 5
        h = c + 2
        l = o - 2
        self._add_candle(o, h, l, c)
        return self

    def break_through_fvg_down(self, fvg_bottom: float) -> "ScenarioBuilder":
        """Create a bar that closes below FVG bottom (creates bearish IFVG)."""
        o = self.current_price
        c = fvg_bottom - 5
        l = c - 2
        h = o + 2
        self._add_candle(o, h, l, c)
        return self

    # ── Internals ─────────────────────────────────────────────────

    def _add_candle(self, o: float, h: float, l: float, c: float) -> None:
        """Append a candle and update current_price to Close."""
        # Enforce OHLC consistency
        h = max(h, o, c)
        l = min(l, o, c)
        self.candles.append({
            "Open": round(o, 2),
            "High": round(h, 2),
            "Low": round(l, 2),
            "Close": round(c, 2),
            "Volume": 1000,
        })
        self.current_price = round(c, 2)
