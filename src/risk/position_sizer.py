"""Dynamic position sizing based on risk parameters.

Calculates the number of contracts to trade based on:
- Distance from entry to stop loss (in points)
- Maximum dollar risk per trade
- Instrument specifications (point value)
- Prop firm rules (max contracts)
"""

from dataclasses import dataclass


@dataclass
class PositionSize:
    contracts: int
    risk_per_contract: float
    total_risk: float
    entry: float
    stop_loss: float
    sl_distance_points: float
    instrument: str
    reason: str  # Why this size was chosen or limited


class PositionSizer:
    """Calculates position sizes respecting risk limits."""

    def __init__(self, risk_config: dict, strategy_config: dict):
        self.max_risk_per_trade = risk_config.get("risk", {}).get("max_risk_per_trade", 100)
        self.max_contracts = risk_config.get("risk", {}).get("max_contracts", 2)
        self.fixed_contracts = risk_config.get("risk", {}).get("fixed_contracts", None)
        self.prop_firm_max_contracts = risk_config.get("prop_firm", {}).get("max_contracts", 5)
        self.instruments = strategy_config.get("instruments", {})

    def calculate(
        self,
        instrument: str,
        entry_price: float,
        stop_loss: float,
    ) -> PositionSize:
        """Calculate position size for a trade.

        Args:
            instrument: "MNQ" or "MES"
            entry_price: Planned entry price
            stop_loss: Stop loss price

        Returns:
            PositionSize with calculated contracts and risk details.
        """
        spec = self.instruments.get(instrument)
        if not spec:
            return PositionSize(
                contracts=0, risk_per_contract=0, total_risk=0,
                entry=entry_price, stop_loss=stop_loss,
                sl_distance_points=0, instrument=instrument,
                reason=f"Unknown instrument: {instrument}",
            )

        point_value = spec["point_value"]
        sl_distance = abs(entry_price - stop_loss)

        if sl_distance == 0:
            return PositionSize(
                contracts=0, risk_per_contract=0, total_risk=0,
                entry=entry_price, stop_loss=stop_loss,
                sl_distance_points=0, instrument=instrument,
                reason="Stop loss distance is zero",
            )

        risk_per_contract = sl_distance * point_value

        # Fixed contracts mode — bypass risk-based sizing
        if self.fixed_contracts is not None:
            contracts = self.fixed_contracts
            return PositionSize(
                contracts=contracts,
                risk_per_contract=risk_per_contract,
                total_risk=contracts * risk_per_contract,
                entry=entry_price,
                stop_loss=stop_loss,
                sl_distance_points=sl_distance,
                instrument=instrument,
                reason=f"fixed {contracts} contract(s) (risk ${contracts * risk_per_contract:.2f})",
            )

        # Calculate max contracts from risk budget
        contracts_from_risk = int(self.max_risk_per_trade / risk_per_contract)

        # Apply all contract limits
        contracts = max(1, contracts_from_risk)
        reason_parts = []

        if contracts > self.max_contracts:
            contracts = self.max_contracts
            reason_parts.append(f"capped by personal max ({self.max_contracts})")

        if contracts > self.prop_firm_max_contracts:
            contracts = self.prop_firm_max_contracts
            reason_parts.append(f"capped by prop firm max ({self.prop_firm_max_contracts})")

        # If even 1 contract exceeds risk budget, still trade 1 but flag it
        if contracts_from_risk < 1:
            contracts = 1
            reason_parts.append(f"minimum 1 contract (risk ${risk_per_contract:.2f} > budget ${self.max_risk_per_trade:.2f})")

        total_risk = contracts * risk_per_contract
        reason = "; ".join(reason_parts) if reason_parts else f"{contracts} contracts within ${self.max_risk_per_trade} risk budget"

        return PositionSize(
            contracts=contracts,
            risk_per_contract=risk_per_contract,
            total_risk=total_risk,
            entry=entry_price,
            stop_loss=stop_loss,
            sl_distance_points=sl_distance,
            instrument=instrument,
            reason=reason,
        )
