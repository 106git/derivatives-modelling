"""External option-chain CSV ingestion, quote hygiene and implied-volatility calibration."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from math import exp, isfinite
from pathlib import Path
from typing import Iterable

from pricing import bounds, greeks, implied_volatility

REQUIRED_COLUMNS = frozenset({
    "symbol",
    "quote_date",
    "expiry",
    "right",
    "strike",
    "spot",
    "maturity",
    "rate",
    "dividend",
    "bid",
    "ask",
    "volume",
    "open_interest",
})


@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    quote_date: str
    expiry: str
    right: str
    strike: float
    spot: float
    maturity: float
    rate: float
    dividend: float
    bid: float
    ask: float
    volume: int
    open_interest: int

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_ratio(self) -> float:
        mid = self.mid
        return (self.ask - self.bid) / mid if mid > 0 else float("inf")


@dataclass(frozen=True)
class RejectedQuote:
    quote: OptionQuote
    reason: str


@dataclass(frozen=True)
class CalibratedQuote:
    quote: OptionQuote
    mid: float
    implied_vol: float
    residual: float
    delta: float
    gamma: float
    vega: float


@dataclass(frozen=True)
class ParityCheck:
    expiry: str
    strike: float
    call_mid: float
    put_mid: float
    theoretical_diff: float
    observed_diff: float
    residual: float


@dataclass(frozen=True)
class ChainCalibration:
    calibrated: tuple[CalibratedQuote, ...]
    rejected: tuple[RejectedQuote, ...]
    parity_checks: tuple[ParityCheck, ...]


def load_chain_csv(path: Path) -> list[OptionQuote]:
    """Load option-chain quotes from a standard flat CSV export."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(set(reader.fieldnames)):
            missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or ()))
            raise ValueError(f"Option chain CSV missing required columns: {missing}")
        quotes: list[OptionQuote] = []
        for row in reader:
            right = row["right"].strip().lower()
            quotes.append(OptionQuote(
                symbol=row["symbol"].strip(),
                quote_date=row["quote_date"].strip(),
                expiry=row["expiry"].strip(),
                right=right,
                strike=float(row["strike"]),
                spot=float(row["spot"]),
                maturity=float(row["maturity"]),
                rate=float(row["rate"]),
                dividend=float(row["dividend"]),
                bid=float(row["bid"]),
                ask=float(row["ask"]),
                volume=int(row["volume"]),
                open_interest=int(row["open_interest"]),
            ))
    return quotes


def calibrate_chain(
    quotes: Iterable[OptionQuote],
    *,
    max_spread_ratio: float = 0.25,
    min_open_interest: int = 1,
) -> ChainCalibration:
    """Filter illiquid or arbitrage-violating quotes, invert IVs and check put-call parity."""
    calibrated: list[CalibratedQuote] = []
    rejected: list[RejectedQuote] = []
    for quote in quotes:
        reason = _validate_quote(quote, max_spread_ratio=max_spread_ratio,
                                 min_open_interest=min_open_interest)
        if reason is not None:
            rejected.append(RejectedQuote(quote=quote, reason=reason))
            continue
        try:
            iv = implied_volatility(
                quote.mid,
                quote.spot,
                quote.strike,
                quote.maturity,
                quote.rate,
                quote.dividend,
                quote.right,
                method="brent",
            )
            sens = greeks(
                quote.spot,
                quote.strike,
                quote.maturity,
                quote.rate,
                iv.volatility,
                quote.dividend,
                quote.right,
            )
        except (ValueError, RuntimeError):
            rejected.append(RejectedQuote(quote=quote, reason="solver_failed"))
            continue
        calibrated.append(CalibratedQuote(
            quote=quote,
            mid=quote.mid,
            implied_vol=iv.volatility,
            residual=iv.residual,
            delta=sens["delta"],
            gamma=sens["gamma"],
            vega=sens["vega"],
        ))
    parity = _check_parity(calibrated)
    return ChainCalibration(
        calibrated=tuple(calibrated),
        rejected=tuple(rejected),
        parity_checks=tuple(parity),
    )


def _validate_quote(
    quote: OptionQuote,
    *,
    max_spread_ratio: float,
    min_open_interest: int,
) -> str | None:
    if quote.right not in ("call", "put"):
        return "invalid_right"
    if not all(map(isfinite, (quote.strike, quote.spot, quote.maturity,
                              quote.rate, quote.dividend, quote.bid, quote.ask))):
        return "non_finite_input"
    if quote.bid <= 0 or quote.ask <= 0:
        return "non_positive_bid_or_ask"
    if quote.bid > quote.ask:
        return "crossed_quote"
    if quote.open_interest < min_open_interest:
        return "insufficient_open_interest"
    if quote.spread_ratio > max_spread_ratio:
        return "wide_spread"
    try:
        lower, upper = bounds(
            quote.spot,
            quote.strike,
            quote.maturity,
            quote.rate,
            quote.dividend,
            quote.right,
        )
    except ValueError:
        return "invalid_contract"
    if quote.maturity <= 0 or not lower < quote.mid < upper:
        return "outside_no_arbitrage_bounds"
    return None


def _check_parity(calibrated: list[CalibratedQuote]) -> list[ParityCheck]:
    calls: dict[tuple[str, float], CalibratedQuote] = {}
    puts: dict[tuple[str, float], CalibratedQuote] = {}
    for item in calibrated:
        key = (item.quote.expiry, item.quote.strike)
        if item.quote.right == "call":
            calls[key] = item
        else:
            puts[key] = item
    checks: list[ParityCheck] = []
    for key in sorted(calls.keys() & puts.keys()):
        call_item = calls[key]
        put_item = puts[key]
        q = call_item.quote
        theoretical = q.spot * exp(-q.dividend * q.maturity) - q.strike * exp(-q.rate * q.maturity)
        observed = call_item.mid - put_item.mid
        checks.append(ParityCheck(
            expiry=q.expiry,
            strike=q.strike,
            call_mid=call_item.mid,
            put_mid=put_item.mid,
            theoretical_diff=theoretical,
            observed_diff=observed,
            residual=observed - theoretical,
        ))
    return checks


def format_report(result: ChainCalibration) -> str:
    """Format a plain-text calibration and quote-hygiene summary."""
    lines = [
        f"Calibrated quotes: {len(result.calibrated)} | Rejected quotes: {len(result.rejected)}",
        "",
        "Strike   Right  Mid      IV (%)   Delta    Vega",
        "-----------------------------------------------",
    ]
    for item in sorted(result.calibrated, key=lambda x: (x.quote.strike, x.quote.right)):
        lines.append(
            f"{item.quote.strike:7.2f}  {item.quote.right:5s}  {item.mid:7.3f}  "
            f"{item.implied_vol * 100:7.2f}  {item.delta:7.4f}  {item.vega:7.4f}"
        )
    if result.parity_checks:
        lines.extend([
            "",
            "Put-Call Parity Checks",
            "Strike   Call-Put  Forward PV  Residual",
            "---------------------------------------",
        ])
        for check in result.parity_checks:
            lines.append(
                f"{check.strike:7.2f}  {check.observed_diff:8.4f}  "
                f"{check.theoretical_diff:10.4f}  {check.residual:+8.4f}"
            )
    if result.rejected:
        lines.extend(["", "Rejected Quotes"])
        for item in result.rejected:
            q = item.quote
            lines.append(f"- {q.expiry} {q.strike:.2f} {q.right}: {item.reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest an external option-chain CSV, filter quote anomalies and invert IVs."
    )
    parser.add_argument("csv_path", type=Path, help="Path to option-chain CSV file")
    parser.add_argument("--max-spread-ratio", type=float, default=0.25,
                        help="Maximum allowed (ask - bid) / mid ratio (default: 0.25)")
    parser.add_argument("--min-open-interest", type=int, default=1,
                        help="Minimum open interest required to keep a quote (default: 1)")
    args = parser.parse_args(argv)
    quotes = load_chain_csv(args.csv_path)
    result = calibrate_chain(
        quotes,
        max_spread_ratio=args.max_spread_ratio,
        min_open_interest=args.min_open_interest,
    )
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
