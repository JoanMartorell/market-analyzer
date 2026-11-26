"""Seguimiento de las operaciones: ¿tocó antes el objetivo o el stop?

Una señal de patrón sale con tres precios: el cierre de referencia, el stop
y el objetivo. Este paso sigue cada una con las velas que va trayendo el
ciclo diario y deja escrito en la propia señal cómo acabó:

- ``objetivo`` o ``stop``: el primero de los dos niveles que tocó el precio.
  Si una misma vela toca los dos, cuenta como stop.
- ``anulada``: la apertura de la sesión de ejecución ya estaba más allá de
  uno de los dos niveles; el hueco se comió el planteamiento.
- ``caducada``: pasaron ``horizon`` sesiones sin tocar ninguno; se valora al
  cierre de la última.

Mientras no pasa nada de eso la señal sigue abierta, sin desenlace. Son los
mismos criterios con los que ``analyzer patterns stats`` mide el histórico
(``patterns/evaluate.py``), para que lo que se prometió y lo que pasó se
puedan comparar.

La entrada es la apertura de la sesión de ejecución y el retorno es bruto,
a favor de la dirección de la señal. Los niveles se comparan con las velas
tal cual, sin ajustar: son los precios que ve quien opera. Sin este
registro no hay forma de saber si las señales que se envían funcionan.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd
import structlog

from analyzer.storage import OUTCOME_COLUMNS, SIGNAL_KEY, PriceStore, SignalStore

log = structlog.get_logger(__name__)

Row = dict[Hashable, Any]  # una fila tal como la devuelve ``DataFrame.to_dict("records")``

TARGET, STOP, VOID, EXPIRED = "objetivo", "stop", "anulada", "caducada"
OUTCOMES = (TARGET, STOP, VOID, EXPIRED)
DEFAULT_HORIZON = 40  # sesiones que se sigue una operación, como en patterns stats
NAMED = 5  # operaciones cerradas que se citan en el resumen
REQUIRED_SIGNAL_COLUMNS = (*SIGNAL_KEY, "direction", "execute_on", "stop_price", "target_price")
REQUIRED_CANDLE_COLUMNS = ("ticker", "mic", "date", "open", "high", "low", "close")


@dataclass(frozen=True)
class OutcomeReport:
    region_id: str
    as_of: date
    followed: int  # operaciones que estaban abiertas al empezar
    closed: pd.DataFrame = field(repr=False, compare=False)  # las que se cierran en esta pasada

    @property
    def still_open(self) -> int:
        return self.followed - len(self.closed)

    def summary(self) -> str:
        if not self.followed:
            return "sin operaciones en seguimiento"
        if self.closed.empty:
            return f"{_count(self.still_open, 'operación abierta', 'operaciones abiertas')}"
        rows = self.closed.sort_values(["outcome_date", "ticker"]).to_dict("records")
        named = [_named(row) for row in rows[:NAMED]]
        if len(rows) > NAMED:
            named.append(f"y {len(rows) - NAMED} más")
        text = f"{_count(len(rows), 'cerrada', 'cerradas')}: {', '.join(named)}"
        return f"{text}; {_count(self.still_open, 'sigue abierta', 'siguen abiertas')}"


def run_outcomes(
    region_id: str,
    as_of: date,
    *,
    signals: SignalStore,
    prices: PriceStore,
    horizon: int = DEFAULT_HORIZON,
) -> OutcomeReport:
    """Sigue las operaciones abiertas de ``region_id`` con las velas de prod hasta ``as_of``."""
    pending = signals.pending_outcomes(region_id, as_of)
    closed = pending.iloc[:0]
    if not pending.empty:
        first = pending["execute_on"].min().date()
        candles = prices.load(start=first, end=as_of, keys=pending)
        followed = follow_signals(pending, candles, horizon=horizon)
        closed = followed.loc[followed["outcome"].notna()].reset_index(drop=True)
        updated = signals.set_outcomes(closed)
        if updated != len(closed):
            raise ValueError(
                f"cerradas {len(closed)} operaciones pero se actualizaron {updated}: "
                "la tabla cambió durante el paso"
            )
    report = OutcomeReport(region_id=region_id, as_of=as_of, followed=len(pending), closed=closed)
    log.info("outcome.done", detail=report.summary())
    return report


def follow_signals(
    signals: pd.DataFrame, candles: pd.DataFrame, *, horizon: int = DEFAULT_HORIZON
) -> pd.DataFrame:
    """Añade a cada señal su desenlace, la fecha y el retorno; nulos si sigue abierta.

    ``candles`` son velas de prod desde la sesión de ejecución más antigua.
    Una señal sin vela en su sesión de ejecución se sigue desde la primera
    que tenga después; sin ninguna, queda abierta.
    """
    _check_columns(signals, REQUIRED_SIGNAL_COLUMNS, "las señales")
    _check_columns(candles, REQUIRED_CANDLE_COLUMNS, "las velas")
    if horizon < 1:
        raise ValueError(f"el horizonte debe ser de al menos una sesión: {horizon}")

    by_key = {
        (str(ticker), str(mic)): bars.sort_values("date")
        for (ticker, mic), bars in candles.groupby(["ticker", "mic"], sort=False)
    }
    out = signals.drop(columns=list(OUTCOME_COLUMNS), errors="ignore").reset_index(drop=True)
    results = []
    for row in out.to_dict("records"):
        bars = by_key.get((str(row["ticker"]), str(row["mic"])))
        results.append(_follow(row, bars, horizon) if bars is not None else (None, None, None))
    out["outcome"] = pd.Series([r[0] for r in results], index=out.index, dtype=object)
    out["outcome_date"] = pd.to_datetime(pd.Series([r[1] for r in results], index=out.index))
    out["outcome_return"] = pd.Series([r[2] for r in results], index=out.index, dtype="float64")
    return out


def _follow(
    signal: Row, bars: pd.DataFrame, horizon: int
) -> tuple[str | None, pd.Timestamp | None, float | None]:
    """(desenlace, fecha, retorno) de una señal; todo ``None`` si sigue abierta."""
    since = bars.loc[pd.to_datetime(bars["date"]) >= pd.Timestamp(signal["execute_on"])]
    since = since.loc[since["open"] > 0]  # una vela sin apertura no sirve de entrada
    if since.empty:
        return None, None, None
    sign = 1.0 if str(signal["direction"]) == "long" else -1.0
    stop, target = float(signal["stop_price"]), float(signal["target_price"])
    days = pd.to_datetime(since["date"]).tolist()
    opens, highs, lows, closes = (since[c].astype("float64").tolist() for c in _OHLC)
    entry = opens[0]
    # En largo el stop queda por debajo y el objetivo por encima; en corto, al revés.
    if sign * entry <= sign * stop or sign * entry >= sign * target:
        return VOID, days[0], float("nan")
    for t in range(min(horizon, len(days))):
        adverse = lows[t] if sign > 0 else highs[t]
        favourable = highs[t] if sign > 0 else lows[t]
        if sign * adverse <= sign * stop:
            return STOP, days[t], sign * (stop / entry - 1.0)
        if sign * favourable >= sign * target:
            return TARGET, days[t], sign * (target / entry - 1.0)
    if len(days) < horizon:
        return None, None, None
    return EXPIRED, days[horizon - 1], sign * (closes[horizon - 1] / entry - 1.0)


_OHLC = ("open", "high", "low", "close")


def _check_columns(frame: pd.DataFrame, required: tuple[str, ...], what: str) -> None:
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"faltan columnas de {what}: {', '.join(missing)}")


def _named(row: Row) -> str:
    """``MGM objetivo +15.2%``; una anulada no tiene retorno."""
    ret = row.get("outcome_return")
    text = f"{row['ticker']} {row['outcome']}"
    return text if ret is None or bool(pd.isna(ret)) else f"{text} {float(ret):+.1%}"


def _count(number: int, singular: str, plural: str) -> str:
    return f"{number} {singular if number == 1 else plural}"
