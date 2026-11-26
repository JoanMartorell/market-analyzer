"""Paso outcome: cómo acaba cada operación, almacén, servicio y paso."""

from collections.abc import Iterator
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from analyzer.engine import StepContext
from analyzer.steps.outcome import OUTCOMES, Outcome, follow_signals, run_outcomes
from analyzer.steps.persist import build_signals
from analyzer.steps.screener.service import CANDIDATE_COLUMNS
from analyzer.storage import PriceStore, SignalStore, connect
from core.config import AppConfig, Env

REGION = "americas"
SIGNAL_DAY = date(2026, 9, 16)
EXECUTION = date(2026, 9, 17)
Candle = tuple[float, float, float, float]  # apertura, máximo, mínimo, cierre


def _signals(*tickers: str, direction: str = "long", **levels: float) -> pd.DataFrame:
    """Señales de patrón como las escribe persist: cierre 100, stop 95 y objetivo 110."""
    stop, target = (95.0, 110.0) if direction == "long" else (105.0, 90.0)
    row: dict[str, Any] = {
        "mic": "XNYS",
        "rule_id": "double_bottom" if direction == "long" else "double_top",
        "direction": direction,
        "score": 0.8,
        "conditions_met": "pat == 1",
        "close": 100.0,
        "sector": "Industrials",
        "rule_hash": "regla-abc",
        "pattern": "double_bottom" if direction == "long" else "double_top",
        "stop_price": levels.get("stop", stop),
        "target_price": levels.get("target", target),
    }
    candidates = pd.DataFrame([row | {"ticker": t} for t in tickers], columns=[*CANDIDATE_COLUMNS])
    return build_signals(
        candidates,
        None,
        region_id=REGION,
        as_of=SIGNAL_DAY,
        snapshot_hash="a" * 64,
        execute_on={"XNYS": EXECUTION},
        model=None,
    )


def _candles(ticker: str, *bars: Candle, start: date = EXECUTION) -> pd.DataFrame:
    """Velas consecutivas desde la sesión de ejecución."""
    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "mic": "XNYS",
                "date": pd.Timestamp(start + timedelta(days=i)),
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "adj_close": c,
                "volume": 1_000,
                "source": "test",
            }
            for i, (o, h, lo, c) in enumerate(bars)
        ]
    )


FLAT: Candle = (101.0, 103.0, 99.0, 101.0)


def _one(signals: pd.DataFrame, candles: pd.DataFrame, **kwargs: Any) -> pd.Series:
    followed = follow_signals(signals, candles, **kwargs)
    assert len(followed) == 1
    return followed.iloc[0]


# --- el cálculo -------------------------------------------------------------------------


def test_the_first_level_touched_closes_the_trade() -> None:
    hit = _one(_signals("AAA"), _candles("AAA", FLAT, (102.0, 111.0, 101.0, 109.0)))
    assert (hit["outcome"], hit["outcome_date"]) == ("objetivo", pd.Timestamp("2026-09-18"))
    assert hit["outcome_return"] == pytest.approx(110.0 / 101.0 - 1)  # desde la apertura de entrada

    stopped = _one(_signals("AAA"), _candles("AAA", FLAT, (100.0, 101.0, 94.0, 96.0)))
    assert stopped["outcome"] == "stop"
    assert stopped["outcome_return"] == pytest.approx(95.0 / 101.0 - 1)


def test_a_candle_that_touches_both_levels_counts_as_a_stop() -> None:
    both = _one(_signals("AAA"), _candles("AAA", (101.0, 112.0, 94.0, 100.0)))

    assert both["outcome"] == "stop"


def test_a_short_wins_when_the_price_falls() -> None:
    short = _signals("ZZZ", direction="short")

    hit = _one(short, _candles("ZZZ", (99.0, 100.0, 89.0, 91.0)))
    stopped = _one(short, _candles("ZZZ", (99.0, 106.0, 98.0, 104.0)))

    assert hit["outcome"] == "objetivo"
    assert hit["outcome_return"] == pytest.approx(1 - 90.0 / 99.0)
    assert stopped["outcome"] == "stop"
    assert stopped["outcome_return"] < 0


def test_an_open_beyond_a_level_voids_the_trade() -> None:
    gap_up = _one(_signals("AAA"), _candles("AAA", (111.0, 112.0, 110.5, 111.5)))
    gap_down = _one(_signals("AAA"), _candles("AAA", (94.0, 96.0, 93.0, 95.5)))

    assert gap_up["outcome"] == gap_down["outcome"] == "anulada"
    assert pd.isna(gap_up["outcome_return"])


def test_a_trade_stays_open_until_a_level_or_the_horizon() -> None:
    signals = _signals("AAA")

    waiting = _one(signals, _candles("AAA", FLAT, FLAT, FLAT), horizon=5)
    assert waiting[["outcome", "outcome_date", "outcome_return"]].isna().all()

    expired = _one(
        signals, _candles("AAA", FLAT, FLAT, FLAT, FLAT, (101.0, 104.0, 100.0, 103.0)), horizon=5
    )
    assert (expired["outcome"], expired["outcome_date"]) == ("caducada", pd.Timestamp("2026-09-21"))
    assert expired["outcome_return"] == pytest.approx(103.0 / 101.0 - 1)  # al último cierre


def test_without_candles_since_execution_the_trade_stays_open() -> None:
    before = _candles("AAA", (101.0, 111.0, 94.0, 100.0), start=SIGNAL_DAY - timedelta(days=3))
    other = _candles("BBB", FLAT)

    assert pd.isna(_one(_signals("AAA"), before.iloc[:2])["outcome"])  # velas anteriores no cuentan
    assert pd.isna(_one(_signals("AAA"), other)["outcome"])


def test_the_calculation_refuses_bad_inputs() -> None:
    signals, candles = _signals("AAA"), _candles("AAA", FLAT)

    with pytest.raises(ValueError, match="faltan columnas de las señales: stop_price"):
        follow_signals(signals.drop(columns=["stop_price"]), candles)
    with pytest.raises(ValueError, match="faltan columnas de las velas: high"):
        follow_signals(signals, candles.drop(columns=["high"]))
    with pytest.raises(ValueError, match="horizonte"):
        follow_signals(signals, candles, horizon=0)
    assert OUTCOMES == ("objetivo", "stop", "anulada", "caducada")


# --- almacén y servicio -----------------------------------------------------------------


@pytest.fixture
def cfg_tmp(cfg: AppConfig, tmp_path: Path) -> AppConfig:
    return replace(cfg, env=Env(_env_file=None, ma_data_dir=tmp_path))


@pytest.fixture
def stores(cfg_tmp: AppConfig) -> Iterator[tuple[SignalStore, PriceStore]]:
    with connect(cfg_tmp) as con:
        prod = cfg_tmp.settings.data.prod_schema
        yield SignalStore(con, prod), PriceStore(con, prod)


def test_the_service_closes_what_touched_a_level_and_keeps_following_the_rest(
    stores: tuple[SignalStore, PriceStore],
) -> None:
    signals, prices = stores
    signals.replace_day(REGION, SIGNAL_DAY, _signals("HIT", "STOPPED", "OPEN"))
    prices.upsert(
        pd.concat(
            [
                _candles("HIT", FLAT, (102.0, 111.0, 101.0, 109.0)),
                _candles("STOPPED", (100.0, 101.0, 94.0, 96.0), FLAT),
                _candles("OPEN", FLAT, FLAT),
            ]
        )
    )
    day = EXECUTION + timedelta(days=1)

    report = run_outcomes(REGION, day, signals=signals, prices=prices)

    assert report.summary() == (
        "2 cerradas: STOPPED stop -5.0%, HIT objetivo +8.9%; 1 sigue abierta"
    )
    saved = signals.load(REGION, SIGNAL_DAY).set_index("ticker")
    assert saved.loc["HIT", "outcome"] == "objetivo"
    assert saved.loc["HIT", "outcome_date"] == pd.Timestamp(day)
    assert saved.loc["OPEN", ["outcome", "outcome_date", "outcome_return"]].isna().all()

    # Otra pasada el mismo día: lo cerrado no se vuelve a seguir.
    again = run_outcomes(REGION, day, signals=signals, prices=prices)
    assert again.summary() == "1 operación abierta"
    assert again.followed == 1


def test_signals_without_levels_or_not_yet_executed_are_not_followed(
    stores: tuple[SignalStore, PriceStore],
) -> None:
    signals, prices = stores
    plain = _signals("PLAIN")
    plain[["pattern", "stop_price", "target_price"]] = [None, float("nan"), float("nan")]
    signals.replace_day(REGION, SIGNAL_DAY, pd.concat([plain, _signals("AAA")]))
    prices.upsert(_candles("AAA", (102.0, 111.0, 101.0, 109.0)))

    early = run_outcomes(REGION, SIGNAL_DAY, signals=signals, prices=prices)
    later = run_outcomes(REGION, EXECUTION, signals=signals, prices=prices)

    assert early.summary() == "sin operaciones en seguimiento"  # aún no se ha ejecutado
    assert later.followed == 1  # la regla sin patrón no tiene niveles que seguir
    assert later.closed["ticker"].tolist() == ["AAA"]


def test_replacing_the_day_reopens_its_trades(stores: tuple[SignalStore, PriceStore]) -> None:
    signals, prices = stores
    signals.replace_day(REGION, SIGNAL_DAY, _signals("AAA"))
    prices.upsert(_candles("AAA", (102.0, 111.0, 101.0, 109.0)))
    run_outcomes(REGION, EXECUTION, signals=signals, prices=prices)

    signals.replace_day(REGION, SIGNAL_DAY, _signals("AAA"))

    assert pd.isna(signals.load(REGION, SIGNAL_DAY)["outcome"].iloc[0])
    with pytest.raises(ValueError, match="faltan columnas del seguimiento"):
        signals.set_outcomes(_signals("AAA"))


# --- paso -------------------------------------------------------------------------------


def test_the_step_follows_open_trades_and_reports(cfg_tmp: AppConfig) -> None:
    with connect(cfg_tmp) as con:
        prod = cfg_tmp.settings.data.prod_schema
        SignalStore(con, prod).replace_day(REGION, SIGNAL_DAY, _signals("AAA"))
        PriceStore(con, prod).upsert(_candles("AAA", (102.0, 111.0, 101.0, 109.0)))
    ctx = StepContext(cfg=cfg_tmp, region=cfg_tmp.regions[REGION], as_of=EXECUTION)

    outcome = Outcome().run(ctx)

    assert outcome.message == "1 cerrada: AAA objetivo +7.8%; 0 siguen abiertas"
    assert ctx.data["outcome"].closed["outcome"].tolist() == ["objetivo"]


def test_the_step_without_trades_is_ok(cfg_tmp: AppConfig) -> None:
    ctx = StepContext(cfg=cfg_tmp, region=cfg_tmp.regions[REGION], as_of=EXECUTION)

    assert Outcome().run(ctx).message == "sin operaciones en seguimiento"
