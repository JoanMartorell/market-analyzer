"""Paso 12b: seguimiento de las operaciones abiertas, tras la conciliación.

Corre con el mismo ``as_of`` que ``reconcile``: la sesión cuyas velas acaba
de traer el ciclo diario. Mira si alguna operación abierta de la región tocó
su objetivo o su stop y lo deja escrito en la señal.

Deja en ``ctx.data["outcome"]`` un ``OutcomeReport``.
"""

from __future__ import annotations

import duckdb

from analyzer.engine import StepContext, StepError, StepOutcome
from analyzer.steps.outcome.service import run_outcomes
from analyzer.storage import PriceStore, SignalStore, connect


class Outcome:
    name = "outcome"

    def run(self, ctx: StepContext) -> StepOutcome:
        data = ctx.cfg.settings.data
        try:
            with connect(ctx.cfg) as con:
                report = run_outcomes(
                    ctx.region.id,
                    ctx.as_of,
                    signals=SignalStore(con, data.prod_schema),
                    prices=PriceStore(con, data.prod_schema),
                )
        except (OSError, duckdb.Error, ValueError) as exc:
            raise StepError(f"seguimiento fallido: {exc}") from exc

        ctx.data["outcome"] = report
        return StepOutcome(message=report.summary())
