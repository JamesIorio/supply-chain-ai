from __future__ import annotations
import pandas as pd

ACTUAL_DAYS = "Days for shipping (real)"
SCHEDULED_DAYS = "Days for shipment (scheduled)"
PUBLISHED_LABEL = "Late_delivery_risk"

"""
Target:
    Late_delivery_risk": Categorical variable that indicates if sending is late (1), it is not late (0)."
    Days for shipment (scheduled): Days of scheduled delivery of the purchased product 
    Days for shipping (real): Actual shipping days of the purchased product)
"""

def build_dataco_targets(df: pd.DataFrame, ) -> tuple[pd.DataFrame, dict[str, object]]:
    """Derive lateness targets and compare the binary targets to the supplied label."""
    targets = pd.DataFrame(index=df.index)

    delay_days = df[ACTUAL_DAYS] - df[SCHEDULED_DAYS]
    targets["delay_days"] = delay_days
    targets["is_late"] = (
        (delay_days > 0)
        .mask(delay_days.isna(), pd.NA)
        .astype("Int8")
    )

    report: dict[str, object] = {
        "rows_with_missing_target_components": int(delay_days.isna().sum()),
        "derived_is_late_counts": {
            str(label): int(count)
            for label, count in targets.loc[
                delay_days.notna(), "is_late"
            ].value_counts().sort_index().items()
        },
    }

    if PUBLISHED_LABEL in df.columns:
        published = pd.to_numeric(df[PUBLISHED_LABEL], errors="coerce")
        comparable = delay_days.notna() & published.isin([0, 1])

        mismatch = (
            targets.loc[comparable, "is_late"].astype(int)
            != published.loc[comparable].astype(int)
        )

        comparison = pd.crosstab(
            targets.loc[comparable, "is_late"].rename("derived_is_late"),
            published.loc[comparable].rename("Late_delivery_risk"),
            dropna=False,
        )

        report["published_label_comparable_rows"] = int(comparable.sum())
        report["published_label_mismatches"] = int(mismatch.sum())
        report["derived_vs_published_label_crosstab"] = {
            str(index): {
                str(column): int(value)
                for column, value in row.items()
            }
            for index, row in comparison.iterrows()
        }
    else:
        report["published_label_comparable_rows"] = 0
        report["published_label_mismatches"] = None

    return targets, report