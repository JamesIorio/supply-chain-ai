# Assumptions and Ambiguities

> **AI-assisted documentation:** This document was created and maintained with AI from your project specifications and source review. Assumptions listed here are not confirmed facts unless explicitly marked as verified.

This document records unresolved source details and the working assumptions used in the supply-chain weather experiment. Treat results that depend on an unverified assumption as exploratory, and revisit the assumption if better source documentation becomes available.

## Weather timestamp and location assumption

### Working assumption

DataCo's timezone-naive `Shipping date (DateOrders)` value is treated as local wall-clock time at the location represented by that row's `Latitude` and `Longitude`. For weather matching, the implementation must determine the location's IANA timezone from those coordinates, localize the timestamp in that timezone, and convert it to UTC before joining to NOAA observations. NOAA ISD observation timestamps are UTC.

This is a project assumption, not a fact confirmed by the Kaggle dataset description. That description calls the field the exact shipment date and time but does not identify a timezone. It describes `Latitude` and `Longitude` as coordinates for the store. The project has also observed that these coordinates align with customer location fields; until that relationship is verified, use the coordinates as a location proxy and do not claim they are definitely the shipment destination.

Use the coordinate-derived timezone for each row. Broad DataCo region or market labels are not precise enough to assign a timezone reliably. Rows with missing or invalid coordinates, or coordinates that cannot be mapped to a timezone, should remain unmatched and be counted in the quality report rather than silently assigned a default timezone.

The weather feature pipeline now maps coordinates to IANA timezones, localizes naive dispatch timestamps with ambiguous/nonexistent daylight-saving times marked unmatched, converts to UTC, and matches only NOAA observations at or before dispatch. It retains timezone, conversion status, UTC dispatch time, and observation age for audit. The current match tolerance is six hours.

## Effect if the local-time assumption is wrong

The consequences depend on what the source timestamps actually mean and on the location's UTC offset. A wall-clock value such as `12:00` contains no offset by itself, so converting it under the wrong interpretation shifts the join time.

| Actual DataCo timestamp meaning | Project interpretation | Possible effect on the NOAA join |
| --- | --- | --- |
| UTC | Local time at the coordinate-derived timezone | The conversion shifts the timestamp by the location's UTC offset. In a UTC−5 location, `12:00` is interpreted as `17:00Z`, five hours later than the true instant. A backward join could then select weather that was actually observed after dispatch, causing future-information leakage. In a UTC+8 location, it becomes `04:00Z`, eight hours earlier than the true instant, likely producing stale weather or no match under the current six-hour tolerance. |
| Local time at the coordinate-derived location | UTC | The true UTC instant is shifted by the opposite offset relative to the interpreted instant. Depending on the location, the selected observation may be stale or may fall after the true dispatch instant, again risking leakage. |

Timezone mistakes can therefore create incorrect weather values, increase unmatched rows, or make weather features spuriously predictive. Since timezone is associated with geography, the error can also vary by market or region and distort comparisons between locations. A model may appear to benefit from weather while actually learning from timestamp misalignment or future observations.

Daylight-saving transitions add another ambiguity: some local clock times occur twice or do not occur at all. The conversion must handle ambiguous/nonexistent local times explicitly and report affected rows. Do not silently coerce these cases.

## Validation and reporting

- Keep the DataCo-only baseline as the reference experiment.
- Label any weather-enriched experiment as exploratory while the timestamp assumption is unverified.
- Record the assumption, timezone-mapping method/version, unmatched-coordinate count, ambiguous-time count, NOAA station distance, observation age, and weather match coverage in the run manifest.
- Check how many weather matches are within the six-hour window and compare with a wider backward-only window (for example, 24 hours). Report observation age and coverage with model results.
- Run a sensitivity comparison where feasible: baseline without weather versus weather under the local-time assumption. Do not interpret a metric change as evidence that the timezone assumption is correct.
- Replace this working assumption if the dataset provider confirms a different timestamp convention.

## Current implementation status

The NOAA response files and cleaned observation table can be cached locally. Location-based timezone conversion is implemented as a working assumption, not verified source fact. Review the conversion-status counts, weather match coverage, station distances, and observation ages in `weather_quality_report.json` before treating weather-enriched results as reliable. The assumption recorded here does not establish the source's actual timestamp convention.

## Source references

- [DataCo dataset on Kaggle](https://www.kaggle.com/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) and its [variable description](https://data.mendeley.com/datasets/8gx2fvg2k6/1/files/29dc7b05-dda6-4834-8354-5b5cc44430df): describes the shipment timestamp and coordinate fields, without specifying the DataCo timestamp timezone.
- [NOAA ISD format documentation](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf): specifies observation date/time in UTC.
