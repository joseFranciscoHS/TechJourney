# Progress

Fill after each session. Keep failures specific.

| Day | Date | Block A result | Block B result | Redo |
| --- | --- | --- | --- | --- |
| 01 | 2026-10-02 | Pass — left join, FX, tumbling dedupe; ES 30/2 | Pass after correction — join side + filter-before-join | SQL join direction drill; `<` vs `<=` window |
| 02 | | | | |
| 03 | | | | |
| 04 | | | | |
| 05 | | | | |
| 06 | | | | |
| 07 | | | | |
| 08 | | | | |
| 09 | | | | |
| 10 | | | | |

## Open redo list

- SQL: always left-join from the grain you want to keep; filter in subquery before join
- Near-duplicate window: lock `<` vs `<=` and test Δt = 5 minutes
