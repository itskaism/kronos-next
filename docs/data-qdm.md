# QDM historical-data dashboard

The local `/data` workspace manages an externally installed, legitimately activated
QuantDataManager runtime on Linux/WSL. It can update XAUUSD history, publish cached
M1 bars or real bid/ask ticks, cancel an owned job, and open published bars in the
forecast workspace. Tick acquisition uses a separate native runtime and never
replaces the M1 generation. QDM binaries, credentials, license material, and market datasets are not
distributed by this repository. Its license does not cover external QDM software.
See [configuration and operating limits](../webui/README.md#qdm-historical-data-management).

Publication validates the complete export and native row count before an atomic
snapshot switch. Canonical input contains UTC OHLC; the raw export retains source
volume whose unit is not established. Observed gaps remain unfilled. Sparse
indexes avoid loading the entire CSV for metadata and prediction windows;
identical source bytes reuse the verified published generation.

Local acceptance on 2026-10-24 published **7,982,920** XAUUSD M1 bars, covering
2003-05-05 00:01 UTC through 2026-10-23 20:59 UTC. Actual dashboard update,
publication, cancellation, and forecast handoff were exercised; Kronos-small
produced a 400-context/120-target forecast on `cuda:0`. The offline suite passed
3,471 tests with 31 deselected and 49 visible warnings. This is local integration
evidence, not production deployment, training admission, or predictive validity.

On this corpus, fresh publication decreased from 36.30 s to 29.66 s in one run of
each implementation. Repeated identical-source publication had a 0.235 s median
(3 runs); HTTP metadata had a 1.44 ms median and indexed 520-row access a 1.21 ms
median (9 runs each, warm filesystem cache). These are local measurements, not
network throughput guarantees. Fresh native downloads at 4 and 10 connections per
pool both took about 512–515 s, without a stable speedup at 10; the default is 4,
with QDM's native ceiling of 10.

The fresh provider snapshot lacks 18 timestamps present in an older local archive;
retained OHLC values matched that archive. Neither those differences nor all
observed gaps have an established calendar explanation. No bars were synthesized
or silently merged, and the original archive remains unchanged.

The separate native tick run published **736,809,682** actual bid/ask events,
from 2003-05-05 00:01:03.421 UTC through 2026-10-23 20:59:58.337 UTC. Its
35,276,139,555-byte CSV (32.85 GiB) preserves millisecond timestamps, equal-time
events, gaps and original bytes; side volumes are not exported. The complete
export matched QDM's native row count and was validated before publication,
without changing the M1 generation. Acquisition, export and validation took
3,819.304 s end-to-end locally with parallelism 4; this is not a network-speed
guarantee or proof of complete market coverage.

A separate one-million-event prefix check produced 36,797 interior M1 bars
matching an independent grouped-OHLC calculation exactly. Local publication
took 3.168 s and tick-to-minute aggregation 1.425 s for that prefix, not the
whole corpus. Raw-tick publication and the 20-row dashboard preview were
exercised; raw ticks must still be curated into closed bars before model use.
The two source-derived H1 datasets are not interchangeable: 675 of 112,131
shared timestamps have a numeric OHLC difference (maximum absolute difference
9.894 USD per troy ounce), and eligible timestamp coverage also differs.
No source was silently merged or declared the independently verified reference.
