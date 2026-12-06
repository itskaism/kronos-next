# Time-embedding coverage of the pretrained checkpoints

Kronos adds a learned embedding of each bar's calendar fields to its input:
minute, hour, weekday, day of month and month, taken from the timestamps you
pass, on their own clock (`calc_time_stamps` in `model/kronos.py`). Each field
has its own table (`time_emb.minute_embed`, `hour_embed`, `weekday_embed`,
`day_embed`, `month_embed`; 60, 24, 7, 32 and 13 rows).

This page records what a read of those tables in two pretrained checkpoints
shows. The observation was first reported in the fork `hexonal/Kronos`.

## What was measured

- **When:** November 2026. The probe has not been re-run since.
- **Checkpoints:** `NeoQuasar/Kronos-small` at revision
  `901c26c1332695a2a8f243eb2f37243a37bea320` (the revision pinned in
  `evidence/checkpoint-manifest.json`; 512-wide rows) and
  `NeoQuasar/Kronos-base` at a snapshot whose revision starts with
  `2b554741eca4` (not listed in the manifest; 832-wide rows). Kronos-mini was
  not read.
- **How:** for every row of the five tables, its L2 norm and its mean cosine
  similarity to the other rows of the same table. Only the weights were read;
  no forecast was run.

For scale: `Kronos._init_weights` draws embedding rows from a normal
distribution with standard deviation `d_model ** -0.5`, so a row starts with a
norm of about 1. The two rows that `calc_time_stamps` never selects (day 0 and
month 0) measured 0.93 and 1.01 in Kronos-small, 0.36 and 0.36 in Kronos-base.

## Row norms

| Rows | Kronos-small | Kronos-base |
|---|---|---|
| Hours 9 to 16 | 29.9 to 41.7 | 17.2 to 28.0 |
| Hour 0 | 24.3 | 17.9 |
| Hour 8 | 15.35 | 4.97 |
| Hours 1 to 7 and 17 to 23 | 4.4 to 8.9 | 1.8 to 4.3 |
| Minutes on the 5-minute grid (0, 5, ..., 55) | 10.0 to 34.8, median 18.3 | 4.7 to 21.8, median 9.8 |
| Minutes 29 and 59 | 23.3 and 27.7 | 14.55 and 15.35 |
| The other 46 minutes | 2.7 to 11.5, median 4.6 | 1.1 to 6.1, median 2.3 |
| Monday to Friday | 22.7 to 30.2 | 17.1 to 23.0 |
| Saturday and Sunday | 9.8 and 16.7 | 5.0 and 9.1 |

In Kronos-small, 12 of the 14 small hour rows (hours 1 to 7 and 17 to 23) also
point in a shared direction: their mean cosine to the other rows is +0.225 to
+0.336, against -0.075 to +0.105 for hours 9 to 16.

## Reading

In both checkpoints the rows that look trained are hours 9 to 16 and hour 0,
the 5-minute grid (plus minutes 29 and 59), and Monday to Friday. The rows for
the other hours, most other minutes, Saturday and Sunday are several times
smaller. That is the pattern rows rarely selected during pretraining would
leave; this is an inference from the weights, since the pretraining data and
the clock of their timestamps are not public.

A market that trades around the clock or at weekends (crypto, currencies,
spot metals) feeds bars that select those small rows. What this does to
forecasts was not measured.
