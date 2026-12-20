# Oil Investors' Sentiment Index: update code

`update_index.py` rebuilds the index published at <https://anastasioud.github.io/oil-sentiment/>.
It downloads every input from its public source, re-estimates the orthogonalisation
regression and the GARCH(1,1) volatility model on the full sample (1998m3 to the latest
month with complete data), runs validation checks and only then writes the files in
`../data/`. If a check fails it exits with an error and writes nothing.

Each release also writes a short monthly note (`../data/notes.json`, `../data/notes.md`) built only from
the new data and the article's published estimates.

The GitHub Actions workflow `.github/workflows/oil-sentiment-update.yml` runs it on the
20th of every month (and again on the 28th, publishing only if a newer month became
available) and commits the new release. A failed run opens an issue in the repository.

The four FRED series (Brent, IGREA, 3-month T-bill, industrial production) are read from
the official FRED API, which needs a free key (<https://fredaccount.stlouisfed.org/apikeys>).
The workflow takes it from the repository secret `FRED_API_KEY`; locally, set the
environment variable of the same name. FRED's website has refused automated CSV downloads
since December 2026.

Run locally:

    pip install -r requirements.txt
    export FRED_API_KEY=...                        # your free FRED API key
    python update_index.py --site-dir ..           # writes ../data/
    python update_index.py --site-dir .. --dry-run # all steps and checks, writes nothing

`config.json`:

* `timing`: `"paper"` (U.S. inventories and OPEC production enter with same-month
  changes, as in the dataset of the published article) or `"lagged"` (every fundamental
  enters with a one-month lag).
* `shipping`: `"igrea"` (Kilian's index of global real economic activity, FRED) or
  `"bdi_csv"` with `"bdi_csv_path"` pointing to a CSV of month-end Baltic Dry Index values
  (`month,bdi`).
* `min_corr_previous`: minimum correlation with the previous release for a new release
  to be published.

Source article: Anastasiou, D., Ftiti, Z., Louhichi, W., Rizos, A., & Stratopoulou, A.
(2025). The influence of oil investors' sentiment on inflation dynamics and uncertainty.
*Energy Economics*, 142, 108097. https://doi.org/10.1016/j.eneco.2024.108097
