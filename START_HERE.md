# Where to find the original work in the final project

The final-draft project now contains the original components still needed for
the paper. You do not need to copy or run the entire older project.

| Need | Run or open |
|---|---|
| Original Figures 1–4 and Table 2, using the 2010–2021 identification sample | `code/14_export_historical_exhibits.py` |
| Original unadjusted SARIMA/ETS/seasonal-naive comparison, including the comparison with controlled models | `code/15_original_model_comparison.py` |
| Rebuild original and consistent-reporting inputs for the QLR checks | `code/03c_prepare_qlr_inputs.py` |
| Corrected monthly-grid QLR results | Existing `output/tables/monthly_qlr/monthly_qlr_summary.csv` |
| Rerun or resume corrected monthly-grid QLR tests | Existing `code/12_rerun_monthly_qlr.py` |

The QLR input CSVs are already present in `data/clean/qlr_inputs/` and were
checked against the saved test-input hashes. Script 12 now reads those local
files. Relocating inputs does not change the model, date grid, seed, bootstrap
replications or p-values, and does not require another QLR run.

Script 14 saves Figures 1–4 to `output/figures/` and Table 2 as
`output/figures/table_2_stationarity.png`. Script 15 saves numeric results to
`output/tables/original_*` and its comparison plot to `output/figures/`.
The original numeric comparison results have already been copied over.

Existing controlled-model scripts 01–13 and their results remain in place.
Script 04 uses the initial 2010–2019 sample; script 14 reproduces the paper's
separate 2010–2021 descriptive identification plots and stationarity table.

No old January-only QLR scripts or rolling DM comparison are added to the
current workflow. The original project is retained as an archive.

## Source-data coverage audit

Run code/00_inspect_source_data.py to reproduce the whole-source utility counts used to justify starting in 2010. It also exports water-type record counts (these are not volume shares). See OLD_PROJECT_FILE_AUDIT.csv for the disposition of all 31 original Python scripts and every old top-level file.

