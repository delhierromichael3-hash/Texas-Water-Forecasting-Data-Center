# Purpose: Search every eligible monthly QLR break date with a parametric bootstrap.
# Inputs: data/clean/legacy monthly series.
# Outputs: output/tables/monthly_qlr checkpoints, candidate profiles and summaries.
# Run from the repository root: uv run python code/12_rerun_monthly_qlr.py

"""Rerun all distinct historical QLR tests over every eligible monthly date.

Preserves the original samples, SARIMA/AR(1) specifications, three-year
minimum segments, Gaussian null simulations, and 199 bootstrap repetitions.
Only the January-only candidate grid is expanded. Results are separate from
the old files. Interrupted bootstrap runs resume from completed replications.
No figures, forecast refits, ADF tests, or KPSS tests are generated.
"""
from __future__ import annotations
import os
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import beta
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data" / "clean" / "qlr_inputs"
OUT = ROOT / "output" / "tables" / "monthly_qlr"
CASES = {
    "original_training": dict(file="monthly_intake_2010_2025.csv", column="self_supplied_gallons", end="2021-12-01", seasonal=True,
        old_script="03b_pre_model_checks.py (same test as 08_qlr_level_break.py)", old_p=.835),
    "original_full": dict(file="monthly_intake_2010_2025.csv", column="self_supplied_gallons", end="2025-12-01", seasonal=True,
        old_script="10_qlr_full_period.py", old_p=.01),
    "consistent_training": dict(file="consistent_reporting_monthly.csv", column="consistent_self_supplied_gallons", end="2021-12-01", seasonal=False,
        old_script="17_consistent_sample_qlr.py", old_p=.435),
}


def read_case(name):
    """Load a QLR input series and enumerate dates leaving at least 36 months per segment."""
    setting = CASES[name]
    source = OLD / setting["file"]
    table = pd.read_csv(source, parse_dates=["date"]).set_index("date").sort_index()
    if table.index.has_duplicates:
        raise ValueError("Duplicate source months.")
    series = table.loc["2010-01-01":setting["end"], setting["column"]] / 1e9
    expected = pd.date_range("2010-01-01", setting["end"], freq="MS")
    if not series.index.equals(expected) or not np.isfinite(series).all():
        raise ValueError(f"{name}: source has incomplete/nonfinite observations.")
    candidates = np.arange(36, len(series) - 36 + 1)
    if setting["seasonal"]:
        baseline = None
    else:
        baseline = np.column_stack([np.ones(len(series))] + [(series.index.month == month).astype(float) for month in range(2, 13)])
    return series, baseline, candidates, hashlib.sha256(source.read_bytes()).hexdigest()


def fit_model(y, x, seasonal, nested=None, prefer_nested=False):
    """Maximize the specified Gaussian error-model likelihood with verified recovery starts."""
    model = SARIMAX(y, exog=x, order=(1, 0, 0),
        seasonal_order=(0, 1, 1, 12) if seasonal else (0, 0, 0, 0), trend="n",
        enforce_stationarity=True, enforce_invertibility=True)
    starts = [None]
    if nested is not None:
        starts.append(np.asarray([nested.get(name, 0.) for name in model.param_names]))
    if prefer_nested:
        # A transformed MA parameter extremely close to the boundary has a
        # nearly flat optimizer gradient. Start slightly inside the same
        # admissible parameter space so the coefficient remains free to move.
        for parameter, name in enumerate(model.param_names):
            if name == "ma.S.L12":
                starts[-1][parameter] = np.clip(starts[-1][parameter], -.98, .98)
        starts.reverse()
    best = None
    attempts = []
    # Default starts match the old scripts. A nested-null start is a recovery
    # for nonconvergence or an alternative that incorrectly fits below null.
    for start in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = model.fit(start_params=start, disp=False, maxiter=1000, cov_type="none")
            except (ValueError, np.linalg.LinAlgError) as error:
                attempts.append(str(error))
                continue
        if result.mle_retvals.get("converged", False) and np.isfinite(result.llf) and np.isfinite(result.params).all():
            if best is None or result.llf > best.llf:
                best = result
            if nested is None or result.llf >= nested["__llf__"] - 1e-5:
                return result
        attempts.append(str(result.mle_retvals))
    if nested is not None and (best is None or best.llf < nested["__llf__"] - 1e-5):
        exact_nested = np.asarray([nested.get(name, 0.) for name in model.param_names])
        # The alternative nests the null at a zero step coefficient. Verify
        # that known feasible point before using a derivative-free recovery.
        if abs(float(model.loglike(exact_nested)) - nested["__llf__"]) > 1e-4:
            raise RuntimeError("Alternative does not reproduce its nested null likelihood.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            recovered = model.fit(start_params=exact_nested, method="powell", disp=False, maxiter=2000, cov_type="none")
            polished = model.fit(start_params=recovered.params, disp=False, maxiter=2000, cov_type="none", pgtol=1e-7, factr=100.)
        for result in [recovered, polished]:
            if result.mle_retvals.get("converged", False) and np.isfinite(result.llf) and np.isfinite(result.params).all():
                if best is None or result.llf > best.llf:
                    best = result
    if best is None or (nested is not None and best.llf < nested["__llf__"] - .001):
        raise RuntimeError("ML fit failed verification: " + " | ".join(attempts))
    return best


def candidate_fit(y, baseline, seasonal, position, nested, prefer_nested=False):
    """Fit one permanent step alternative and calculate its likelihood ratio."""
    step = (np.arange(len(y)) >= position).astype(float)
    x = step[:, None] if baseline is None else np.column_stack([baseline, step])
    result = fit_model(y, x, seasonal, nested, prefer_nested)
    names = result.model.param_names
    params = dict(zip(names, result.params))
    return dict(position=int(position), LR=max(0., 2 * (float(result.llf) - nested["__llf__"])),
        level_shift_billion_gallons=float(result.params[0 if baseline is None else baseline.shape[1]]),
        AR1=float(params["ar.L1"]), seasonal_MA=float(params.get("ma.S.L12", np.nan)),
        log_likelihood=float(result.llf), converged=True)


def bootstrap_replication(name, repetition, values, baseline, candidates, observed):
    """Search all eligible dates in one simulated null sample."""
    seasonal = CASES[name]["seasonal"]
    null = fit_model(values, baseline, seasonal)
    nested = dict(zip(null.model.param_names, null.params))
    nested["__llf__"] = float(null.llf)
    largest = 0.
    peak_position = int(candidates[0])
    for position in candidates:
        result = candidate_fit(values, baseline, seasonal, position, nested, prefer_nested=True)
        if result["LR"] >= largest:
            largest = result["LR"]
            peak_position = int(position)
    # Independently refit the maximizer from the old scripts' default start.
    checked = candidate_fit(values, baseline, seasonal, peak_position, nested, prefer_nested=False)
    largest = max(largest, checked["LR"])
    return dict(replication=repetition, bootstrap_QLR=largest,
                exceeds_observed=bool(largest >= observed),
                optimizer="Null-based starts; default-start verification at maximum")


def write_json(path, value):
    """Write a checkpoint through a temporary file before replacing the destination."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def run(args):
    """Run or resume the requested monthly-grid parametric bootstrap cases."""
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        states = {}
        for name in args.cases:
            series, baseline, candidates, digest = read_case(name)
            print(f"\n{name}: {len(series)} observations; {len(candidates)} MONTHLY candidate dates, "
                  f"{series.index[candidates[0]]:%Y-%m} through {series.index[candidates[-1]]:%Y-%m}.", flush=True)
            metadata = dict(case=name, source_file=(OLD / CASES[name]["file"]).relative_to(ROOT).as_posix(), source_sha256=digest,
                source_column=CASES[name]["column"], sample_start="2010-01", sample_end=CASES[name]["end"][:7],
                observations=len(series), minimum_observations_each_side=36,
                candidate_count=len(candidates), candidates=[str(date.date()) for date in series.index[candidates]],
                order=[1, 0, 0], seasonal_order=[0, 1, 1, 12] if CASES[name]["seasonal"] else [0, 0, 0, 0],
                regressors="None under null; permanent step under alternative" if baseline is None else "Constant and 11 monthly indicators; alternative adds step",
                simulation="First 12 observed values retained; tail conditional on null state at month 13" if baseline is None else "Full stationary AR(1) sample under null with fixed monthly effects",
                repetitions=args.repetitions, seed=2027, originating_old_script=CASES[name]["old_script"],
                old_January_only_p=CASES[name]["old_p"], date_grid="Every monthly date with >=36 observations on each side",
                maxiter=1000, optimize="Observed: default starts. Bootstrap: null-based starts with default-start peak verification; failed starts retried. Same likelihood; no covariance SEs.",
                note="Tests a permanent level shift under the original error specification; no weather/population controls. Conditional parametric bootstrap.")
            meta_path = OUT / f"{name}_settings.json"
            if meta_path.exists():
                previous_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                # Relocation preserves the input identity, verified separately by SHA-256.
                if previous_metadata.get("source_sha256") == digest:
                    previous_metadata["source_file"] = metadata["source_file"]
                # A validated change of optimizer starts does not change the
                # statistical model, seed, simulated samples or candidate grid.
                previous_optimize = previous_metadata.pop("optimize", None)
                comparable_metadata = {key: value for key, value in metadata.items() if key != "optimize"}
                if previous_metadata != comparable_metadata:
                    raise RuntimeError(f"{name}: checkpoint settings differ. Preserve old run before changing settings.")
                if previous_optimize != metadata["optimize"]:
                    write_json(OUT / f"{name}_optimizer_start_update.json", dict(previous=previous_optimize, current=metadata["optimize"],
                        note="Completed default-start replications retained; both maximize the identical likelihood."))
            write_json(meta_path, metadata)
            null = fit_model(series.to_numpy(), baseline, CASES[name]["seasonal"])
            nested = dict(zip(null.model.param_names, null.params)); nested["__llf__"] = float(null.llf)
            candidate_path = OUT / f"{name}_candidates.csv"
            if candidate_path.exists():
                records = pd.read_csv(candidate_path)
                if records.position.tolist() != candidates.tolist():
                    raise ValueError("Observed checkpoint candidate grid mismatch.")
            else:
                futures = [pool.submit(candidate_fit, series.to_numpy(), baseline, CASES[name]["seasonal"], int(position), nested) for position in candidates]
                records = []
                for future in as_completed(futures):
                    records.append(future.result())
                records = pd.DataFrame(records).sort_values("position").reset_index(drop=True)
                records.insert(0, "candidate_break", [series.index[position].date().isoformat() for position in records.position])
                records.to_csv(candidate_path, index=False)
            observed = float(records.LR.max()); best = records.loc[records.LR.idxmax()]
            print(f"{name}: observed search complete. Maximum LR={observed:.6f}; strongest candidate={best.candidate_break}. Bootstrap pending.", flush=True)
            if not CASES[name]["seasonal"] and (abs(nested["ar.L1"]) >= .98 or records.AR1.abs().max() >= .98):
                raise RuntimeError("Consistent-sample AR coefficient near the stationarity boundary; inspect before bootstrap.")
            # Null values reproduce the old simulation design and random seed.
            rng = np.random.default_rng(2027)
            simulated = []
            for repetition in range(args.repetitions):
                if CASES[name]["seasonal"]:
                    tail = null.simulate(nsimulations=len(series)-12, anchor=12, rng=rng)
                    values = np.r_[series.iloc[:12].to_numpy(), np.asarray(tail).reshape(-1)]
                else:
                    values = np.asarray(null.simulate(nsimulations=len(series), anchor=0, rng=rng)).reshape(-1)
                simulated.append(values)
            boot_path = OUT / f"{name}_bootstrap.csv"
            done = pd.read_csv(boot_path).to_dict("records") if boot_path.exists() else []
            completed = {int(row["replication"]) for row in done}
            for recovery_path in OUT.glob(f"{name}_recovered_*.json"):
                recovered = json.loads(recovery_path.read_text(encoding="utf-8"))
                if recovered["case"] != name or recovered["source_sha256"] != digest:
                    raise ValueError("Recovery file provenance mismatch.")
                replication = int(recovered["replication"])
                if replication not in completed:
                    if not np.isfinite(recovered["bootstrap_QLR"]) or recovered["bootstrap_QLR"] < 0:
                        raise ValueError("Invalid recovered likelihood ratio.")
                    done.append({key: value for key, value in recovered.items() if key not in ["case", "source_sha256"]})
                    completed.add(replication)
                    print(f"{name}: restored verified recovered replication {replication}.", flush=True)
            if done:
                pd.DataFrame(done).sort_values("replication").to_csv(boot_path, index=False)
            if len(completed) != len(done) or not completed <= set(range(args.repetitions)):
                raise ValueError("Invalid bootstrap checkpoint replication IDs.")
            states[name] = dict(series=series, baseline=baseline, candidates=candidates, records=records, observed=observed,
                best=best, simulated=simulated, done=done, completed=completed, boot_path=boot_path,
                null_params={key: float(value) for key, value in nested.items()})
        pending = {}
        # Interleave cases so progress is visible for all three tests.
        for repetition in range(args.repetitions):
            for name, state in states.items():
                if repetition not in state["completed"]:
                    future = pool.submit(bootstrap_replication, name, repetition, state["simulated"][repetition], state["baseline"], state["candidates"], state["observed"])
                    pending[future] = name
        failures = []
        for future in as_completed(pending):
            name = pending[future]
            try:
                result = future.result()
            except Exception as error:
                failures.append(dict(case=name, error=str(error)))
                write_json(OUT / "bootstrap_failures.json", failures)
                print(f"{name}: replication failed verification and was NOT counted: {error}", flush=True)
                continue
            state = states[name]
            state["done"].append(result)
            pd.DataFrame(state["done"]).sort_values("replication").to_csv(state["boot_path"], index=False)
            completed_count = len(state["done"])
            if completed_count % 5 == 0 or completed_count == args.repetitions:
                print(f"{name}: bootstrap {completed_count}/{args.repetitions} complete; elapsed {(time.monotonic()-started)/60:.1f} minutes.", flush=True)
            write_json(OUT / "progress.json", {key: dict(completed=len(value["done"]), required=args.repetitions,
                observed_QLR=value["observed"], strongest_month=str(value["best"].candidate_break)) for key, value in states.items()})
        if failures:
            raise RuntimeError("Some bootstrap fits failed. Completed replications were saved; failed replications must be repaired and rerun before reporting p-values.")
        for name, state in states.items():
            values = np.asarray([row["bootstrap_QLR"] for row in state["done"]])
            if len(values) != args.repetitions:
                raise ValueError("Bootstrap incomplete; no final p-value reported.")
            exceedances = int((values >= state["observed"]).sum())
            p = (1 + exceedances) / (args.repetitions + 1)
            lower = 0. if exceedances == 0 else float(beta.ppf(.025, exceedances, args.repetitions-exceedances+1))
            upper = 1. if exceedances == args.repetitions else float(beta.ppf(.975, exceedances+1, args.repetitions-exceedances))
            row = dict(case=name, sample_start="2010-01", sample_end=CASES[name]["end"][:7], candidate_count=len(state["candidates"]),
                strongest_candidate=str(state["best"].candidate_break), QLR=state["observed"], bootstrap_p=p,
                bootstrap_repetitions=args.repetitions, exceedances=exceedances, monte_carlo_SE=float(np.sqrt(p*(1-p)/args.repetitions)),
                monte_carlo_binomial_lower_95=lower, monte_carlo_binomial_upper_95=upper,
                old_January_only_p=CASES[name]["old_p"], null_AR1=state["null_params"]["ar.L1"],
                null_seasonal_MA=state["null_params"].get("ma.S.L12", np.nan),
                largest_absolute_alternative_AR1=float(state["records"].AR1.abs().max()))
            summaries.append(row)
            pd.DataFrame([row]).to_csv(OUT / f"{name}_summary.csv", index=False)
        summary = pd.DataFrame(summaries)
        summary.to_csv(OUT / "monthly_qlr_summary.csv", index=False)
        write_json(OUT / "progress.json", {key: dict(completed=len(value["done"]), required=args.repetitions,
            observed_QLR=value["observed"], strongest_month=str(value["best"].candidate_break)) for key, value in states.items()})
        if (OUT / "bootstrap_failures.json").exists():
            write_json(OUT / "bootstrap_failure_resolution.json", {
                "all_replication_IDs_present": True, "unresolved_failed_replications": 0,
                "note": "The failure file is retained as numerical-run history; all final tests contain every requested replication."})
        write_json(OUT / "completed.json", {"completed_UTC": datetime.now(timezone.utc).isoformat(), "cases": args.cases,
            "repetitions": args.repetitions, "elapsed_minutes": (time.monotonic()-started)/60,
            "recovered_replications": [path.name for path in OUT.glob("*_recovered_*.json")],
            "note": "Every replication ID is present; no failed replications were discarded from the final p-values."})
        print("\nCOMPLETED MONTHLY QLR RESULTS\n" + summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2)-2)))
    parser.add_argument("--repetitions", type=int, default=199)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--output-dir", type=Path, default=OUT,
        help="Checkpoint directory; use a new directory for an independent fresh run.")
    arguments = parser.parse_args()
    OUT = arguments.output_dir.resolve()
    run(arguments)
