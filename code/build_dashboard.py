"""Build the static Quarto dashboard from committed study results.

Inputs: data/clean/model_monthly.csv, output/tables, paper/texas-water-intake.pdf.
Outputs: dashboard's downloadable resources and the deployable docs directory.
Run: uv run python code/build_dashboard.py
No analysis models are fitted by this command.
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def find_quarto():
    """Locate Quarto on PATH or in its standard Windows user-install directory."""
    executable = shutil.which("quarto")
    if executable:
        return executable
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Quarto/bin/quarto.exe"
    if local.is_file():
        return str(local)
    raise FileNotFoundError("Install Quarto 1.10.18 or newer and put quarto on PATH.")


def main():
    """Copy dashboard downloads, render Quarto, and verify the deployable files."""
    destination = ROOT / "dashboard"
    downloads = destination / "downloads"
    downloads.mkdir(exist_ok=True)
    copies = {
        ROOT / "paper/texas-water-intake.pdf": destination / "paper.pdf",
        ROOT / "data/clean/model_monthly.csv": downloads / "model_monthly.csv",
        ROOT / "output/tables/figure_6_monthly_intervals.csv": downloads / "monthly_predictions.csv",
        ROOT / "output/tables/controlled_benchmarks_validation_scores.csv": downloads / "validation_scores.csv",
        ROOT / "output/tables/cumulative_gap_primary_checks.csv": downloads / "cumulative_gap_tests.csv",
    }
    for source, target in copies.items():
        if not source.is_file():
            raise FileNotFoundError(f"Required dashboard input missing: {source.relative_to(ROOT)}")
        shutil.copyfile(source, target)
    # Bundle the exact Plotly runtime installed with this environment.
    from plotly.offline import get_plotlyjs
    (destination / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    environment = os.environ.copy()
    environment["QUARTO_PYTHON"] = sys.executable
    environment["PYTHONUTF8"] = "1"
    subprocess.run([find_quarto(), "render"], cwd=destination, env=environment, check=True)
    (ROOT / "docs/.nojekyll").touch()
    for relative in ["index.html", "paper.pdf", "downloads/monthly_predictions.csv"]:
        if not (ROOT / "docs" / relative).is_file():
            raise RuntimeError(f"Quarto did not copy {relative}")
    print(f"Dashboard ready: {ROOT / 'docs/index.html'}")


if __name__ == "__main__":
    main()

