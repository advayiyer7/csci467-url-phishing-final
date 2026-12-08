"""Rebuild the complete study in a NEW directory without changing recorded outputs."""

from pathlib import Path
import argparse, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p.add_argument("--compile-pdf", action="store_true")
    a = p.parse_args()
    dest = a.destination.resolve()
    if dest.exists():
        p.error(
            "Destination must not already exist. Choose a new reproduction directory."
        )
    if dest.is_relative_to(ROOT):
        p.error("Destination must be outside the supplied project directory.")
    dest.mkdir(parents=True)
    for f in ROOT.glob("*.py"):
        shutil.copy2(f, dest / f.name)
    for n in ["data", "baseline_source", "tests", "report", "docs", "provenance"]:
        shutil.copytree(
            ROOT / n,
            dest / n,
            ignore=shutil.ignore_patterns(
                "outputs", "qa", "__pycache__", "*.pyc", "*.log", "*.pdf", "*.blg"
            ),
        )
    for n in ["README.md", "requirements.txt", "EXPERIMENT_PLAN.md"]:
        shutil.copy2(ROOT / n, dest / n)
    (dest / "outputs").mkdir()
    (dest / "baselines").mkdir()

    def run(script, *args):
        subprocess.run(
            [sys.executable, str(dest / script), *args], cwd=dest, check=True
        )

    run("baseline_source/run_team.py")
    bo = dest / "baseline_source/outputs"
    for f in (bo / "models").glob("*.joblib"):
        shutil.copy2(f, dest / "baselines" / f.name)
    for n in [
        "thresholds.json",
        "rf_thresholds.json",
        "team_metrics.json",
        "tuning.csv",
        "rf_tuning.csv",
        "rf_no_scheme_tuning.csv",
    ]:
        shutil.copy2(bo / n, dest / "baselines" / n)
    run("classical_extensions.py")
    run("train_neural.py", "--device", a.device)
    run("evaluate_final.py", "--freeze")
    run("evaluate_final.py")
    run("verify_results.py")
    run("verify_slices.py")
    run("verify_cpu_inference.py")
    run("report/build_assets.py")
    if a.compile_pdf:
        subprocess.run(["tectonic", "main.tex"], cwd=dest / "report", check=True)
    print("Reproduction complete:", dest)


if __name__ == "__main__":
    main()
