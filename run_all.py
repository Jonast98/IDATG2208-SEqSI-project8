"""Reproduce the whole study with one command: train all models, evaluate them, and analyze the results.

    python run_all.py --data-root data

Completed training runs are skipped, so the command can simply be restarted after an interruption.
Use --analysis-only to rebuild the tables and figures from existing results/ on a CPU.
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import argparse
import subprocess
import sys

DATASETS = ("cifar10", "fashion_mnist")
LONG_VARIANTS = ("standard", "seqsi", "standard_bn")
LONG_SEEDS = ("5", "7", "42")


def run(*arguments):
    """Run one step with the same Python interpreter, and stop if it fails."""
    print(">", "python", *arguments, flush=True)
    subprocess.run([sys.executable, *arguments], check=True)


# AI-assisted (Claude): pipeline that runs tests, training, evaluation and analysis in order.
def main():
    """Run the study step by step, stopping at the first step that fails.

    Without --analysis-only: unit tests, training and evaluation on both datasets, the
    exploratory 100-epoch runs, and then the analysis. With --analysis-only: only the
    analysis, which rebuilds all tables and figures from the saved results.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--analysis-only", action="store_true", help="only rebuild tables and figures")
    args = parser.parse_args()

    if not args.analysis_only:
        run("-m", "unittest", "discover", "tests")
        for dataset in DATASETS:
            run("train.py", "--dataset", dataset, "--data-root", args.data_root)
        for dataset in DATASETS:
            run("evaluate.py", "--dataset", dataset, "--data-root", args.data_root)
        # Exploratory check, decided after the main results: three variants trained for 100 epochs.
        run("train.py", "--dataset", "cifar10", "--data-root", args.data_root, "--out", "runs_long",
            "--variants", *LONG_VARIANTS, "--seeds", *LONG_SEEDS, "--epochs", "100")
        run("evaluate.py", "--dataset", "cifar10", "--data-root", args.data_root, "--runs", "runs_long",
            "--out", "results_long")
    run("analyze.py")


if __name__ == "__main__":
    main()
