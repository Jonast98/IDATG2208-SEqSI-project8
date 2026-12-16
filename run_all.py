"""Reproduce the whole study with one command: train all models, evaluate them, and analyze the results.

    python run_all.py --data-root data

Completed training runs are skipped, so the command can simply be restarted after an interruption.
Use --analysis-only to rebuild the tables and figures from existing results/ on a CPU.
"""
import argparse
import subprocess
import sys

DATASETS = ("cifar10", "fashion_mnist")


def run(*arguments):
    print(">", "python", *arguments, flush=True)
    subprocess.run([sys.executable, *arguments], check=True)


def main():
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
    run("analyze.py")


if __name__ == "__main__":
    main()
