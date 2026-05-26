"""Train all detectors on synthetic or real CSV data."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trainer import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/kpis.csv")
    ap.add_argument("--out", default="models/")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    meta = train(args.data, args.out, args.config)
    print("Training complete:", meta)


if __name__ == "__main__":
    main()
