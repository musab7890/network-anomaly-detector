"""Generate synthetic KPI dataset with labeled anomaly events."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.simulator import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--cells", type=int, default=50)
    ap.add_argument("--out", default="data/synthetic/kpis.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"Generating {args.days} days × {args.cells} cells...")
    df, events = generate(num_cells=args.cells, days=args.days, seed=args.seed)
    df.to_csv(args.out, index=False)
    n_anom = df["is_anomaly"].sum()
    print(f"Saved {len(df):,} rows ({n_anom:,} anomaly points, {len(events)} events) → {args.out}")


if __name__ == "__main__":
    main()
