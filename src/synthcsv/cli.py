import argparse
from . import profile as prof
from . import generate as gen

def main():
    parser = argparse.ArgumentParser(prog="synthcsv", description="Generate synthetic CSVs from a sample CSV.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("profile", help="Profile a CSV and write a JSON schema/profile.")
    p1.add_argument("csv", help="Path to sample CSV")
    p1.add_argument("-o", "--out", default="profile.json", help="Output JSON path")

    p2 = sub.add_parser("generate", help="Generate synthetic CSV from a sample CSV.")
    p2.add_argument("csv", help="Path to sample CSV")
    p2.add_argument("-n", "--rows", type=int, default=1000, help="Number of synthetic rows")
    p2.add_argument("-o", "--out", default="out.csv", help="Output CSV path")
    p2.add_argument("--seed", type=int, default=None, help="Random seed")
    p2.add_argument("--jitter", type=float, default=0.05, help="Numeric jitter (0-1 fraction of std dev, 0 to disable)")
    p2.add_argument("--unique-cols", default="", help="Comma-separated column names to attempt uniqueness")
    p2.add_argument("--constraints", default=None, help="Path to constraints JSON")

    args = parser.parse_args()

    if args.cmd == "profile":
        sch = prof.profile_csv(args.csv)
        prof.write_profile(sch, args.out)
        print(f"Wrote profile to {args.out}")
    elif args.cmd == "generate":
        gen.generate_csv(
            sample_csv=args.csv,
            out_csv=args.out,
            n_rows=args.rows,
            seed=args.seed,
            numeric_jitter=args.jitter,
            unique_cols=[c for c in args.unique_cols.split(",") if c.strip()] or None,
            constraints_path=args.constraints,
        )
        print(f"Wrote synthetic CSV to {args.out}")
