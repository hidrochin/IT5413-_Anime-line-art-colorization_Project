"""Bootstrap 95% intervals over test ids, from the per-image CSVs of `scripts.evaluate --per-image`.

    python -m scripts.bootstrap_ci --mode self_ref --models gan flow_w4.0 controlnet_lora \
        --pairs flow_w4.0:gan --metrics lpips diversity edge_f1

Reads results/per_image/<model>_<mode>.csv. Writes results/bootstrap_<mode>.csv with one row per
(run or pair, metric, stat):
    stat = mean    the run's mean over ids and its percentile interval
    stat = diff    pair "a:b": mean(a) - mean(b), ids resampled jointly (paired), on the ids both runs have
    stat = ratio   pair "a:b": mean(a) / mean(b), same resamples
FID/KID/FD-DINOv2 are set-level metrics and are not bootstrapped here; their spread over seeds is the
`*_std` column of the results CSVs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def resample_means(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """values (n,) or (n, k); idx (n_boot, n) -> bootstrap means (n_boot,) or (n_boot, k)."""
    return values[idx].mean(axis=1)


def interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))


def bootstrap(tables: dict[str, pd.DataFrame], metrics: list[str], pairs: list[tuple[str, str]],
              n_boot: int, level: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name, df in tables.items():
        idx = rng.integers(0, len(df), (n_boot, len(df)))
        for metric in metrics:
            if metric not in df:
                continue
            values = df[metric].to_numpy(float)
            lo, hi = interval(resample_means(values, idx), level)
            rows.append({"run": name, "metric": metric, "stat": "mean", "estimate": values.mean(),
                         "ci_low": lo, "ci_high": hi, "n_ids": len(df)})
    for a, b in pairs:
        both = tables[a].merge(tables[b], on="id", suffixes=("_a", "_b"))
        idx = rng.integers(0, len(both), (n_boot, len(both)))
        for metric in metrics:
            if f"{metric}_a" not in both or f"{metric}_b" not in both:
                continue
            va, vb = both[f"{metric}_a"].to_numpy(float), both[f"{metric}_b"].to_numpy(float)
            ma, mb = resample_means(va, idx), resample_means(vb, idx)
            for stat, est, samples in [("diff", va.mean() - vb.mean(), ma - mb), ("ratio", va.mean() / vb.mean(), ma / mb)]:
                lo, hi = interval(samples, level)
                rows.append({"run": f"{a}:{b}", "metric": metric, "stat": stat, "estimate": est,
                             "ci_low": lo, "ci_high": hi, "n_ids": len(both)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--pairs", nargs="*", default=[], metavar="A:B",
                        help="paired difference and ratio A vs B (A and B also get their own mean rows)")
    parser.add_argument("--metrics", nargs="+", default=["lpips", "diversity", "edge_f1"])
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    pairs = [tuple(p.split(":")) for p in args.pairs]
    names = list(dict.fromkeys(args.models + [m for p in pairs for m in p]))
    tables = {}
    for name in names:
        path = args.results_dir / "per_image" / f"{name}_{args.mode}.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}: run scripts.evaluate --model {name} --mode {args.mode} --per-image {path}")
        tables[name] = pd.read_csv(path)
    out = bootstrap(tables, args.metrics, pairs, args.n_boot, args.level, args.seed)
    path = args.results_dir / f"bootstrap_{args.mode}.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
