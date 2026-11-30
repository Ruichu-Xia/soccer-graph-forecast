"""Print each version's validation scores in outputs/, averaged over its seeds."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from soccer_forecast.data import VAL_MATCHES

OUTPUT_DIR = Path("outputs")


def spread(values: list[float]) -> str:
    """Format the mean and, with more than one seed, the standard deviation across seeds."""
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def main() -> None:
    """Group runs whose folder names differ only in the seed, and print one row per group."""
    groups = defaultdict(list)
    for path in sorted(OUTPUT_DIR.glob("*/metrics.json")):
        version = path.parent.name.rsplit("_seed-", 1)[0]
        groups[version].append(json.loads(path.read_text()))

    width = max(len(version) for version in groups)
    matches = "".join(f"  {'ADE ' + match:>10s}" for match in VAL_MATCHES)
    print(f"{'version':{width}s}  seeds  {'ADE':13s}  {'FDE':13s}  travel{matches}")
    for version, runs in groups.items():
        ade = spread([run["all"]["ade"] for run in runs])
        fde = spread([run["all"]["fde"] for run in runs])
        # Runs from before travel was measured have none.
        travel = [run["all"]["travel"] for run in runs if "travel" in run["all"]]
        travel = f"{np.mean(travel):6.2f}" if travel else f"{'-':>6s}"
        by_match = "".join(f"  {np.mean([run[m]['ade'] for run in runs]):10.3f}" for m in VAL_MATCHES)
        print(f"{version:{width}s}  {len(runs):5d}  {ade:13s}  {fde:13s}  {travel}{by_match}")


if __name__ == "__main__":
    main()
