"""Score the simple baselines on the validation matches."""

from soccer_forecast.data import VAL_MATCHES
from soccer_forecast.graphs import load_graphs
from soccer_forecast.metrics import score_matches
from soccer_forecast.model import fitted_line, keep_moving, stand_still

BASELINES = {"stand still": stand_still, "keep moving": keep_moving, "fitted line": fitted_line}


def main() -> None:
    """Print ADE, FDE, and travel for each baseline, per match and overall."""
    graphs = {m: load_graphs([m], k=0, hold_ball=True) for m in VAL_MATCHES}
    for name, predict in BASELINES.items():
        results = score_matches(predict, graphs, device="cpu")
        scores = "  ".join(
            f"{match}: ADE {r['ade']:.3f} FDE {r['fde']:.3f} travel {r['travel']:.2f}"
            for match, r in results.items()
        )
        print(f"{name:12s} {scores}")


if __name__ == "__main__":
    main()
