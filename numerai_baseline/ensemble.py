"""Define an ensemble of trained models.

Example:
    python -m numerai_baseline.ensemble --name live_ensemble \\
        --members live_medium_jupiter_60 live_medium_irina_60

The ensemble's prediction is the weighted mean of its members' per-date
percentile ranks (equal weights unless --weights is given). --tilts adds linear
terms on top (see model.predict), e.g.
    --tilts resid_impact_cost_factor=0.1 resid_adv_20d_factor=-0.1
"""

import argparse
import json

from . import config, data


def parse_tilts(items: list[str]) -> dict[str, float]:
    tilts = {}
    for item in items:
        feature, _, weight = item.partition("=")
        data.split_features([feature])  # raises for an unknown feature
        tilts[feature] = float(weight)
    return tilts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--members", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--tilts", nargs="+", default=[], metavar="FEATURE=WEIGHT")
    args = parser.parse_args()

    weights = args.weights or [1.0] * len(args.members)
    if len(weights) != len(args.members):
        raise SystemExit("--weights needs one value per member")
    for member in args.members:
        booster_path, meta_path = config.model_paths(member)
        if not (booster_path.exists() and meta_path.exists()):
            raise SystemExit(f"member {member} is not a trained single model in {config.MODEL_DIR}")
    definition = {"name": args.name, "members": args.members, "weights": weights}
    if args.tilts:
        definition["tilts"] = parse_tilts(args.tilts)
    _, meta_path = config.model_paths(args.name)
    with open(meta_path, "w") as f:
        json.dump(definition, f, indent=1)
    print(f"saved {meta_path}")


if __name__ == "__main__":
    main()
