"""Train LightGBM models on the v6 training data, one per target.

Examples:
    python -m numerai_baseline.train                       # train.parquet only -> for validation
    python -m numerai_baseline.train --include-validation  # train + validation -> for live rounds
    python -m numerai_baseline.train --targets target_jupiter_60 target_irina_60
    python -m numerai_baseline.train --feature-set all_fr  # also the float and residual features

Models are saved as models/<prefix>_<feature set>_<target>, where the prefix is
"train" or "live" depending on --include-validation.
"""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from . import config, data


class MatrixRows(lgb.Sequence):
    """Feeds a data.Matrix to LightGBM in float32 batches.

    LightGBM copies a plain numpy/pandas input to float32 in one piece, which
    quadruples memory for the int8 features. A Sequence is converted batch by batch.
    """

    def __init__(self, matrix: data.Matrix, batch_size: int = 200_000):
        self.matrix = matrix
        self.batch_size = batch_size

    def __getitem__(self, idx):
        # LightGBM samples single rows to build bins and requires float64 there;
        # batches (slices) are pushed as float32 to halve the temporary copy.
        if isinstance(idx, (int, np.integer)):
            return self.matrix.rows(idx, dtype=np.float64)
        return self.matrix.rows(idx, dtype=np.float32)

    def __len__(self):
        return len(self.matrix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", default=[config.TARGET])
    parser.add_argument("--feature-set", default=config.FEATURE_SET,
                        help="small, medium or all, optionally followed by _ and extras: f = float features, "
                             "r = residual features, l = liquidity residual features only (e.g. all_fr)")
    parser.add_argument("--prefix", help='model name prefix (default "train" or "live")')
    parser.add_argument("--include-validation", action="store_true",
                        help="also train on validation.parquet; such a model cannot be validated on it")
    parser.add_argument("--date-stride", type=int, default=config.DATE_STRIDE,
                        help="use every n-th weekly date; 1 = all dates (needs far more memory)")
    parser.add_argument("--date-offset", type=int, default=0,
                        help="first date to use within each stride; a non-zero offset adds _o<offset> to the name")
    parser.add_argument("--num-boost-round", type=int, default=config.NUM_BOOST_ROUND)
    parser.add_argument("--max-depth", type=int, default=config.LGBM_PARAMS["max_depth"])
    parser.add_argument("--num-leaves", type=int, default=config.LGBM_PARAMS["num_leaves"])
    parser.add_argument("--num-threads", type=int, default=0, help="0 = all cores")
    args = parser.parse_args()

    prefix = args.prefix or ("live" if args.include_validation else "train")
    files = ["train.parquet"] + (["validation.parquet"] if args.include_validation else [])
    data.download(["features.json"] + files)
    features = data.load_feature_names(args.feature_set)

    metas, matrices = [], []
    for filename in files:
        meta, matrix = data.load_matrix(filename, features, args.targets, date_stride=args.date_stride,
                                        date_offset=args.date_offset)
        print(f"{filename}: {len(meta):,} rows, {meta[config.DATE_COL].nunique()} dates "
              f"({meta[config.DATE_COL].min()} to {meta[config.DATE_COL].max()}), {len(features)} features",
              flush=True)
        assert matrix.names == features
        metas.append(meta)
        matrices.append(matrix)
    last_date = max(m[config.DATE_COL].max() for m in metas)
    labels = {
        target: np.concatenate([m[target].to_numpy(dtype=np.float32) for m in metas])
        for target in args.targets
    }
    del metas, meta, matrix  # the loop variables would keep the last matrix alive

    # The binned dataset is built once and reused for every target.
    train_set = lgb.Dataset(
        [MatrixRows(m) for m in matrices], label=labels[args.targets[0]],
        feature_name=features, free_raw_data=True,
    )
    lgbm_params = dict(config.LGBM_PARAMS, max_depth=args.max_depth, num_leaves=args.num_leaves)
    params = dict(lgbm_params, num_threads=args.num_threads, seed=0)
    train_set.construct()
    n_rows = train_set.num_data()
    del matrices

    config.MODEL_DIR.mkdir(exist_ok=True)
    for target in args.targets:
        train_set.set_label(labels[target])
        start = time.time()
        booster = lgb.train(params, train_set, num_boost_round=args.num_boost_round)
        minutes = (time.time() - start) / 60
        name = config.model_name(prefix, args.feature_set, target) + (f"_o{args.date_offset}" if args.date_offset else "")
        booster_path, meta_path = config.model_paths(name)
        booster.save_model(str(booster_path))
        with open(meta_path, "w") as f:
            json.dump({
                "name": name,
                "data_version": config.DATA_VERSION,
                "target": target,
                "feature_set": args.feature_set,
                "features": features,
                "trained_on": files,
                "date_stride": args.date_stride,
                "date_offset": args.date_offset,
                "last_train_date": last_date,
                "n_rows": n_rows,
                "lgbm_params": lgbm_params,
                "num_boost_round": args.num_boost_round,
            }, f, indent=1)
        print(f"{name}: {booster.num_trees()} trees on {n_rows:,} rows in {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
