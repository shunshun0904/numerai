"""Train a LightGBM model on the v6 training data.

Examples:
    python -m numerai_baseline.train                       # train.parquet only -> for validation
    python -m numerai_baseline.train --include-validation  # train + validation -> for live rounds
"""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from . import config, data


class Int8Rows(lgb.Sequence):
    """Feeds an int8 matrix to LightGBM in float32 batches.

    LightGBM copies a plain numpy/pandas input to float32 in one piece, which
    quadruples memory for these int8 features. A Sequence is converted batch by batch.
    """

    def __init__(self, matrix: np.ndarray, batch_size: int = 200_000):
        self.matrix = matrix
        self.batch_size = batch_size

    def __getitem__(self, idx):
        # LightGBM samples single rows to build bins and requires float64 there;
        # batches (slices) are pushed as float32 to halve the temporary copy.
        if isinstance(idx, (int, np.integer)):
            return self.matrix[idx].astype(np.float64)
        return self.matrix[idx].astype(np.float32)

    def __len__(self):
        return len(self.matrix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", help="model name (default depends on --include-validation)")
    parser.add_argument("--include-validation", action="store_true",
                        help="also train on validation.parquet; such a model cannot be validated on it")
    parser.add_argument("--date-stride", type=int, default=1,
                        help="use every n-th weekly date to train faster (default: all dates)")
    parser.add_argument("--num-boost-round", type=int, default=config.NUM_BOOST_ROUND)
    parser.add_argument("--num-threads", type=int, default=0, help="0 = all cores")
    args = parser.parse_args()

    name = args.name or ("lgbm_medium_live" if args.include_validation else "lgbm_medium_train")
    files = ["train.parquet"] + (["validation.parquet"] if args.include_validation else [])
    data.download(["features.json"] + files)
    features = data.load_feature_names()

    metas, matrices = [], []
    for filename in files:
        meta, matrix = data.load_matrix(filename, features, config.TARGET, date_stride=args.date_stride)
        print(f"{filename}: {len(meta):,} rows, {meta[config.DATE_COL].nunique()} dates "
              f"({meta[config.DATE_COL].min()} to {meta[config.DATE_COL].max()})")
        metas.append(meta)
        matrices.append(matrix)

    label = np.concatenate([m[config.TARGET].to_numpy(dtype=np.float32) for m in metas])
    last_date = max(m[config.DATE_COL].max() for m in metas)
    n_rows = len(label)

    train_set = lgb.Dataset(
        [Int8Rows(m) for m in matrices], label=label, feature_name=features, free_raw_data=True
    )
    params = dict(config.LGBM_PARAMS, num_threads=args.num_threads, seed=0)
    start = time.time()
    booster = lgb.train(
        params, train_set, num_boost_round=args.num_boost_round,
        callbacks=[lgb.log_evaluation(0)],
    )
    minutes = (time.time() - start) / 60
    print(f"trained {booster.num_trees()} trees on {n_rows:,} rows in {minutes:.1f} min")

    config.MODEL_DIR.mkdir(exist_ok=True)
    booster_path, meta_path = config.model_paths(name)
    booster.save_model(str(booster_path))
    with open(meta_path, "w") as f:
        json.dump({
            "name": name,
            "data_version": config.DATA_VERSION,
            "target": config.TARGET,
            "feature_set": config.FEATURE_SET,
            "features": features,
            "trained_on": files,
            "date_stride": args.date_stride,
            "last_train_date": last_date,
            "n_rows": n_rows,
            "lgbm_params": config.LGBM_PARAMS,
            "num_boost_round": args.num_boost_round,
        }, f, indent=1)
    print(f"saved {booster_path} and {meta_path}")


if __name__ == "__main__":
    main()
