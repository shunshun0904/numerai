"""Predict the current live round and optionally upload the predictions.

Examples:
    python -m numerai_baseline.submit                 # write outputs/prediction_<round>.csv only
    python -m numerai_baseline.submit --upload        # also upload it

--upload needs an API key with the "Upload submissions" scope in the environment
variables NUMERAI_PUBLIC_ID and NUMERAI_SECRET_KEY, and the name of the Numerai
model slot to submit to in NUMERAI_MODEL_NAME (or --numerai-model).
"""

import argparse
import os
import time

import pandas as pd
from numerapi import NumerAPI

from . import config, data, model


def build_submission(model_name: str) -> pd.DataFrame:
    members, tilts = model.load(model_name), model.load_tilts(model_name)
    features = model.feature_union(members, list(tilts))

    live, matrix = data.load_live(features)
    print(f"live data: {len(live):,} stocks, date {sorted(live[config.DATE_COL].unique())}, "
          f"model {model_name} ({len(members)} member(s), tilts {tilts or 'none'})")

    combined = model.predict(members, matrix, live[config.DATE_COL], tilts)
    submission = pd.DataFrame({
        config.ID_COL: live[config.ID_COL].to_numpy(),
        "prediction": pd.Series(combined).rank(pct=True).to_numpy(),
    })
    assert submission["prediction"].between(0, 1).all() and submission["prediction"].notna().all()
    assert submission["prediction"].std() > 0, "constant predictions"
    return submission


def wait_until_open(napi: NumerAPI, wait_minutes: float) -> bool:
    """Wait up to `wait_minutes` for a round to take submissions.

    numerapi's check_round_open is true from a round's opening until its staking
    deadline (about an hour later on Tuesday-Friday, Sunday 16:00 UTC for Saturday's
    round), not until the round closes, so a run that starts before the day's round
    opens waits for it even while the previous round has not closed yet.
    """
    deadline = time.time() + wait_minutes * 60
    while True:
        if napi.check_round_open():
            return True
        if time.time() >= deadline:
            return False
        time.sleep(60)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=config.LIVE_MODEL, help="trained model in models/")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--numerai-model", default=os.environ.get("NUMERAI_MODEL_NAME"),
                        help="name of the model slot on numer.ai")
    parser.add_argument("--wait-minutes", type=float, default=0,
                        help="with --upload: wait up to this long for the round to open")
    args = parser.parse_args()

    napi = NumerAPI()  # reads NUMERAI_PUBLIC_ID / NUMERAI_SECRET_KEY if set
    model_id = None
    if args.upload:
        if not (os.environ.get("NUMERAI_PUBLIC_ID") and os.environ.get("NUMERAI_SECRET_KEY")):
            raise SystemExit("--upload needs NUMERAI_PUBLIC_ID and NUMERAI_SECRET_KEY")
        if not args.numerai_model:
            raise SystemExit("--upload needs --numerai-model or NUMERAI_MODEL_NAME")
        models = napi.get_models()
        if args.numerai_model not in models:
            raise SystemExit(f"model {args.numerai_model!r} not found on this account; have {sorted(models)}")
        model_id = models[args.numerai_model]
        # Live data for a round is only published once the round opens.
        if not wait_until_open(napi, args.wait_minutes):
            raise SystemExit("no round is open for submissions right now")

    current_round = napi.get_current_round()
    submission = build_submission(args.name)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    path = config.OUTPUT_DIR / f"prediction_{current_round}.csv"
    submission.to_csv(path, index=False)
    print(f"round {current_round}: wrote {len(submission):,} predictions to {path}")

    if args.upload:
        submission_id = napi.upload_predictions(str(path), model_id=model_id)
        print(f"uploaded to {args.numerai_model}: submission {submission_id}")


if __name__ == "__main__":
    main()
