"""Run Numerai's official diagnostics on a model's validation predictions.

Examples:
    python -m numerai_baseline.diagnostics                        # write outputs/diagnostics_<model>.csv only
    python -m numerai_baseline.diagnostics --upload               # also upload it and wait for the official scores
    python -m numerai_baseline.diagnostics --diagnostics-id <id>  # fetch the scores of an earlier upload

The file holds the dates validate.py scores. When outputs/validation_per_date.csv has
this model's local scores, the official ones are compared with them. Numerai warns
that running diagnostics again and again overfits to the validation data: treat it as
a final check.

--upload and --diagnostics-id need NUMERAI_PUBLIC_ID, NUMERAI_SECRET_KEY and
NUMERAI_MODEL_NAME (or --numerai-model), like submit.py.
"""

import argparse
import json
import os
import time

import pandas as pd
import requests
from numerapi import NumerAPI

from . import config, model, validate

SUMMARY_FIELDS = [
    "status", "message", "dataVersion", "targetName", "benchmarkModelName",
    "erasAcceptedCount", "erasMissing", "tickersSubmittedCount", "tickersAcceptedCount",
    "validationNeutralCorrMean", "validationNeutralCorrStd", "validationNeutralCorrSharpe",
    "validationNeutralCorrMaxDrawdown", "validationBmcMean",
    "validationChurnMean", "validationChurnStd",
]
# Official per-date field -> metric in validate.py's per-date output.
LOCAL_METRICS = {"validationNeutralCorr": "ncorr", "validationBmc": "bmc", "validationChurn": "churn"}
PER_DATE_FIELDS = ["era"] + list(LOCAL_METRICS)
LOCAL_SCORES = config.OUTPUT_DIR / "validation_per_date.csv"


def build_predictions(model_name: str) -> pd.DataFrame:
    """Validation predictions as numerai_ticker, date, prediction (per-date rank in (0, 1))."""
    members, tilts = model.load(model_name), model.load_tilts(model_name)
    if model.trained_on_validation(members):
        raise SystemExit(f"{model_name} was trained on validation.parquet; its diagnostics would be in-sample")
    features = model.feature_union(members, list(tilts))
    frame, matrix = validate.load_validation(features, validate.embargo_cutoff(members))
    combined = model.predict(members, matrix, frame[config.DATE_COL], tilts)
    by_date = pd.Series(combined).groupby(frame[config.DATE_COL].to_numpy())
    prediction = (by_date.rank() - 0.5) / by_date.transform("size")
    assert prediction.between(0, 1, inclusive="neither").all()
    return pd.DataFrame({
        config.ID_COL: frame[config.ID_COL].to_numpy(),
        config.DATE_COL: frame[config.DATE_COL].to_numpy(),
        "prediction": prediction.round(6).to_numpy(),
    })


def upload(napi: NumerAPI, path, model_id: str) -> str:
    """Upload a predictions file and start a diagnostics run; returns its id.

    Unlike NumerAPI.upload_diagnostics this stops when the file transfer fails, so a
    failed transfer never registers an empty run.
    """
    auth = napi.raw_query(
        """query($filename: String!, $tournament: Int!, $modelId: String) {
             diagnosticsUploadAuth(filename: $filename, tournament: $tournament, modelId: $modelId) { filename url }
           }""",
        {"filename": os.path.basename(path), "tournament": napi.tournament_id, "modelId": model_id},
        authorization=True,
    )["data"]["diagnosticsUploadAuth"]
    with open(path, "rb") as f:
        requests.put(auth["url"], data=f, timeout=1800).raise_for_status()
    created = napi.raw_query(
        """mutation($filename: String!, $tournament: Int!, $modelId: String) {
             createDiagnostics(filename: $filename, tournament: $tournament, modelId: $modelId) { id }
           }""",
        {"filename": auth["filename"], "tournament": napi.tournament_id, "modelId": model_id},
        authorization=True,
    )
    return created["data"]["createDiagnostics"]["id"]


def fetch(napi: NumerAPI, model_id: str, diagnostics_id: str) -> dict:
    query = """query($id: String, $modelId: String!) {
                 diagnostics(id: $id, modelId: $modelId) { id %s perEraDiagnostics { %s } }
               }""" % (" ".join(SUMMARY_FIELDS), " ".join(PER_DATE_FIELDS))
    runs = napi.raw_query(query, {"id": diagnostics_id, "modelId": model_id}, authorization=True)["data"]["diagnostics"]
    (run,) = [r for r in runs if r["id"] == diagnostics_id]
    return run


def wait_for(napi: NumerAPI, model_id: str, diagnostics_id: str, wait_minutes: float) -> dict:
    """Poll until the run reports scores or a message, or the time is up."""
    deadline = time.time() + wait_minutes * 60
    last_status = None
    while True:
        run = fetch(napi, model_id, diagnostics_id)
        if run["status"] != last_status:
            last_status = run["status"]
            print(f"diagnostics status: {last_status}", flush=True)
        if run["validationNeutralCorrMean"] is not None or run["message"] or time.time() >= deadline:
            return run
        time.sleep(30)


def compare_with_local(run: dict, model_name: str) -> None:
    """Print how far validate.py's per-date scores are from the official ones."""
    if not LOCAL_SCORES.exists():
        print(f"no local scores at {LOCAL_SCORES}; run validate.py to compare")
        return
    official = pd.DataFrame(run["perEraDiagnostics"])
    official.index = pd.to_datetime(official.pop("era"), format="%Y%m%d").dt.strftime("%Y-%m-%d")
    local = pd.read_csv(LOCAL_SCORES, index_col=0)
    for field, metric in LOCAL_METRICS.items():
        column = f"{metric}:{model_name}"
        if column not in local.columns:
            print(f"{metric:6s} no local scores for {model_name} in {LOCAL_SCORES}")
            continue
        both = pd.concat([official[field], local[column]], axis=1, join="inner", keys=["official", "local"]).dropna()
        gap = (both["official"] - both["local"]).abs().max()
        print(f"{metric:6s} official {both['official'].mean():.6f}  local {both['local'].mean():.6f}  "
              f"largest per-date gap {gap:.1e} on {len(both)} dates")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=config.VALIDATION_MODEL, help="trained model in models/")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--diagnostics-id", help="fetch this earlier run instead of predicting")
    parser.add_argument("--numerai-model", default=os.environ.get("NUMERAI_MODEL_NAME"),
                        help="name of the model slot on numer.ai")
    parser.add_argument("--wait-minutes", type=float, default=60, help="how long to wait for the scores")
    args = parser.parse_args()

    napi, model_id = NumerAPI(), None
    if args.upload or args.diagnostics_id:
        if not (os.environ.get("NUMERAI_PUBLIC_ID") and os.environ.get("NUMERAI_SECRET_KEY")):
            raise SystemExit("the Numerai API needs NUMERAI_PUBLIC_ID and NUMERAI_SECRET_KEY")
        if not args.numerai_model:
            raise SystemExit("needs --numerai-model or NUMERAI_MODEL_NAME")
        models = napi.get_models()
        if args.numerai_model not in models:
            raise SystemExit(f"model {args.numerai_model!r} not found on this account; have {sorted(models)}")
        model_id = models[args.numerai_model]

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    diagnostics_id = args.diagnostics_id
    if not diagnostics_id:
        predictions = build_predictions(args.name)
        path = config.OUTPUT_DIR / f"diagnostics_{args.name}.csv"
        predictions.to_csv(path, index=False)
        dates = predictions[config.DATE_COL]
        print(f"wrote {len(predictions):,} predictions on {dates.nunique()} dates "
              f"({dates.min()} to {dates.max()}) to {path}")
        if not args.upload:
            return
        diagnostics_id = upload(napi, path, model_id)
        print(f"uploaded to {args.numerai_model}: diagnostics {diagnostics_id}", flush=True)

    run = wait_for(napi, model_id, diagnostics_id, args.wait_minutes)
    result_path = config.OUTPUT_DIR / f"diagnostics_{diagnostics_id}.json"
    with open(result_path, "w") as f:
        json.dump(run, f, indent=1)
    for field in SUMMARY_FIELDS:
        print(f"{field:34s} {run[field]}")
    print(f"per-date scores for {len(run['perEraDiagnostics'] or [])} dates saved to {result_path}")
    if run["perEraDiagnostics"]:
        compare_with_local(run, args.name)


if __name__ == "__main__":
    main()
