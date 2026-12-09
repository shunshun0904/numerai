# numerai

Numerai（Classic）トーナメント向けのベースライン。v6.0 "Unity" データで LightGBM を学習し、検証スコアを計算し、毎ラウンドの予測を API で提出する。

## 構成

| パス | 役割 |
| --- | --- |
| `numerai_baseline/config.py` | データ版・ターゲット・特徴量セット・LightGBM パラメータ |
| `numerai_baseline/data.py` | データのダウンロードと省メモリ読み込み |
| `numerai_baseline/train.py` | 学習してモデルを `models/` に保存 |
| `numerai_baseline/validate.py` | 検証データで CORR / NCORR / ベンチマーク貢献度 / チャーンを計算 |
| `numerai_baseline/submit.py` | live データを予測し、CSV 出力と（任意で）アップロード |
| `.github/workflows/submit.yml` | 毎ラウンドの自動提出 |
| `models/` | 学習済みモデル（LightGBM のテキスト形式）と特徴量リスト |

## セットアップ

Python 3.12 を想定。

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

データは初回実行時に `data/v6.0/` へ自動ダウンロードされる（API キー不要）。学習データ 2.2GB、検証データ 1.4GB、検証用ニュートラライザ 4.7GB。

## 使い方

```bash
# 1. 検証用モデル: train.parquet（2003〜2018年）だけで学習
python -m numerai_baseline.train

# 2. 検証データ（2019年〜）でスコアを計算。結果は outputs/ に保存
python -m numerai_baseline.validate --name lgbm_medium_train

# 3. 提出用モデル: train + validation の全期間で学習
python -m numerai_baseline.train --include-validation

# 4. 現在のラウンドの予測を作る（outputs/prediction_<round>.csv）
python -m numerai_baseline.submit

# 5. アップロードまで行う
export NUMERAI_PUBLIC_ID=...  NUMERAI_SECRET_KEY=...  NUMERAI_MODEL_NAME=...
python -m numerai_baseline.submit --upload
```

`train` は `--date-stride N`（N 週おきに間引く）と `--num-boost-round` で時間を調整できる。

## 自動提出（GitHub Actions）

`submit.yml` は火〜土の 11:55 UTC に起動し、ラウンドが開くまで最大 60 分待ってから提出する。以下を設定するまでは何もせず終了する。

1. numer.ai の Account Settings → Automation で API キーを作る。必要な権限は **Upload submissions and pickled models** と **View user info**（モデル名から ID を引くため）。ステーキングの権限は不要。
2. GitHub リポジトリの Settings → Secrets and variables → Actions で登録する。
   - Secrets: `NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY`
   - Variables: `NUMERAI_MODEL_NAME`（numer.ai 上のモデル名）
3. `models/lgbm_medium_live.txt` と `.json` がコミットされていること。

スケジュール実行はデフォルトブランチ上のワークフローだけが対象。GitHub のスケジュールは遅延することがあり、平日ラウンドの提出窓は最短 1 時間なので、取りこぼしたラウンドは Actions 画面の "Run workflow" から手動実行できる（締切後の提出は次ラウンド分としてキューに入る）。

## モデル

- 特徴量: `medium` セットのうち数値の 350 列（文字列の `feature_country` は除外）
- ターゲット: `target_jupiter_60`（60 営業日。v6 の `target` 列はこの別名）
- LightGBM: 公式サンプル `example_model.ipynb` と同じパラメータ（2000 本、学習率 0.01、深さ 5、`colsample_bytree` 0.1）
- 提出値: 予測を順位化して 0〜1 に変換

検証では、学習最終日から 60 営業日以内の検証日を除外している（ターゲット期間の重なりによるリークを避けるため）。

## 検証結果

`lgbm_medium_train`（2003〜2018年で学習）を、検証データの 389 週（2019-03-29 〜 2026-09-04）で採点した結果。比較対象の `lgbm_jupiter_60` は Numerai が配布する公開ベンチマークモデルの予測。

| 指標 | 平均 | 標準偏差 | シャープ | 最大ドローダウン | プラスの週 |
| --- | --- | --- | --- | --- | --- |
| CORR | 0.0247 | 0.0167 | 1.47 | 0.112 | 90.5% |
| NCORR | 0.0296 | 0.0190 | 1.56 | 0.151 | 93.1% |
| ベンチマーク貢献度 | -0.0001 | 0.0091 | -0.01 | 0.513 | 49.4% |
| （参考）ベンチマークの CORR | 0.0359 | 0.0196 | 1.83 | 0.046 | 97.7% |
| （参考）ベンチマークの NCORR | 0.0418 | 0.0213 | 1.96 | 0.037 | 97.7% |

- ベンチマークとの順位相関: 平均 0.69
- 週次のニュートラルチャーン: 平均 0.062（最大 0.183）

読み方:

- 単体では安定してプラスだが、公開ベンチマークより弱い。ベンチマーク貢献度がほぼ 0 なので、このモデルはベンチマークに無い独自の情報をほとんど持っていない。NMMC に相当する部分での上積みは期待しにくい。
- ターゲットは 60 営業日で、週次の採点は期間が大きく重なる。シャープと「プラスの週」の割合は、独立した観測として読むと過大になる。
- 年別では 2025 年が弱い（NCORR 平均 0.008、ベンチマーク貢献度 -0.008）。
- チャーンは週次（5 営業日差）で測った値。本番の基準は直近 5 ラウンドとの平均なので、同じ値にはならない。
- 提出用の `lgbm_medium_live` は検証データも学習に使っているため、同じ採点はできない（`validate` は実行を拒否する）。

再現: `python -m numerai_baseline.validate --name lgbm_medium_train`（約 10 分）。週ごとの値は `outputs/validation_lgbm_medium_train_per_date.csv` に出力される。
