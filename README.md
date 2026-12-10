# numerai

Numerai（Classic）トーナメント向けのベースライン。v6.0 "Unity" データで LightGBM を学習し、検証スコアを計算し、毎ラウンドの予測を API で提出する。

## 構成

| パス | 役割 |
| --- | --- |
| `numerai_baseline/config.py` | データ版・ターゲット・特徴量セット・LightGBM パラメータ |
| `numerai_baseline/data.py` | データのダウンロードと省メモリ読み込み |
| `numerai_baseline/train.py` | 学習してモデルを `models/` に保存 |
| `numerai_baseline/model.py` | モデル（単体またはアンサンブル）の読み込みと予測 |
| `numerai_baseline/ensemble.py` | 複数モデルの順位平均アンサンブルを定義 |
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
# 1. 検証用モデル: train.parquet（2003〜2018年）だけで学習 -> models/train_all_jupiter_60
python -m numerai_baseline.train

# 2. 検証データ（2019年〜）でスコアを計算。結果は outputs/ に保存
python -m numerai_baseline.validate

# 3. 提出用モデル: train + validation の全期間で学習 -> models/live_all_jupiter_60
python -m numerai_baseline.train --include-validation

# 4. 現在のラウンドの予測を作る（outputs/prediction_<round>.csv）
python -m numerai_baseline.submit

# 5. アップロードまで行う
export NUMERAI_PUBLIC_ID=...  NUMERAI_SECRET_KEY=...  NUMERAI_MODEL_NAME=...
python -m numerai_baseline.submit --upload
```

モデル名は `<train|live>_<特徴量セット>_<ターゲット>`。`train` の主なオプション:

- `--feature-set {small,medium,all}`（既定 `all`）、`--targets`（複数指定可。ターゲットごとに 1 モデル）
- `--date-stride N`（N 週おきに間引く。既定 2）、`--num-boost-round`、`--max-depth`、`--num-leaves`
- `--prefix`（実験用の名前。`exp` で始まるモデルは git 管理外）

全特徴量・全期間・1 週おき（350 万行）の学習は 4 コアで約 50 分、メモリは最大 11GB 程度。`--date-stride 1` は 16GB では足りない。

複数モデルの順位平均は `python -m numerai_baseline.ensemble --name <名前> --members <モデル名...> [--weights ...]` で定義でき、`validate --names` や `submit --name` にそのまま渡せる。

## 自動提出（GitHub Actions）

`submit.yml` は火〜土の 11:55 UTC に起動し、ラウンドが開くまで最大 60 分待ってから提出する。以下を設定するまでは何もせず終了する。

1. numer.ai の Account Settings → Automation で API キーを作る。必要な権限は **Upload submissions and pickled models** と **View user info**（モデル名から ID を引くため）。ステーキングの権限は不要。
2. GitHub リポジトリの Settings → Secrets and variables → Actions で登録する。
   - Secrets: `NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY`
   - Variables: `NUMERAI_MODEL_NAME`（numer.ai 上のモデル名）
3. `models/live_all_jupiter_60.txt` と `.json` がコミットされていること。

スケジュール実行はデフォルトブランチ上のワークフローだけが対象。GitHub のスケジュールは遅延することがあり、平日ラウンドの提出窓は最短 1 時間なので、取りこぼしたラウンドは Actions 画面の "Run workflow" から手動実行できる（締切後の提出は次ラウンド分としてキューに入る）。

## モデル

- 特徴量: 数値の全 1,017 列（`all` セット 1,040 列のうち int8 のもの。float の 22 列と文字列の `feature_country` は使っていない）
- ターゲット: `target_jupiter_60`（60 営業日。v6 の `target` 列はこの別名）
- LightGBM: 公式サンプル `example_model.ipynb` と同じパラメータ（2000 本、学習率 0.01、深さ 5、`colsample_bytree` 0.1）
- 学習データ: 1 週おき。`train_all_jupiter_60` は 2003〜2018年（217 万行）、提出用の `live_all_jupiter_60` は 2003〜2026-09（351 万行）
- 提出値: 予測を順位化して 0〜1 に変換

検証では、学習最終日から 60 営業日以内の検証日を除外している（ターゲット期間の重なりによるリークを避けるため）。

## 検証結果

`train_all_jupiter_60` を、検証データの 389 週（2019-03-29 〜 2026-09-04）で採点した結果。比較対象の `lgbm_jupiter_60` は Numerai が配布する公開ベンチマークモデルの予測。

| 指標 | 平均 | 標準偏差 | シャープ | 最大ドローダウン | プラスの週 |
| --- | --- | --- | --- | --- | --- |
| CORR | 0.0308 | 0.0187 | 1.65 | 0.107 | 94.6% |
| NCORR | 0.0359 | 0.0206 | 1.74 | 0.110 | 95.1% |
| ベンチマーク貢献度 | 0.0022 | 0.0085 | 0.26 | 0.277 | 57.3% |
| （参考）ベンチマークの CORR | 0.0359 | 0.0197 | 1.83 | 0.046 | 97.7% |
| （参考）ベンチマークの NCORR | 0.0418 | 0.0213 | 1.96 | 0.037 | 97.7% |

- ベンチマークとの順位相関: 平均 0.78
- 週次のニュートラルチャーン: 平均 0.069（最大 0.170）

読み方:

- 単体では安定してプラスだが、公開ベンチマークにはまだ届かない。ベンチマーク貢献度は小さなプラス。
- ターゲットは 60 営業日で、週次の採点は期間が大きく重なる。シャープと「プラスの週」の割合は、独立した観測として読むと過大になる。
- 年別では 2025 年が弱い（NCORR 平均 0.016、ベンチマーク貢献度 -0.004）。
- チャーンは週次（5 営業日差）で測った値。本番の基準は直近 5 ラウンドとの平均なので、同じ値にはならない。
- 提出用の `live_all_jupiter_60` は検証データも学習に使っているため、同じ採点はできない（`validate` は実行を拒否する）。

再現: `python -m numerai_baseline.validate`（約 10 分）。週ごとの値は `outputs/validation_per_date.csv` に出力される。

### 試した構成

すべて train.parquet の 1 週おき（217 万行）で学習し、同じ 389 週で採点。「差の t 値」は `medium` の単体モデルとの週次の差を、12 週までの自己相関を補正（Newey-West）して検定したもの。

| 構成 | CORR | NCORR | ベンチマーク貢献度 | NCORR の差の t 値 |
| --- | --- | --- | --- | --- |
| `medium` 350 列・`jupiter_60`（最初のベースライン） | 0.0246 | 0.0292 | -0.0003 | — |
| `medium`・5 ターゲットの平均（`jupiter_60`, `irina_60`, `colleen_60`, `factor_neutral_60`, `jupiter_20`） | 0.0209 | 0.0285 | 0.0006 | -0.9 |
| 全 1,017 列・`jupiter_60`（採用） | 0.0308 | 0.0359 | 0.0022 | +5.2 |
| 全列の `jupiter_60` と `medium` の他 4 ターゲットの平均（重み 4:1:1:1:1） | 0.0261 | 0.0335 | 0.0014 | +4.6 |

- 特徴量を全列にすると NCORR もベンチマーク貢献度も明確に上がった。
- ターゲットを混ぜても NCORR は上がらず、全列モデルに混ぜると下がった（全列単体との差の t 値 -3.2）。
