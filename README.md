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
| `numerai_baseline/validate.py` | 検証データで CORR / NCORR / ベンチマーク貢献度 / BMC / チャーンを計算 |
| `numerai_baseline/diagnostics.py` | 検証データの予測を Numerai の公式 Diagnostics に送り、公式の採点結果を取得 |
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

提出するモデルは、1 週おきの偶数週・奇数週で別々に学習した 2 モデルの順位平均（バギング）。

```bash
# 1. 検証用モデル: train.parquet（2003〜2018年）だけで学習
python -m numerai_baseline.train                    # -> models/train_all_jupiter_60
python -m numerai_baseline.train --date-offset 1    # -> models/train_all_jupiter_60_o1
python -m numerai_baseline.ensemble --name train_all_jupiter_60_bag \
    --members train_all_jupiter_60 train_all_jupiter_60_o1

# 2. 検証データ（2019年〜）でスコアを計算。結果は outputs/ に保存
python -m numerai_baseline.validate

# 3. 提出用モデル: train + validation の全期間で学習
python -m numerai_baseline.train --include-validation                   # -> models/live_all_jupiter_60
python -m numerai_baseline.train --include-validation --date-offset 1   # -> models/live_all_jupiter_60_o1
python -m numerai_baseline.ensemble --name live_all_jupiter_60_bag \
    --members live_all_jupiter_60 live_all_jupiter_60_o1

# 4. 現在のラウンドの予測を作る（outputs/prediction_<round>.csv）
python -m numerai_baseline.submit

# 5. アップロードまで行う
export NUMERAI_PUBLIC_ID=...  NUMERAI_SECRET_KEY=...  NUMERAI_MODEL_NAME=...
python -m numerai_baseline.submit --upload
```

学習済みモデルは `models/` にコミットしてあるので、4 以降だけでも動く。

手元の検証値を公式の計算と照合するときは `python -m numerai_baseline.diagnostics --upload`（検証予測を Numerai にアップロードする。繰り返すと検証データへの過学習になるので、最終確認にだけ使う）。`validate` と `submit` の既定のモデルは `config.py` の `VALIDATION_MODEL` / `LIVE_MODEL`。

単体モデルの名前は `<train|live>_<特徴量セット>_<ターゲット>[_o<オフセット>]`。`train` の主なオプション:

- `--feature-set {small,medium,all}`（既定 `all`）、`--targets`（複数指定可。ターゲットごとに 1 モデル）
- `--date-stride N`（N 週おきに間引く。既定 2）、`--date-offset K`（間引きの開始位置）
- `--num-boost-round`（既定 3000）、`--max-depth`、`--num-leaves`
- `--prefix`（実験用の名前。`exp` で始まるモデルは git 管理外）

全特徴量・全期間・1 週おき（350 万行）・3000 本の学習は 4 コアで 1 モデル約 20 分、メモリは最大 11GB 程度。`--date-stride 1` は 16GB では足りない。

## 自動提出（GitHub Actions）

`submit.yml` は火〜土の 12:45 UTC に起動し、ラウンドが開くまで最大 90 分待ってから提出する（ラウンドが開くのは 12:00 UTC 以降とされているが、2026 年 12 月の実績は 12:52〜13:12 UTC）。以下を設定するまでは何もせず終了する。

1. numer.ai の Account Settings → Automation で API キーを作る。必要な権限は **Upload submissions and pickled models** と **View user info**（モデル名から ID を引くため）。ステーキングの権限は不要。
2. GitHub リポジトリの Settings → Secrets and variables → Actions で登録する。
   - Secrets: `NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY`
   - Variables: `NUMERAI_MODEL_NAME`（numer.ai 上のモデル名）
3. `models/` に `live_all_jupiter_60_bag.json` とそのメンバー（`live_all_jupiter_60`, `live_all_jupiter_60_o1`）がコミットされていること。

スケジュール実行はデフォルトブランチ上のワークフローだけが対象。GitHub のスケジュールは遅延することがあり、平日ラウンドの提出窓は最短 1 時間なので、取りこぼしたラウンドは Actions 画面の "Run workflow" から手動実行できる（締切後の提出は次ラウンド分としてキューに入る）。

## Numerai MCP

Numerai 公式の MCP サーバー（`https://api-tournament.numer.ai/mcp`）は、claude.ai のコネクターとして登録して使う。リポジトリには MCP の設定ファイルを置いていない。

- コネクターは認証なしで登録しているので、使えるのは公開情報のツール（ラウンド情報、リーダーボード、モデルの公開プロフィール、データセット一覧、公開の GraphQL クエリ）。
- 認証が必要な操作（提出、診断、自分のアカウント情報）は、API キーを使って `numerapi` から行う（`submit.py`、`diagnostics.py`）。
- 手元の PC の Claude Code で認証付きの MCP を使う場合は、公式ドキュメントの手順で登録する。`export NUMERAI_MCP_AUTH="Token PUBLIC_ID\$SECRET_KEY"` を設定してから `claude mcp add --transport http numerai https://api-tournament.numer.ai/mcp --header "Authorization: ${NUMERAI_MCP_AUTH}"`。

キーをファイルに書かないこと。キーの権限は必要なものに絞る（ステーキングや削除の権限を付けない）。

## モデル

- 特徴量: 数値の全 1,017 列（`all` セット 1,040 列のうち int8 のもの。float の 22 列と文字列の `feature_country` は使っていない）
- ターゲット: `target_jupiter_60`（60 営業日。v6 の `target` 列はこの別名）
- LightGBM: 公式サンプル `example_model.ipynb` のパラメータ（学習率 0.01、深さ 5、`colsample_bytree` 0.1）で、本数だけ 2000 から 3000 に増やした
- バギング: 週次データを 1 週おきに使い、偶数週で学習したモデルと奇数週で学習したモデルの、日付内順位の平均を取る
- 学習データ: 検証用（`train_...`）は 2003〜2018年（各 216 万行）、提出用（`live_...`）は 2003〜2026-09（各 350 万行）
- 提出値: 平均した順位をもう一度順位化して 0〜1 に変換

検証では、学習最終日から 60 営業日以内の検証日を除外している（ターゲット期間の重なりによるリークを避けるため）。

## 検証結果

`train_all_jupiter_60_bag` を、検証データの 389 週（2019-03-29 〜 2026-09-04）で採点した結果。比較対象の `lgbm_jupiter_60` は Numerai が配布する公開ベンチマークモデルの予測。

| 指標 | 平均 | 標準偏差 | シャープ | 最大ドローダウン | プラスの週 |
| --- | --- | --- | --- | --- | --- |
| CORR | 0.0320 | 0.0186 | 1.72 | 0.076 | 94.6% |
| NCORR | 0.0370 | 0.0202 | 1.83 | 0.081 | 95.9% |
| ベンチマーク貢献度（中立化あり） | 0.0017 | 0.0076 | 0.23 | 0.268 | 56.3% |
| BMC（中立化なし） | 0.0020 | 0.0075 | 0.27 | 0.256 | 58.1% |
| （参考）ベンチマークの CORR | 0.0359 | 0.0197 | 1.83 | 0.046 | 97.7% |
| （参考）ベンチマークの NCORR | 0.0418 | 0.0213 | 1.96 | 0.037 | 97.7% |

- ベンチマークとの順位相関: 平均 0.82
- 週次のニュートラルチャーン: 平均 0.066（最大 0.159）

読み方:

- 単体では安定してプラスだが、公開ベンチマークにはまだ届かない。ベンチマーク貢献度は小さなプラス。
- ベンチマーク貢献度は、numerai-tools の `neutral_contribution`（NMMC の計算）を、メタモデルの代わりに公開ベンチマークに対して適用したもの。メタモデルは非公開なので、NMMC そのものではない。
- BMC は中立化をしないベンチマーク貢献度で、公式 Diagnostics が報告する値。
- ターゲットは 60 営業日で、週次の採点は期間が大きく重なる。シャープと「プラスの週」の割合は、独立した観測として読むと過大になる。
- 年別では 2025 年が弱い（NCORR 平均 0.017、ベンチマーク貢献度 -0.004）。
- チャーンは週次（5 営業日差）で測った値。本番の基準は直近 5 ラウンドとの平均なので、同じ値にはならない。
- 提出用の `live_all_jupiter_60_bag` は検証データも学習に使っているため、同じ採点はできない（`validate` は実行を拒否する）。

再現: `python -m numerai_baseline.validate`（約 12 分）。週ごとの値は `outputs/validation_per_date.csv` に出力される。

### 公式 Diagnostics との照合

2026-12-10 に、`train_all_jupiter_60_bag` の検証予測（389 週、2,601,085 行）を Numerai の公式 Diagnostics にアップロードした（全行受理）。`validate` の値と日付ごとに比べた結果:

| 指標 | 公式 | `validate` | 日付ごとの最大差 |
| --- | --- | --- | --- |
| NCORR の平均 | 0.036964 | 0.036964 | 2e-9 |
| BMC の平均 | 0.002012 | 0.002012 | 1e-9 |
| ニュートラルチャーンの平均 | 0.066179 | 0.066179 | 1e-16 |

NCORR のシャープ（1.83）と最大ドローダウン（0.081）も一致した。`validate` は公式の計算を再現しているので、モデルを比べるたびに Diagnostics へアップロードする必要はない。

取得済みの結果は `python -m numerai_baseline.diagnostics --diagnostics-id <id>` で再表示でき、`outputs/validation_per_date.csv` があれば差も表示する。

### 試した構成

すべて train.parquet の 1 週おき（約 217 万行）で学習し、同じ 389 週で採点。特に書いていなければ `jupiter_60`・2000 本・深さ 5。ベンチマーク貢献度は中立化ありの値。

| 構成 | CORR | NCORR | ベンチマーク貢献度 | チャーン |
| --- | --- | --- | --- | --- |
| `medium` 350 列（最初のベースライン） | 0.0246 | 0.0292 | -0.0003 | 0.063 |
| `medium`・5 ターゲットの平均（`jupiter_60`, `irina_60`, `colleen_60`, `factor_neutral_60`, `jupiter_20`） | 0.0209 | 0.0285 | 0.0006 | 0.058 |
| `medium`・深さ 7、葉 127 | 0.0251 | 0.0302 | -0.0007 | 0.073 |
| 全 1,017 列 | 0.0308 | 0.0359 | 0.0022 | 0.069 |
| 全列の `jupiter_60` と `medium` の他 4 ターゲットの平均（重み 4:1:1:1:1） | 0.0261 | 0.0335 | 0.0014 | 0.058 |
| 全列・3000 本 | 0.0319 | 0.0368 | 0.0020 | 0.071 |
| 全列・3000 本・奇数週で学習 | 0.0314 | 0.0361 | 0.0015 | 0.069 |
| 全列・3000 本・偶数週と奇数週の 2 モデル平均（採用） | 0.0320 | 0.0370 | 0.0017 | 0.066 |

週次の差を、12 週までの自己相関を補正（Newey-West）して検定した結果:

- 特徴量を `medium` から全列にすると、NCORR は +0.0067（t = 5.2）、ベンチマーク貢献度は +0.0025（t = 2.6）。改善の大半はここ。
- 採用した構成は、全列・2000 本の単体に対して NCORR +0.0011（t = 2.2）、チャーン -0.0026。ベンチマーク貢献度は -0.0005（t = -1.2）で、差があるとは言えない。
- 全列・2000 本のモデルを途中の本数で切ると NCORR は 500 本 0.0294、1000 本 0.0331、1500 本 0.0349、2000 本 0.0359 と伸び続けていた。奇数週のモデルでは 2000 本から 3000 本で +0.0013（t = 3.6）。
- 同じ設定でも、偶数週と奇数週のどちらで学習するかで NCORR が 0.001 程度変わる。2 モデルの平均は、このばらつきを減らし、チャーンを下げる。
- ターゲットを混ぜても NCORR は上がらず、全列モデルに混ぜると下がった（-0.0024、t = -3.2）。
- 木を深くしても（`medium` で深さ 7）、差は誤差の範囲だった（NCORR +0.0010、t = 1.4）。
