---
name: systemone
description: >-
  ローカル常駐判定サーバー `http://127.0.0.1:8091/v1/systemone`（mlx-d1 / LiquidAI d1-2B）へ
  HTTPリクエストを組み立て・実行・結果解釈するためのスキル。
  テキストや画像に対する二値判定（noul）、単一/複数選択分類（choice）、段階スコアリング（score）、
  情報抽出（text/number/date）、数値推定（range/step）、物体位置検出（box/boxes）を
  `/v1/systemone` にリクエストしたいとき、またはリクエスト仕様・エラー原因を確認したいときに使用する。
---

# systemone (`POST /v1/systemone`)

`http://127.0.0.1:8091/v1/systemone` は、`mlx-d1`（LiquidAI d1-2B 常駐判定サーバー、llama.cpp `/v1/systemone` 互換）の判定エンドポイントである。
状態（`state`）・任意画像（`images`）・質問群（`questions`）を JSON で送信すると、トークン生成を行わずに型付き JSON で判定結果を返す。認証は不要（localhost 専用）。

## 実行手順

### 1. サーバー稼働確認（初回または接続エラー時）

```bash
curl -s http://127.0.0.1:8091/health
```

`status: "ok"` を確認する。実モデル稼働時は `model_loaded: true` / `backend: "mlx"` となる（テスト用フェイク起動時は `backend: "fake"`）。
接続できない場合は、リポジトリルートで `uv run --extra mlx mlx-d1 serve --config mlx-d1.toml` により起動する必要がある。

### 2. リクエストを組み立てて送信する

エンドポイント: `POST http://127.0.0.1:8091/v1/systemone`
ヘッダー: `Content-Type: application/json`

最小実行例:

```bash
curl -sS -X POST http://127.0.0.1:8091/v1/systemone \
  -H 'Content-Type: application/json' \
  -d @- <<'JSON'
{
  "state": "I was charged twice. Please refund one charge.",
  "questions": {
    "refund": {
      "type": "noul",
      "instructions": "Is the customer asking for a refund?"
    }
  }
}
JSON
```

レスポンス構造:

```json
{
  "model": "LiquidAI/d1-2B-MLX-8bit",
  "answers": {
    "refund": { "type": "noul", "noul": 1.0 }
  },
  "usage": { "input_tokens": 189, "output_tokens": 0 },
  "timing": { "latency_ms": 18.6, "inference_ms": 18.2 }
}
```

- `answers`: リクエストの `questions` キーと同名キーで各回答オブジェクトが返る。
- `usage.output_tokens`: 常に `0`。
- `timing`: `latency_ms` は画像読み込みを含む HTTP 処理全体、`inference_ms` はモデル推論のみ。

### 3. リクエスト仕様（トップレベル）

未知のトップレベルキーは禁止（`extra="forbid"`、400 `validation_error`）なので、以下のキーのみを使用する。

| フィールド      | 必須     | 型                                   | 説明                                                                                                      |
| --------------- | -------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------- |
| `state`         | 条件付き | 任意の JSON 値 / `null`              | 判定対象のテキストまたは JSON。`null` にする場合は `images` が1枚以上必須。                               |
| `images`        | 条件付き | `list[str]` / `null`                 | 画像の配列（ファイルパス / 生 base64 / `data:image/*;base64,...`）。テキストのみなら省略可。              |
| `questions`     | 必須     | `dict[str, object]`                  | 質問名をキーとする非空オブジェクト（最大 128 問）。同一 `state` に対する複数質問は1リクエストにまとめる。 |
| `score_readout` | 任意     | `"median"` \| `"mean"` \| `"argmax"` | `score` 型の読み出し方法（デフォルト `"median"`）。                                                       |
| `set_size`      | 任意     | 1 以上の整数                         | モデル推論のセットサイズ上書き（省略時はサーバー設定またはモデル既定値）。                                |

### 4. 質問タイプ早見表

各質問オブジェクトには `type` と空でない `instructions` が必須。`bool` は `noul` のエイリアスとして受理される。`spans` は非対応。

| `type`                      | 用途                 | 主な追加フィールド                                    | 主な返却値                                                   |
| --------------------------- | -------------------- | ----------------------------------------------------- | ------------------------------------------------------------ |
| `noul`                      | Yes/No 確率判定      | なし                                                  | `noul` (0.0〜1.0)                                            |
| `choice`                    | 単一選択分類         | `criteria`: `{選択肢名: 説明}`（2件以上）             | `choice`, `probabilities`, `confidence`                      |
| `choice` (`multiple: true`) | マルチラベル分類     | `multiple: true`, `criteria`（2件以上）               | `choices` (0.5以上), `probabilities`                         |
| `score`                     | 段階評価             | `criteria`: `["低", ..., "高"]`（2〜10件、昇順）      | `score`, `confidence`, `probabilities`, `legend`             |
| `text`                      | 文字列抽出           | なし                                                  | `text`, `span`, `found`                                      |
| `number`                    | 数値抽出             | 任意 `unit`                                           | `number`, `unit`, `text`, `span`, `found`                    |
| `number` (`range`)          | 数値推定・カウント   | `range: [low, high]`, 任意 `step`, `unit`             | `number` (中央値), `interval` (`[p10, p90]`), `unit`         |
| `date`                      | 日付抽出（ISO 8601） | なし                                                  | `date`, `text`, `span`, `found`                              |
| `box`                       | 単一物体の位置検出   | なし（**画像ちょうど1枚必須**）                       | `box` (`top`/`bottom`/`left`/`right`), `found`, `confidence` |
| `boxes`                     | 複数物体の位置検出   | 任意 `max` (1〜16、既定16)（**画像ちょうど1枚必須**） | `boxes`, `count`, `at_least`, `presence`                     |

## 必須ルールと注意点

1. **`state` と `images` のどちらかは必須**: `state: null` かつ画像0枚は 400 エラーになる。
2. **サーバーはカットオフ閾値を適用しない**: `noul` の確率や `confidence` の合否ラインは呼び出し側（エージェント・アプリ側）で判断する。
3. **欠損値の扱い**: 抽出系（`text`, `number`, `date`, `box`）では `found < 0.5` のとき値が `null` になる。
4. **`box` / `boxes` は画像1枚限定**: 画像が0枚または2枚以上あると 400 エラーになる。
5. **同一対象への質問は1リクエストにまとめる**: 推論はサーバー内で直列実行されるため、同じ `state`/`images` への質問は1回の `POST /v1/systemone` にまとめるのが最も高速。
6. **関連エンドポイントの使い分け**:
   - 異なる `state` をまとめて判定したい → `POST /v1/systemone/batch`
   - 2候補（A/B）の比較を位置バイアス除去付きで行いたい → `POST /v1/compare`
   - サーバー設定済みプリセットを使いたい → `GET /v1/presets` / `POST /v1/presets/{name}`

## 詳細リファレンス

必要なトピックに応じて、以下の参照ファイルを読むこと。

- **質問タイプ別の厳密なスキーマ・バリデーション・レスポンス例**が必要な場合:
  [references/question-types.md](./references/question-types.md)
- **画像の渡し方（パス / base64 / data URL）・制限値・エラーコード対処**が必要な場合:
  [references/images-and-errors.md](./references/images-and-errors.md)
- **ユースケース別のリクエスト設計パターン・複合質問例・アンチパターン**を確認したい場合:
  [references/use-cases.md](./references/use-cases.md)

## 実行時の検証チェックリスト

- [ ] トップレベルに未定義キーを含めていないか
- [ ] `state` と `images` の少なくとも一方を指定しているか
- [ ] `box` / `boxes` を使う場合、`images` の要素数がちょうど 1 か
- [ ] HTTP ステータスが `200` で、`answers` に要求した全質問キーが含まれているか
- [ ] 抽出系では `found` と `null` チェック、判定系では確率・`confidence` を確認して解釈したか
