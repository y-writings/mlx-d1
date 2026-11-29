# 質問タイプ別リファレンス（`POST /v1/systemone`）

`questions` オブジェクト内で利用できる全 8 タイプ（実質 10 パターン）のスキーマ、バリデーション制約、リクエスト/レスポンス例をまとめる。

## 共通ルール

- `questions` は非空の JSON オブジェクト（キー数 1〜`max_questions`、既定 128）。
- 質問名（キー）は前後空白・改行を含まない 1〜128 文字の文字列。
- すべての質問に `type` と空でない文字列 `instructions`（前後空白はトリムされる）が必須。
- 未知の質問フィールドは削除されずモデルにそのまま転送される。
- `bool` は `noul` のエイリアスとして正規化される。
- `spans` は Liquid API 専用タイプであり、このサーバーでは 400 エラーになる。
- 抽出系（`text`, `number`, `date`, `box`）で `found < 0.5` の場合、対象値は `null` になる。

---

## 1. `noul`（Yes/No 確率）

Yes である確率を `noul`（0.0〜1.0）で返す。`type: "bool"` も同義。

```json
{
  "state": "I was charged twice and my parcel never arrived. Please refund one charge.",
  "questions": {
    "refund": {
      "type": "noul",
      "instructions": "Is the customer asking for a refund?"
    }
  }
}
```

レスポンス `answers.refund`:

```json
{ "type": "noul", "noul": 1.0 }
```

---

## 2. `choice`（単一選択）

排他的な選択肢から 1 つを選ぶ。`probabilities` の合計は 1 になり、`confidence` は 1 位の優勢度を示す。

**バリデーション**:

- `criteria`: 2 件以上の `{選択肢名: 説明}` オブジェクト。選択肢名は前後空白なしの非空文字列。説明に `null` を渡すと空文字 `""` に変換される。

```json
{
  "state": "I was charged twice and my parcel never arrived. Please refund one charge.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "Charges, refunds, invoices",
        "shipping": "Delivery and parcels",
        "technical": "App or site faults"
      }
    }
  }
}
```

レスポンス `answers.team`:

```json
{
  "type": "choice",
  "choice": "billing",
  "probabilities": { "billing": 0.97, "shipping": 0.02, "technical": 0.01 },
  "confidence": 0.96
}
```

---

## 3. `choice` with `multiple: true`（複数選択）

各選択肢を独立した Yes 確率で評価する。`probabilities` の合計は 1 にならない。`choices` には 0.5 以上の選択肢が列挙される。

**バリデーション**:

- `multiple`: boolean（`true` / `false`）。
- `criteria`: 単一選択と同じく 2 件以上のオブジェクト。

```json
{
  "state": "I was charged twice and my parcel never arrived. Please refund one charge.",
  "questions": {
    "topics": {
      "type": "choice",
      "multiple": true,
      "instructions": "Which topics does the message raise?",
      "criteria": {
        "billing": "Payments and charges",
        "delivery": "Shipping and parcels",
        "login": "Signing in to the account"
      }
    }
  }
}
```

レスポンス `answers.topics`:

```json
{
  "type": "choice",
  "choices": ["billing", "delivery"],
  "probabilities": {
    "billing": 0.968,
    "delivery": 0.969,
    "login": 0.001
  }
}
```

---

## 4. `score`（段階評価）

順序付きレベルからスコアを算出する。

**バリデーション**:

- `criteria`: **2〜10 個**の非空文字列リスト。**最も低いレベルから昇順**に並べる。
- トップレベルの `score_readout` で読み出し方法を変更できる:
  - `"median"`（既定）: 離散インデックスに落ちる中央値
  - `"mean"`: 期待値（連続値になり得る）
  - `"argmax"`: 最大確率のレベルインデックス

```json
{
  "state": "I was charged twice and my parcel never arrived. Please refund one charge.",
  "questions": {
    "urgency": {
      "type": "score",
      "instructions": "How urgent is this ticket?",
      "criteria": ["low", "medium", "high"]
    }
  }
}
```

レスポンス `answers.urgency`:

```json
{
  "type": "score",
  "score": 1,
  "confidence": 0.4,
  "probabilities": { "0": 0.1, "1": 0.7, "2": 0.2 },
  "legend": { "0": "low", "1": "medium", "2": "high" }
}
```

---

## 5. `text`（文字列抽出）

`state` から該当文字列を抽出する。`span` は描画後の `state`（文字列そのもの、非文字列 JSON の場合は整形済み JSON）における `[start, end)` オフセット。

```json
{
  "state": "ACME SA\nInvoice 2026-117\nTotal due: 1 234,50 EUR\nPay before 03/04/2026 (day/month/year)",
  "questions": {
    "payee": { "type": "text", "instructions": "Who issued the invoice?" }
  }
}
```

レスポンス `answers.payee`:

```json
{
  "type": "text",
  "text": "ACME SA",
  "span": [0, 7],
  "found": 0.986
}
```

---

## 6. `number`（数値抽出）

`state` に記載された数値を抽出する（推定ではない）。任意で `unit`（非空文字列または `null`）を指定できる。見つからない場合は `number: null` かつ低い `found` になる。

```json
{
  "state": "ACME SA\nInvoice 2026-117\nTotal due: 1 234,50 EUR\nPay before 03/04/2026 (day/month/year)",
  "questions": {
    "total": { "type": "number", "instructions": "How much is due?" }
  }
}
```

レスポンス `answers.total`:

```json
{
  "type": "number",
  "number": 1234.5,
  "unit": "EUR",
  "text": "1 234,50 EUR",
  "span": [36, 48],
  "found": 1
}
```

---

## 7. `number` with `range` / `step`（数値推定・カウント）

`range` を指定すると抽出ではなく推定モードになる。`number` は中央値、`interval` は `[p10, p90]`。`found` は返らない。画像内の個数カウントや連続量スコアに適する。

**バリデーション**:

- `range`: `[low, high]` の数値配列（`low < high`、boolean 不可）。
- `step`（任意）: `range` と同時指定必須。正の数値で `(high - low)` を割り切る必要がある（許容誤差 `1e-6`）。なおモデル側で最大 128 値に粗視化される。

```json
{
  "state": null,
  "images": ["data:image/png;base64,<BASE64>"],
  "questions": {
    "cats": {
      "type": "number",
      "instructions": "How many cats are there?",
      "range": [0, 10],
      "step": 1
    }
  }
}
```

レスポンス `answers.cats`:

```json
{ "type": "number", "number": 2, "interval": [2, 2], "unit": null }
```

---

## 8. `date`（日付抽出）

`state` から日付を抽出し、ISO 8601 形式（`YYYY-MM-DD`）で返す。`text` は原文表記。

```json
{
  "state": "ACME SA\nInvoice 2026-117\nTotal due: 1 234,50 EUR\nPay before 03/04/2026 (day/month/year)",
  "questions": {
    "due": { "type": "date", "instructions": "By when must it be paid?" }
  }
}
```

レスポンス `answers.due`:

```json
{
  "type": "date",
  "date": "2026-04-03",
  "text": "03/04/2026",
  "span": [60, 70],
  "found": 1
}
```

---

## 9. `box`（単一物体のバウンディングボックス）

**必須条件**: `images` に**ちょうど 1 枚**の画像が含まれていること。
座標 `top`, `bottom`, `left`, `right` は画像サイズに対する 0.0〜1.0 の比率。`found < 0.5` のとき `box` は `null`。

```json
{
  "state": null,
  "images": ["data:image/png;base64,<BASE64>"],
  "questions": {
    "remote": {
      "type": "box",
      "instructions": "Where is the remote control on the left?"
    }
  }
}
```

レスポンス `answers.remote`:

```json
{
  "type": "box",
  "box": { "top": 0.15, "bottom": 0.24, "left": 0.06, "right": 0.28 },
  "found": 0.9,
  "confidence": 0.7
}
```

---

## 10. `boxes`（複数物体のバウンディングボックス）

**必須条件**: `images` に**ちょうど 1 枚**の画像が含まれていること。

**バリデーション**:

- `max`（任意）: 1〜16 の整数（既定 16、boolean 不可）。

**レスポンス項目の意味**:

- `boxes`: 検出されたボックス一覧（左端 `left` 昇順、次いで上端 `top` 昇順）。
- `count`: 0.5 以上と判定された個数。
- `at_least`: `max` スロットすべてが埋まり、画像内にさらに存在する可能性がある場合 `true`。
- `presence`: 各スロット `k` に対する `P(count >= k)` の配列。

```json
{
  "state": null,
  "images": ["data:image/png;base64,<BASE64>"],
  "questions": {
    "every_cat": { "type": "boxes", "instructions": "Every cat.", "max": 4 }
  }
}
```

レスポンス `answers.every_cat`:

```json
{
  "type": "boxes",
  "boxes": [
    {
      "box": { "top": 0.1, "bottom": 0.5, "left": 0.05, "right": 0.4 },
      "found": 0.99,
      "confidence": 0.8
    }
  ],
  "count": 2,
  "at_least": false,
  "presence": [0.99, 0.97, 0.2, 0.05]
}
```
