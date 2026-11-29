# ユースケース別リクエスト設計ガイド

AI エージェントが `POST /v1/systemone` を実務タスクに適用する際の代表的なパターンをまとめる。

## 1. テキストの複合トリアージ（1 リクエストに複数質問を集約）

問い合わせ・Issue・レビューコメントなどに対し、「二値判定 + 担当分類 + マルチラベル + 緊急度スコア」を 1 回の呼び出しで同時に取得する。

```json
{
  "state": "I was charged twice and my parcel never arrived. Please refund one charge.",
  "questions": {
    "needs_refund": {
      "type": "noul",
      "instructions": "Is the customer asking for a refund?"
    },
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "Charges, refunds, invoices",
        "shipping": "Delivery and parcels",
        "technical": "App or site faults"
      }
    },
    "topics": {
      "type": "choice",
      "multiple": true,
      "instructions": "Which topics does the message raise?",
      "criteria": {
        "billing": "Payments and charges",
        "delivery": "Shipping and parcels",
        "login": "Signing in to the account"
      }
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent is this ticket?",
      "criteria": ["low", "medium", "high"]
    }
  }
}
```

**活用ポイント**:

- `needs_refund.noul` や `team.confidence` が中途半端な値（例: 0.4〜0.7）の場合は自動確定せず人手レビューへ回すなど、呼び出し側で閾値を設ける。

---

## 2. ドキュメント・構造化ログからの情報抽出

請求書・メール・JSON ペイロードから文字列・数値・日付を一括抽出する。`state` には文字列だけでなく任意の JSON オブジェクトを直接渡せる。

```json
{
  "state": {
    "subject": "Invoice 2026-117 from ACME SA",
    "body": "Total due: 1 234,50 EUR. Pay before 03/04/2026 (day/month/year)."
  },
  "questions": {
    "payee": { "type": "text", "instructions": "Who issued the invoice?" },
    "total": { "type": "number", "instructions": "How much is due?" },
    "due_date": { "type": "date", "instructions": "By when must it be paid?" }
  }
}
```

**活用ポイント**:

- 各回答の `found` を確認し、`found < 0.5`（値が `null`）なら「記載なし」として扱う。
- `span` は `state` を整形した文字列上の文字オフセットなので、根拠位置のハイライトにも使える。

---

## 3. 生成画像・スクリーンショットの品質検査

`state: null` にして画像のみを評価対象とし、複数の異常判定（`noul`）と総合深刻度（`score`）を同時に問い合わせる。

```json
{
  "state": null,
  "images": ["data:image/png;base64,<BASE64>"],
  "questions": {
    "extra_limbs": {
      "type": "noul",
      "instructions": "Does the picture show an extra, missing, or fused limb, finger, or joint that looks unintended?"
    },
    "warped_text": {
      "type": "noul",
      "instructions": "Does any text in the picture look misspelled, melted, or illegible?"
    },
    "severity": {
      "type": "score",
      "instructions": "How severe are unintended visual generation artifacts? Ignore ordinary style, lighting, and exposure.",
      "criteria": ["none", "minor", "noticeable", "severe"]
    }
  }
}
```

プロンプトとの整合性も同時に見たい場合は、`state` に元の生成プロンプト文字列を入れ、`prompt_match`（`score` や `noul`）を質問に追加する。

---

## 4. 画像内のカウント・物体検出

単一画像に対して、個数推定（`number` + `range`/`step`）と位置特定（`box` / `boxes`）を同時に実行できる。

```json
{
  "state": null,
  "images": ["data:image/png;base64,<BASE64>"],
  "questions": {
    "button_count": {
      "type": "number",
      "instructions": "How many primary CTA buttons are visible?",
      "range": [0, 10],
      "step": 1
    },
    "submit_button": {
      "type": "box",
      "instructions": "Where is the primary submit button?"
    },
    "all_icons": {
      "type": "boxes",
      "instructions": "Every warning icon in the UI.",
      "max": 8
    }
  }
}
```

**活用ポイント**:

- `box` / `boxes` を含める場合、`images` は必ず **1 枚**にする。
- `boxes.at_least` が `true` の場合は `max` 上限に達しているため、必要なら `max` を最大 `16` まで引き上げる。

---

## 5. エージェント出力のガードレール・品質ゲート

エージェント自身のドラフト回答やコマンド計画を `state` に入れ、公開・実行前の高速チェック（PII 漏洩、指示逸脱、危険操作の有無など）を行う。

```json
{
  "state": "Draft reply: Your account email is alice@example.com and your token is EXAMPLE_SECRET_TOKEN.",
  "questions": {
    "contains_secret": {
      "type": "noul",
      "instructions": "Does the draft expose an API key, password, or secret token?"
    },
    "contains_pii": {
      "type": "noul",
      "instructions": "Does the draft include personal information such as an email address or phone number?"
    }
  }
}
```

---

## 設計のベストプラクティスとアンチパターン

| アンチパターン                                               | 推奨パターン                                                                  |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| 同じ `state` に対して質問ごとに `/v1/systemone` を何回も叩く | 1 回のリクエストの `questions` に全質問をまとめる                             |
| 異なる 20 件の `state` を並列に 20 リクエスト送る            | `POST /v1/systemone/batch`（最大 32 件）で 1 回のモデル呼び出しにまとめる     |
| `instructions` を曖昧な単語だけにする（例: `"quality?"`）    | 何を判定し何を無視するか具体的に書く（例: `"Ignore lighting and exposure"`）  |
| 2 候補の優劣を 1 回の `choice` でそのまま決める              | 位置バイアスを除去できる `POST /v1/compare` を使う                            |
| `noul` や `score` の結果を閾値なしで盲目的に二値化する       | 確率・`confidence`・`interval` を参照し、タスクに応じた閾値や保留分岐を設ける |
