# 画像入力・制限値・エラー対処リファレンス

## 画像入力の 3 形式

`images` 配列の各要素は以下のいずれかの文字列で指定する。

1. **data URL（最も確実で環境に依存しない）**
   - 形式: `data:image/<subtype>;base64,<BASE64>`（例: `data:image/png;base64,...`, `data:image/jpeg;base64,...`）
   - サーバーの `allowed_image_dirs` 設定に依存せず利用できる。
2. **生 base64 文字列**
   - 64 文字以上の有効な base64 文字で構成され、デコード後の先頭バイトが画像ヘッダー（PNG / JPEG / GIF / BMP / RIFF）である場合に画像として解釈される。
   - ただし、同名の実ファイルが存在する場合はファイルパス扱いになる。
3. **ローカルファイルパス**
   - サーバー側の `allowed_image_dirs` 配下にある実ファイルのみ読み込み可能（シンボリックリンク解決後にディレクトリ包含を判定）。
   - `allowed_image_dirs` が空（デフォルト）の場合、ファイルパス指定は `400 image_error` で拒否される。

### ローカル画像を data URL にして送信する例（macOS / Python）

```bash
python3 - <<'PY' | curl -sS -X POST http://127.0.0.1:8091/v1/systemone -H 'Content-Type: application/json' -d @-
import base64, json, mimetypes, pathlib

path = pathlib.Path("/path/to/image.png")
mime = mimetypes.guess_type(path.name)[0] or "image/png"
data_url = f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"

payload = {
    "state": None,
    "images": [data_url],
    "questions": {
        "has_text": {
            "type": "noul",
            "instructions": "Does the image contain readable text?"
        }
    },
}
print(json.dumps(payload))
PY
```

---

## サーバーのデフォルト制限値

サーバー起動設定（`mlx-d1.toml` または環境変数 `MLX_D1_*`）で変更されていない限り、以下が適用される。

| 項目               | 既定値                              | 超過時のエラー         |
| ------------------ | ----------------------------------- | ---------------------- |
| `max_questions`    | `128` 問 / リクエスト               | `400 validation_error` |
| `max_images`       | `8` 枚 / リクエスト                 | `400 validation_error` |
| `max_image_bytes`  | `32 MiB` (33,554,432 bytes) / 枚    | `400 image_error`      |
| `max_image_pixels` | `40,000,000` pixels / 枚            | `400 image_error`      |
| `max_state_bytes`  | `8 MiB` (8,388,608 bytes)           | `400 validation_error` |
| `max_batch`        | `32` 件（`/v1/systemone/batch` 用） | `400 validation_error` |

## 並行実行とレイテンシの特性

- 画像デコードはモデルロック取得前に実行される。
- モデル推論自体はプロセス内ロックにより**1 リクエストずつ直列実行**される。
- 同じ `state` / `images` に対して複数回リクエストを送るより、1 回の `POST /v1/systemone` に複数質問をまとめる方が効率的。
- 異なる `state` が多数ある場合は、`POST /v1/systemone/batch`（最大 `max_batch` 件）で 1 回のモデル呼び出しにまとめられる。

---

## エラーレスポンス形式と対処法

エラー時は以下の統一 JSON 形式で返る。

```json
{
  "error": {
    "type": "validation_error",
    "message": "refund: unsupported type 'spans'. ..."
  }
}
```

| 状況 / HTTP ステータス      | `error.type`       | 主な原因                                                                                                      | 対処法                                                                                |
| --------------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| 接続拒否（curl exit 7）     | —                  | サーバー未起動または別ポート                                                                                  | `GET /health` で確認し、未起動なら `mlx-d1 serve` を起動する                          |
| `400 Bad Request`           | `validation_error` | トップレベルに未定義キーがある（`extra="forbid"`）                                                            | `state`, `images`, `questions`, `score_readout`, `set_size` のみに絞る                |
| `400 Bad Request`           | `validation_error` | `state: null` かつ画像なし                                                                                    | `state` または `images` の少なくとも一方を指定する                                    |
| `400 Bad Request`           | `validation_error` | `box`/`boxes` なのに画像が 1 枚ではない                                                                       | `images` をちょうど 1 枚にする                                                        |
| `400 Bad Request`           | `validation_error` | `choice.criteria` が 2 件未満、`score.criteria` が 2〜10 件外、`step` が `range` を割り切らない、`spans` 指定 | [question-types.md](./question-types.md) のバリデーション条件に合わせて修正する       |
| `400 Bad Request`           | `image_error`      | `allowed_image_dirs` 未設定または許可外パス指定                                                               | data URL（`data:image/...;base64,...`）で渡すか、サーバー設定にディレクトリを追加する |
| `400 Bad Request`           | `image_error`      | base64 不正・非画像・サイズ/画素数超過                                                                        | 画像をリサイズ/圧縮し、正しい `data:image/*;base64,...` 形式にする                    |
| `500 Internal Server Error` | `inference_error`  | バックエンド推論例外                                                                                          | サーバーログを確認し、入力サイズやモデル状態（`GET /health`）を点検する               |
