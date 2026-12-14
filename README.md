# mlx-d1

A resident judging server for [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B).
Send a state, optional images, and questions. Get typed JSON back. The model
stays loaded and does not generate tokens.

The server is not built for one product. A request brings its own state,
images, and questions. Named presets live in the config file. Checking
ComfyUI-generated images is one example preset in `examples/config.toml`, not
built-in logic. The server does not apply a cutoff. Calibrate any threshold
on your own data.

`POST /v1/systemone` follows llama.cpp (`state`, `images`, `questions`). See
the [HTTP API](docs/http-api.md).

## Requirements

- [uv](https://docs.astral.sh/uv/) (or run `mise install` to install the pinned
  version). `uv` manages Python 3.12 automatically from `.python-version`.
- Apple Silicon and `mlx-vlm` 0.7.11 or newer to load the real model. The
  8-bit weights are about 2.22 GB.
- The default model is `LiquidAI/d1-2B-MLX-8bit`. Startup loads a local
  directory or a complete Hugging Face cache entry. It does not download on
  its own. Details are in [Configuration](docs/configuration.md).

The model call sits behind a swappable backend. Tests use a fake backend.
MLX does not run on this repository's Linux CI image.

## Quickstart

```bash
uv sync --extra mlx
cp examples/config.toml mlx-d1.toml
uv run --extra mlx mlx-d1 serve --config mlx-d1.toml
```

The server listens on `127.0.0.1:8091`. There is no authentication.

```bash
curl -s http://127.0.0.1:8091/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice. Please refund one charge.","questions":{"refund":{"type":"noul","instructions":"Is the customer asking for a refund?"}}}'
```

`GET /health` reports whether the MLX weights are resident.

## Run d1 and Clef 2 together

Each server selects one backend. The optional `clef` backend runs
[Cloudflare Clef 2](https://huggingface.co/Cloudflare/clef-2) on text and JSON
using a local [mlx-node](https://github.com/mlx-node/mlx-node) worker.
It leaves the d1 Python environment unchanged. The native Mac run is still
unverified. See the [runtime review and smoke test](docs/clef.md).

On Apple Silicon, build the reviewed revision with Node.js 22.19+, Rust
1.89+, Yarn and the macOS 26.2 SDK. Use a trusted checkout. The worker
executes its compiled code. The example downloads the approximately 51 GB
UD-Q6_K build explicitly. Allow memory for both models and inference.

```bash
uv sync --locked --extra mlx
git clone https://github.com/mlx-node/mlx-node.git "$HOME/mlx-node"
(
  cd "$HOME/mlx-node" &&
  git checkout cab8db595487dc8290579654776e5de843ff855c &&
  git submodule update --init --recursive &&
  yarn install --immutable && yarn build
)
.venv/bin/hf download Brooooooklyn/Clef-2-GGUF \
  --include '*UD-Q6_K-*.gguf' --include 'mmproj-BF16.gguf' --include 'joint_head*' \
  --include 'tiktoken.model' --include '*.json' --local-dir "$HOME/models/clef-2"
```

Start d1 in one terminal from the mlx-d1 directory.

```bash
uv run --no-sync mlx-d1 serve --backend mlx --model LiquidAI/d1-2B-MLX-8bit --port 8091
```

Start Clef 2 in a second terminal from the same directory.

```bash
uv run --no-sync mlx-d1 serve --backend clef --port 8092 \
  --clef-runtime "$HOME/mlx-node" --model "$HOME/models/clef-2"
```

Check that both servers report the expected backend and `model_loaded: true`.

```bash
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8092/health
```

Clef 2 accepts up to 64 questions per state, limited to `noul`, single
`choice` and `score`. It rejects images, including on `/v1/compare`.
Batches run sequentially, so comparison takes two consecutive passes.

## Documentation

| Topic                                                              | Page                                   |
| ------------------------------------------------------------------ | -------------------------------------- |
| Config, model path priority, cache lookup, and the download prompt | [Configuration](docs/configuration.md) |
| Endpoints and a request and response for every question type       | [HTTP API](docs/http-api.md)           |
| Named question sets, including the sample image preset             | [Presets](docs/presets.md)             |
| File paths, base64, and data URLs                                  | [Images](docs/images.md)               |
| pi and pi-mcp-adapter                                              | [MCP](docs/mcp.md)                     |
| One worker, localhost, and a start with no terminal                | [Running the server](docs/service.md)  |
| Per-request latency, including a llama-server comparison           | [Benchmarking](docs/benchmarking.md)   |
| Tests, the fake backend, and what still needs a Mac                | [Development](docs/development.md)     |

## License

This project is MIT. See [LICENSE](LICENSE).

Model weights are not included. `LiquidAI/d1-2B-MLX-8bit` is under the
LFM Open License v1.0. Read that license on the model card before you use the
weights.
