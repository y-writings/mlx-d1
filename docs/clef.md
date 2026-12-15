# Clef 2

Follow the [two-server setup](../README.md#run-d1-and-clef-2-together).
Use a local checkpoint supported by the pinned mlx-node Qwen4 loader.
The LayerFit and Xylolabs 4-bit packages have separate runtimes and have
not been tested with this backend.

## API

Send this request to `POST /v1/systemone` on port 8092.

```json
{
  "state": {"message": "My order arrived damaged. Please refund me."},
  "questions": {
    "refund": {"type": "noul", "instructions": "Is a refund requested?"},
    "route": {
      "type": "choice",
      "instructions": "Which team should reply?",
      "criteria": {"billing": "Refunds", "support": "Troubleshooting"}
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent is this?",
      "criteria": ["Routine", "Urgent"]
    }
  }
}
```

- `noul` (also `bool`) returns the probability of yes under `noul`. The
  adapter also exposes `probabilities.true` and its complement
  `probabilities.false`.
- `choice` returns `choice`, `confidence` and probabilities keyed by option
  name. Supply 2 to 255 options. Multiple selections are unsupported.
- `score` returns a fractional, zero-based expected level under `score`,
  plus `confidence`, `probabilities` and `legend`. The last two use string
  indices such as `"0"` and `"1"`.
- The server ignores valid d1 options `score_readout` and `set_size`.
  Each state allows up to 64 questions or the configured limit if lower.
  Images, unsupported fields and unsupported types yield HTTP 400.
  These restrictions apply to presets and each item in a batch too.
- One worker holds the model. Batches and the two orders of a text
  comparison run serially. Restart the server if the worker exits or
  times out (600 seconds of socket inactivity). Health then returns 503
  until the server restarts.

## Runtime review

Reviewed mlx-node revision
[`cab8db59`](https://github.com/mlx-node/mlx-node/tree/cab8db595487dc8290579654776e5de843ff855c).
The review covered the decision path. It did not audit the entire native
engine, build scripts or dependencies.

- [ClefModel](https://github.com/mlx-node/mlx-node/blob/cab8db595487dc8290579654776e5de843ff855c/packages/lm/src/clef.ts)
  loads once and passes raw JSON to the native model. This preserves
  numeric-looking question IDs in input order. The server starts Node
  without a shell and uses a private socket. The runtime path selects
  executable code and must be trusted separately from the weights.
- The [native loader](https://github.com/mlx-node/mlx-node/blob/cab8db595487dc8290579654776e5de843ff855c/crates/mlx-core/src/models/qwen4_exp/clef.rs)
  checks the Qwen4 config and joint-head assets. It gathers option rows
  from the output weights and runs the [joint head](https://github.com/mlx-node/mlx-node/blob/cab8db595487dc8290579654776e5de843ff855c/crates/mlx-core/src/models/clef/head.rs)
  with a per-question softmax. No chat generation is involved.
- The [encoder](https://github.com/mlx-node/mlx-node/blob/cab8db595487dc8290579654776e5de843ff855c/crates/mlx-core/src/models/clef/encoding.rs)
  places true before false. The [formatter](https://github.com/mlx-node/mlx-node/blob/cab8db595487dc8290579654776e5de843ff855c/packages/lm/src/clef-types.ts)
  checks finite, normalized probabilities and emits Jev answer keys.
  The worker calls `decideRaw` and releases the model with `dispose`.

## Smoke test

On Linux x86_64, two CLI instances on ports 8091 and 8092 each answered
`/health` and two consecutive `/v1/systemone` requests. The d1 loader and
native MLX bindings were stand-ins. The Clef worker ran the reviewed
`clef.ts` and `clef-types.ts` compiled with Node.js 24, with the three
probability vectors from the upstream [head fixture](https://github.com/mlx-node/mlx-node/blob/cab8db595487dc8290579654776e5de843ff855c/__test__/fixtures/clef/head.json).
The returned `noul` was 0.734801, `choice` selected the second of three
options, and `score` was 0.844364 with keys `"0"` and `"1"` (rounded here).
These numbers exercise output formatting only.

The native build, real weights, simultaneous Metal residency and answer
quality remain unverified. On a Mac, start both servers and run the
following twice. Verify the keys above and confirm both health endpoints
still report loaded models.

```bash
for port in 8091 8092; do
  curl -fsS "http://127.0.0.1:$port/v1/systemone" \
    -H 'Content-Type: application/json' \
    -d '{"state":"Refund me","questions":{"ask":{"type":"noul","instructions":"Request?"},"route":{"type":"choice","instructions":"Route","criteria":{"a":"Billing","b":"Other"}},"level":{"type":"score","instructions":"Urgency","criteria":["Low","High"]}}}'
done
```
