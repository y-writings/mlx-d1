import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mlx_d1.backends.clef import ClefBackend, checkpoint
from mlx_d1.cli import _serve_overrides, build_parser
from mlx_d1.config import Settings, load_settings
from mlx_d1.errors import ConfigError, ModelNotAvailable
from mlx_d1.factory import load_backend
from mlx_d1.server import create_app

NOUL = {"type": "noul", "instructions": "True?"}
CHOICE = {"type": "choice", "instructions": "Pick", "criteria": {"A": "", "B": ""}}
SCORE = {"type": "score", "instructions": "Rate", "criteria": ["low", "high"]}


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"qwen4_moe"}')
    for name in ("joint_head.safetensors", "joint_head_config.json", "tiktoken.model"):
        (path / name).touch()
    return path


def test_clef_requires_local_joint_head_and_explicit_runtime(weights):
    with pytest.raises(ConfigError, match="clef-runtime"):
        load_settings(environ={"MLX_D1_BACKEND": "clef"})
    (weights / "joint_head_config.json").unlink()
    with pytest.raises(ModelNotAvailable, match="joint_head_config"):
        checkpoint(weights)
    (weights / "config.json").write_text('{"model_type":"clef"}')
    with pytest.raises(ModelNotAvailable, match="Qwen4"):
        checkpoint(weights)


def test_clef_config_precedence(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('backend = "clef"\nclef_runtime = "file"')
    env = {"MLX_D1_CLEF_RUNTIME": "env"}
    assert load_settings(config_path=config, environ=env).clef_runtime == Path("env")
    args = build_parser().parse_args(["serve", "--backend", "clef", "--clef-runtime", "cli"])
    settings = load_settings(environ=env, overrides=_serve_overrides(args))
    assert (settings.backend, settings.clef_runtime) == ("clef", Path("cli"))


@pytest.fixture
def client(tmp_path, weights):
    if shutil.which("node") is None:
        pytest.skip("Node.js is required for the worker integration test")
    module = tmp_path / "packages/lm/dist/clef.js"
    module.parent.mkdir(parents=True)
    (module.parent / "package.json").write_text('{"type":"module"}')
    module.write_text("""
import { appendFileSync, writeFileSync } from 'node:fs';
export class ClefModel {
  static async load(path) {
    appendFileSync(path + '/calls', 'load\\n');
    return {
      async decideRaw(line) {
        appendFileSync(path + '/calls', line + '\\n');
        const {state, questions} = JSON.parse(line);
        if (state === 'exit') process.exit(1);
        if (state === 'invalid') throw Error('Invalid CLEF request: too long');
        const answers = {};
        for (const [key, q] of Object.entries(questions)) {
          if (q.type === 'noul') answers[key] = {type:'noul', noul:state.p ?? 0.75};
          if (q.type === 'score') answers[key] = {
            type:'score', score:0.25, probabilities:{0:0.75,1:0.25}, legend:{0:'low',1:'high'}
          };
          if (q.type === 'choice') {
            const [a,b] = Object.keys(q.criteria);
            const first = typeof state !== 'string' || state.indexOf('red') < state.indexOf('blue');
            answers[key] = {type:'choice', choice:first?a:b, probabilities:{[a]:first?1:0,[b]:first?0:1}};
          }
        }
        return {answers, usage:{input_tokens:7,output_tokens:0}};
      },
      async dispose() { writeFileSync(path + '/closed', 'yes'); }
    };
  }
}
""")
    settings = Settings(model=str(weights), backend="clef", clef_runtime=tmp_path)
    backend = load_backend(settings)
    assert isinstance(backend, ClefBackend)
    with TestClient(create_app(settings, backend)) as http:
        yield http
    assert not backend.loaded
    if backend._process.returncode == 0:
        assert (weights / "closed").read_text() == "yes"


def calls(weights):
    lines = (weights / "calls").read_text().splitlines()
    assert lines[0] == "load"
    return [json.loads(line) for line in lines[1:]]


def test_clef_answers_and_ignored_d1_options(client, weights):
    assert client.get("/health").json()["weights_loaded"] is True
    state = {"text": "日本語\nsecond line", "p": 0.25}
    response = client.post(
        "/v1/systemone",
        json={
            "state": state,
            "questions": {
                "q": {**NOUL, "type": "bool"},
                "s": SCORE,
                "c": {**CHOICE, "multiple": False},
            },
            "score_readout": "argmax",
            "set_size": 5,
        },
    )
    assert response.status_code == 200, response.text
    answers = response.json()["answers"]
    assert answers["q"] == {
        "type": "noul",
        "noul": 0.25,
        "probabilities": {"true": 0.25, "false": 0.75},
    }
    assert answers["s"]["score"] == 0.25
    assert answers["s"]["probabilities"] == {"0": 0.75, "1": 0.25}
    assert answers["s"]["legend"] == {"0": "low", "1": "high"}
    assert answers["c"]["probabilities"] == {"A": 1, "B": 0}
    assert calls(weights) == [{"state": state, "questions": {"q": NOUL, "s": SCORE, "c": CHOICE}}]


@pytest.mark.parametrize("kind", ["text", "date", "number", "box", "boxes", "multiple"])
def test_clef_rejects_unsupported_batch_before_inference(client, weights, kind):
    question = {**CHOICE, "multiple": True} if kind == "multiple" else {**NOUL, "type": kind}
    response = client.post(
        "/v1/systemone/batch",
        json={
            "requests": [
                {"state": "ok", "questions": {"q": NOUL}},
                {"state": "bad", "questions": {"q": question}},
            ]
        },
    )
    assert response.status_code == 400
    assert "request 2" in response.text and kind in response.text
    assert calls(weights) == []


def test_clef_images_and_limits(client, weights):
    for endpoint, body in [
        ("systemone", {"images": ["/missing"], "questions": {"q": NOUL}}),
        ("compare", {"a": {"text": "a"}, "b": {"images": ["/missing"]}, "criteria": "best"}),
    ]:
        response = client.post("/v1/" + endpoint, json=body)
        assert response.status_code == 400
        assert "text-only" in response.text
    qs = {str(i): NOUL for i in range(65)}
    assert client.post("/v1/systemone", json={"state": "x", "questions": qs}).status_code == 400
    response = client.post(
        "/v1/compare", json={"a": {"text": "a"}, "b": {"text": "b"}, "criteria": list(qs)}
    )
    assert response.status_code == 400 and "64" in response.text
    assert calls(weights) == []
    qs.pop("64")
    assert client.post("/v1/systemone", json={"state": "x", "questions": qs}).status_code == 200


def test_clef_sequential_batch_and_both_compare_orders(client, weights):
    items = [{"state": {"p": p}, "questions": {"q": NOUL}} for p in (0, 1, 0.5)]
    response = client.post("/v1/systemone/batch", json={"requests": items, "set_size": 2}).json()
    assert [r["answers"]["q"]["noul"] for r in response["results"]] == [0, 1, 0.5]
    assert response["usage"]["input_tokens"] == 21
    result = client.post(
        "/v1/compare", json={"a": {"text": "red"}, "b": {"text": "blue"}, "criteria": "prefer red"}
    ).json()
    assert result["winner"] == "a"
    assert result["usage"]["input_tokens"] == 14
    recorded = calls(weights)
    assert recorded[:3] == items
    assert len(recorded) == 5
    assert recorded[3]["state"].endswith("blue")
    assert recorded[4]["state"].endswith("red")


def test_worker_failure_is_visible(client):
    def submit(state):
        return client.post("/v1/systemone", json={"state": state, "questions": {"q": NOUL}})

    assert submit("invalid").status_code == 400
    assert submit("valid").status_code == 200
    assert submit("exit").status_code == 500
    assert client.get("/health").status_code == 503
