"""Text-only Clef 2 via the dedicated Qwen4 decision path in mlx-node."""

from __future__ import annotations

import json
import socket
import subprocess
import threading
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from mlx_d1.errors import ConfigError, ModelNotAvailable, QuestionError, RequestError
from mlx_d1.weights import require_checkpoint

MAX_QUESTIONS = 64


def check_clef_request(questions: Mapping[str, Any], images: Sequence[Any] | None) -> None:
    if images:
        raise QuestionError("Clef 2 is text-only and does not support images")
    if len(questions) > MAX_QUESTIONS:
        raise QuestionError(f"Clef 2 supports at most {MAX_QUESTIONS} questions")
    for name, question in questions.items():
        kind = question["type"]
        if kind not in ("noul", "choice", "score"):
            raise QuestionError(f"{name}: Clef 2 does not support {kind} questions")
        allowed = {"type", "instructions", "criteria"}
        if kind == "choice":
            if question.get("multiple"):
                raise QuestionError(f"{name}: Clef 2 does not support multiple choice selections")
            if len(question["criteria"]) > 255:
                raise QuestionError(f"{name}: Clef 2 supports at most 255 choice options")
            allowed.add("multiple")
        if extra := question.keys() - allowed:
            raise QuestionError(f"{name}: unsupported Clef 2 fields: {', '.join(sorted(extra))}")
        criteria = question.get("criteria")
        if (
            kind == "noul"
            and criteria is not None
            and (not isinstance(criteria, dict) or criteria.keys() - {"true", "false"})
        ):
            raise QuestionError(f"{name}: Clef 2 noul criteria may only describe true and false")


def checkpoint(path: Path) -> Path:
    if not path.expanduser().is_dir():
        raise ModelNotAvailable("Clef 2 requires --model pointing to a local checkpoint directory")
    local = require_checkpoint(path)
    config = json.loads((local / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") not in (
        "qwen4_moe",
        "qwen4_exp",
        "qwen4_moe_text",
        "qwen4_exp_text",
    ):
        raise ModelNotAvailable("Clef 2 requires a Qwen4 checkpoint")
    for asset in ("joint_head_config.json", "joint_head.safetensors", "tiktoken.model"):
        if not (local / asset).is_file():
            raise ModelNotAvailable(f"Clef 2 checkpoint is missing {asset}")
    return local


class ClefBackend:
    name = "clef"

    def __init__(self, model_id: str, *, weights_path: Path, runtime: Path) -> None:
        self.model_id = model_id
        self._lock = threading.Lock()
        module = runtime.expanduser().resolve() / "packages/lm/dist/clef.js"
        if not module.is_file():
            raise ConfigError("Set --clef-runtime to a built mlx-node checkout")
        worker = Path(__file__).with_name("clef_worker.mjs")
        local = checkpoint(weights_path)
        parent, child = socket.socketpair()
        with parent, child:
            parent.settimeout(600)
            fd = child.fileno()
            try:
                self._process = subprocess.Popen(
                    ["node", str(worker), str(module), str(local), str(fd)],
                    pass_fds=(fd,),
                    stdin=subprocess.DEVNULL,
                )
            except FileNotFoundError as exc:
                raise ConfigError("Clef 2 requires Node.js on PATH") from exc
            self._channel = parent.makefile("rwb")
        try:
            if self._receive() != {"ready": True}:
                raise RuntimeError("Clef 2 worker did not confirm model loading")
        except BaseException:
            self.close()
            raise

    @property
    def loaded(self) -> bool:
        return self._process.poll() is None

    def _receive(self) -> dict[str, Any]:
        line = self._channel.readline()
        if not line:
            raise RuntimeError("Clef 2 worker exited. Check the server log.")
        result = json.loads(line)
        if not isinstance(result, dict):
            raise RuntimeError("Invalid Clef 2 response")
        return result

    def _predict(self, state: Any, questions: Mapping[str, Any]) -> dict[str, Any]:
        # The runtime accepts single choice only and rejects even multiple=false.
        specs = {
            name: {k: v for k, v in spec.items() if k != "multiple"}
            for name, spec in questions.items()
        }
        payload = json.dumps({"state": state, "questions": specs}, ensure_ascii=False).encode()
        try:
            self._channel.write(payload + b"\n")
            self._channel.flush()
            result = self._receive()
        except (OSError, ValueError, RuntimeError):
            # A lost reply must never be consumed by the next request.
            self._shutdown()
            raise
        if "error" in result:
            if result.get("invalid"):
                raise RequestError(400, "validation_error", result["error"])
            raise RuntimeError(result["error"])
        for name, spec in specs.items():
            answer = result["answers"][name]
            if spec["type"] == "noul":
                probability = answer["noul"]
                answer["probabilities"] = {"true": probability, "false": 1 - probability}
        return result

    def system_one(
        self,
        state: Any,
        questions: Mapping[str, Any],
        media: Sequence[Any] | None = None,
        *,
        score_readout: str | None = None,
        set_size: int | None = None,
    ) -> dict[str, Any]:
        check_clef_request(questions, media)
        with self._lock:
            return self._predict(state, questions)

    def system_one_batch(
        self,
        requests: Sequence[tuple[Any, Mapping[str, Any], Sequence[Any] | None]],
        *,
        score_readout: str | None = None,
        set_size: int | None = None,
    ) -> list[dict[str, Any]]:
        for _, questions, media in requests:
            check_clef_request(questions, media)
        with self._lock:
            return [self._predict(state, questions) for state, questions, _ in requests]

    def _shutdown(self) -> None:
        with suppress(OSError):
            self._channel.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def close(self) -> None:
        with self._lock:
            self._shutdown()
