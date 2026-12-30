# SPDX-License-Identifier: MIT
"""RFBench M3 — VLM proposer layer (headless, Qt-free).

Spec anchors: goal spec §1 (VLM dual-path decision), §10 (VLM loop caps:
≤3 AP moves, ≤1 channel reassignment, ≤2 power changes per turn; rotation
changes capped at 3 by orchestrator decision — PROJECT_PLAN decision log),
§13 (mock the proposer in CI; NO real LLM call), §15 (qwen4 multimodal
default; gemma4:26b text-only — a PNG render is NEVER routed to the text
model), §17 (local Ollama). Interfaces pinned in docs/ARCHITECTURE.md
("M3 VLM-loop contracts", pinned 2026-12-26).

Dual-path design
----------------
* :class:`OllamaProposer` — multimodal path preferred: when a PNG render is
  supplied it POSTs ``{"model": multimodal_model, "prompt": ..., "images":
  [<base64 png>], "stream": false, "format": "json"}`` to
  ``{endpoint}/api/generate``. Endpoint choice: the Ollama **generate** API
  (``/api/generate``) is the pinned transport — it accepts a base64 ``images``
  array for multimodal models and a ``format: "json"`` hint for structured
  output; the chat API is deliberately not used so one code path covers both
  qwen4 (multimodal) and gemma4:26b (text-only).
* If the multimodal attempt fails (transport error, unparseable output, or an
  over-cap proposal) the proposer falls back to the **text-only** path: JSON
  metrics only, sent to ``text_model`` (gemma4:26b). The text path never sees
  a PNG (spec §15).
* :class:`TextOnlyProposer` — standalone text-only proposer for deployments
  configured without a multimodal model; ignores any ``render_png`` bytes.
* :func:`get_proposer` — factory: config carries a non-empty
  ``vlm.multimodal_model`` → :class:`OllamaProposer` (dual path); otherwise
  :class:`TextOnlyProposer`. The factory performs NO network I/O, so it is
  safe in tests.

Robustness
----------
* Model prose often wraps the JSON object in fences or chatter;
  :func:`extract_json_block` recovers the first balanced top-level JSON
  object (plain → fenced block → brace scan honoring strings/escapes).
* Transport/HTTP/parse failures retry with exponential backoff
  (``max_retries`` retries after the first attempt, default 2 → 3 attempts,
  delays ``backoff_base_s * 2**attempt``) then raise :class:`ProposalError`.
  Over-cap proposals are deterministic schema violations and raise
  :class:`ProposalError` immediately (no retry).
* Cap enforcement lives in :func:`parse_proposal`: ap_moves ≤
  ``constraints.max_ap_moves`` (3), channel_reassignments ≤
  ``constraints.max_channel_reassignments`` (1), power_changes ≤
  ``constraints.max_power_changes`` (2), rotation_changes ≤
  ``constraints.max_rotation_changes`` (3).

Only numpy/stdlib/PyYAML + sibling ``rfbengine`` modules are imported here;
nothing from Qt (grep-verified acceptance rule).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import re
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import yaml

from rfbengine.metrics import MetricsPacket

__all__ = [
    "VLMConstraints",
    "VLMProposal",
    "ProposalError",
    "VLMProposer",
    "OllamaProposer",
    "TextOnlyProposer",
    "OllamaVLMProposer",
    "TextOnlyVLMProposer",
    "load_config",
    "get_proposer",
    "extract_json_block",
    "parse_proposal",
    "DEFAULT_ENDPOINT",
    "DEFAULT_MULTIMODAL_MODEL",
    "DEFAULT_TEXT_MODEL",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_BACKOFF_BASE_S",
]

# ---------------------------------------------------------------- defaults
DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_MULTIMODAL_MODEL = "qwen4:35b-a3b-q4_K_M"
DEFAULT_TEXT_MODEL = "gemma4:26b"
DEFAULT_TIMEOUT_S = 120.0
#: Number of RETRIES after the first attempt (spec/ARCHITECTURE: "2 retries").
DEFAULT_MAX_RETRIES = 2
#: Exponential backoff base in seconds; delay before retry k is base * 2**k.
DEFAULT_BACKOFF_BASE_S = 0.5


class ProposalError(Exception):
    """Over-cap, malformed, or unreachable VLM proposal (M3 pin)."""


# ---------------------------------------------------------------- schema


@dataclass(frozen=True)
class VLMConstraints:
    """Per-turn bounds handed to a proposer (M3 pin, ARCHITECTURE.md).

    ``locked_ap_ids`` carries every AP whose ``channel_source == "locked"``
    (spec §8: the optimizer reassigns only unlocked channels). The caps default
    to the spec §10 values; the orchestrator may tighten them per turn.
    ``obstacle_rects`` is validator input (Agent H's strict validator), carried
    here so one constraints object describes the whole turn.
    """

    floor_width_ft: float
    floor_height_ft: float
    locked_ap_ids: frozenset
    tx_bounds_dbm: tuple
    allowed_bands: tuple
    max_ap_moves: int = 3
    max_channel_reassignments: int = 1
    max_power_changes: int = 2
    max_rotation_changes: int = 3
    obstacle_rects: tuple = ()


@dataclass(frozen=True)
class VLMProposal:
    """Strict-schema proposal produced by a proposer (M3 pin).

    ``ap_moves`` entries are ``(ap_id, x_ft, y_ft)``; ``rotation_changes``
    entries ``(ap_id, rotation_deg)``; ``channel_reassignments`` entries
    ``(ap_id, channel)``; ``power_changes`` entries ``(ap_id, delta_dbm)``.
    ``raw`` keeps the model's own JSON dict for the audit trail.
    """

    ap_moves: tuple
    rotation_changes: tuple
    channel_reassignments: tuple
    power_changes: tuple
    notes: str = ""
    raw: dict = field(default_factory=dict)


# ---------------------------------------------------------------- parsing


def extract_json_block(text: Any) -> dict:
    """Recover the first top-level JSON object from model output.

    Handles three shapes, in order of preference: (1) the whole text is JSON,
    (2) a ```json fenced block, (3) a balanced-brace scan of prose (string-
    and escape-aware). Raises :class:`ProposalError` when no JSON object is
    found or the result is not a mapping.
    """
    if not isinstance(text, str) or not text.strip():
        raise ProposalError("VLM output is empty or not text")

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass

    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(match.group(1))
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj

    # Balanced-brace scan over prose; only top-level blocks are candidates.
    start: Optional[int] = None
    depth = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except (json.JSONDecodeError, ValueError):
                        obj = None
                    if isinstance(obj, dict):
                        return obj
                    start = None  # unusable block; keep scanning
    raise ProposalError("no JSON object found in VLM output")


def _as_sequence(entry: Any, length: int, what: str) -> tuple:
    if isinstance(entry, (list, tuple)) and len(entry) == length:
        return tuple(entry)
    raise ProposalError(f"malformed {what} entry: {entry!r} (expected sequence of length {length})")


def _ap_id(entry: Any) -> str:
    return str(entry[0])


def parse_proposal(payload: Any, constraints: VLMConstraints) -> VLMProposal:
    """Validate a raw model payload against the caps and build a VLMProposal.

    Enforces the spec §10 caps from ``constraints`` (defaults 3 AP moves,
    1 channel reassignment, 2 power changes, 3 rotation changes) and the strict
    entry shapes. Over-cap or malformed payloads raise :class:`ProposalError`
    WITHOUT retry (deterministic schema violations).
    """
    if not isinstance(payload, dict):
        raise ProposalError(f"VLM proposal payload must be a JSON object, got {type(payload).__name__}")

    raw_ap_moves = payload.get("ap_moves") or []
    raw_rotations = payload.get("rotation_changes") or []
    raw_channels = payload.get("channel_reassignments") or []
    raw_power = payload.get("power_changes") or []
    for name, value in (
        ("ap_moves", raw_ap_moves),
        ("rotation_changes", raw_rotations),
        ("channel_reassignments", raw_channels),
        ("power_changes", raw_power),
    ):
        if not isinstance(value, (list, tuple)):
            raise ProposalError(f"proposal field {name!r} must be a list, got {type(value).__name__}")

    if len(raw_ap_moves) > constraints.max_ap_moves:
        raise ProposalError(
            f"proposal exceeds AP-move cap: {len(raw_ap_moves)} > {constraints.max_ap_moves} (spec §10: ≤3/turn)"
        )
    if len(raw_channels) > constraints.max_channel_reassignments:
        raise ProposalError(
            f"proposal exceeds channel-reassignment cap: {len(raw_channels)} > "
            f"{constraints.max_channel_reassignments} (spec §10: ≤1/turn)"
        )
    if len(raw_power) > constraints.max_power_changes:
        raise ProposalError(
            f"proposal exceeds power-change cap: {len(raw_power)} > {constraints.max_power_changes} (spec §10: ≤2/turn)"
        )
    if len(raw_rotations) > constraints.max_rotation_changes:
        raise ProposalError(
            f"proposal exceeds rotation-change cap: {len(raw_rotations)} > "
            f"{constraints.max_rotation_changes} (orchestrator cap, 3/turn)"
        )

    ap_moves = tuple((_ap_id(e), float(e[1]), float(e[2])) for e in (_as_sequence(m, 3, "ap_move") for m in raw_ap_moves))
    rotation_changes = tuple((_ap_id(e), float(e[1])) for e in (_as_sequence(r, 2, "rotation_change") for r in raw_rotations))
    # Channel ids stay as the model gave them (int or str; the catalog decides).
    channel_reassignments = tuple((_ap_id(e), e[1]) for e in (_as_sequence(c, 2, "channel_reassignment") for c in raw_channels))
    power_changes = tuple((_ap_id(e), float(e[1])) for e in (_as_sequence(p, 2, "power_change") for p in raw_power))

    notes = payload.get("notes", "")
    if not isinstance(notes, str):
        notes = str(notes)

    return VLMProposal(
        ap_moves=ap_moves,
        rotation_changes=rotation_changes,
        channel_reassignments=channel_reassignments,
        power_changes=power_changes,
        notes=notes,
        raw=dict(payload),
    )


# ---------------------------------------------------------------- config


def load_config(path: Any) -> dict:
    """Load config.yaml via ``yaml.safe_load``; returns ``{}`` when empty.

    Raises ``FileNotFoundError`` for a missing path (caller's problem to catch).
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------- transport


def _default_transport(url: str, body: bytes, timeout_s: float) -> bytes:
    """Stdlib-urllib POST used in production; tests inject their own callable."""
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return response.read()


Transport = Callable[[str, bytes, float], bytes]
SleepFn = Callable[[float], None]


# ---------------------------------------------------------------- proposers


class VLMProposer(ABC):
    """Abstract proposer (M3 pin). Implementations never raise anything except
    :class:`ProposalError`."""

    @abstractmethod
    def propose(
        self,
        render_png: Optional[bytes],
        metrics: MetricsPacket,
        constraints: VLMConstraints,
    ) -> VLMProposal:
        """Return a capped :class:`VLMProposal` for this turn."""


class _OllamaBase(VLMProposer):
    """Shared Ollama HTTP machinery: retry w/ backoff, request, parse."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: Optional[Transport] = None,
        sleep: SleepFn = time.sleep,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    ) -> None:
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.backoff_base_s = float(backoff_base_s)
        self._transport: Transport = transport if transport is not None else _default_transport
        self._sleep: SleepFn = sleep
        self.url = str(endpoint).rstrip("/") + "/api/generate"
        #: Which path served the last propose(): "multimodal" | "text" | None.
        self.last_path: Optional[str] = None

    def _post_once(self, model: str, prompt: str, images: Optional[list]) -> dict:
        payload: dict = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }
        if images:
            payload["images"] = images
        body = json.dumps(payload).encode("utf-8")
        response_bytes = self._transport(self.url, body, self.timeout_s)
        response = json.loads(response_bytes)
        if not isinstance(response, dict):
            raise ProposalError(f"Ollama response is not a JSON object: {response!r}")
        text = response.get("response", "")
        if not isinstance(text, str) or not text.strip():
            raise ProposalError("Ollama response carried no text")
        return extract_json_block(text)

    def _generate_with_retry(
        self, model: str, prompt: str, images: Optional[list], constraints: VLMConstraints
    ) -> VLMProposal:
        """POST with exponential-backoff retries; over-cap errors do NOT retry."""
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                return parse_proposal(self._post_once(model, prompt, images), constraints)
            except ProposalError as exc:
                # Over-cap / malformed-but-parseable output is a deterministic
                # schema violation: surface immediately, no retry.
                if _is_cap_error(exc):
                    raise
                last_exc = exc
            except Exception as exc:  # transport, HTTP, JSON decode, timeout
                last_exc = exc
            if attempt < self.max_retries:
                self._sleep(self.backoff_base_s * (2**attempt))
        raise ProposalError(
            f"Ollama generate failed after {self.max_retries + 1} attempt(s) "
            f"(model={model!r}, url={self.url!r}): {last_exc}"
        ) from last_exc


def _is_cap_error(exc: ProposalError) -> bool:
    return "exceeds" in str(exc) and "cap" in str(exc)


class OllamaProposer(_OllamaBase):
    """Dual-path proposer: multimodal PNG+text preferred, text-only fallback.

    ``multimodal_model`` (default qwen4:35b-a3b-q4_K_M) receives the base64
    PNG render plus the text prompt; ``text_model`` (default gemma4:26b)
    receives JSON metrics only and NEVER a PNG (spec §15).
    """

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        multimodal_model: str = DEFAULT_MULTIMODAL_MODEL,
        text_model: str = DEFAULT_TEXT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: Optional[Transport] = None,
        sleep: SleepFn = time.sleep,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    ) -> None:
        super().__init__(
            endpoint=endpoint,
            timeout_s=timeout_s,
            transport=transport,
            sleep=sleep,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
        )
        self.multimodal_model = multimodal_model
        self.text_model = text_model

    def propose(
        self,
        render_png: Optional[bytes],
        metrics: MetricsPacket,
        constraints: VLMConstraints,
    ) -> VLMProposal:
        if render_png:
            prompt = _build_prompt(metrics, constraints, include_image=True)
            images = [base64.b64encode(bytes(render_png)).decode("ascii")]
            try:
                proposal = self._generate_with_retry(
                    self.multimodal_model, prompt, images, constraints
                )
                self.last_path = "multimodal"
                return proposal
            except ProposalError as exc:
                # Over-cap proposals are deterministic schema violations and
                # must surface (spec §10 caps); transport/parse failures fall
                # back to the text-only path — which never sees the PNG.
                if _is_cap_error(exc):
                    raise
        return self._propose_text_only(metrics, constraints)

    def _propose_text_only(
        self, metrics: MetricsPacket, constraints: VLMConstraints
    ) -> VLMProposal:
        prompt = _build_prompt(metrics, constraints, include_image=False)
        proposal = self._generate_with_retry(
            self.text_model, prompt, None, constraints
        )
        self.last_path = "text"
        return proposal


class TextOnlyProposer(_OllamaBase):
    """Text-only proposer: JSON metrics only; never sends a PNG (spec §15)."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_TEXT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: Optional[Transport] = None,
        sleep: SleepFn = time.sleep,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    ) -> None:
        super().__init__(
            endpoint=endpoint,
            timeout_s=timeout_s,
            transport=transport,
            sleep=sleep,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
        )
        self.model = model

    def propose(
        self,
        render_png: Optional[bytes],
        metrics: MetricsPacket,
        constraints: VLMConstraints,
    ) -> VLMProposal:
        # render_png is deliberately ignored: gemma4:26b never receives a PNG.
        del render_png
        return self._propose_text_only(metrics, constraints)

    def _propose_text_only(
        self, metrics: MetricsPacket, constraints: VLMConstraints
    ) -> VLMProposal:
        prompt = _build_prompt(metrics, constraints, include_image=False)
        proposal = self._generate_with_retry(
            self.model, prompt, None, constraints
        )
        self.last_path = "text"
        return proposal


# Older ARCHITECTURE snippet used VLM-suffixed names; keep both importable.
OllamaVLMProposer = OllamaProposer
TextOnlyVLMProposer = TextOnlyProposer


def _build_prompt(metrics: MetricsPacket, constraints: VLMConstraints, include_image: bool) -> str:
    """Deterministic text prompt: task, constraints, metrics JSON, output schema."""
    metrics_dict = dataclasses.asdict(metrics)
    locked = sorted(str(ap_id) for ap_id in constraints.locked_ap_ids)
    lines = [
        "You are the RF design proposer for RFBench, an indoor predictive wireless design tool.",
        "Propose improvements to the access-point layout for ONE optimization turn.",
        "",
        "Hard per-turn caps (a proposal exceeding any cap is rejected):",
        f"- ap_moves: at most {constraints.max_ap_moves}",
        f"- channel_reassignments: at most {constraints.max_channel_reassignments}",
        f"- power_changes: at most {constraints.max_power_changes}",
        f"- rotation_changes: at most {constraints.max_rotation_changes}",
        "",
        "Floor plan (feet, origin top-left, +x right, +y down):",
        f"- width_ft: {constraints.floor_width_ft}",
        f"- height_ft: {constraints.floor_height_ft}",
        f"- locked_ap_ids (channel_source == 'locked'; NEVER reassign their channels): {locked}",
        f"- tx_bounds_dbm: {list(constraints.tx_bounds_dbm)}",
        f"- allowed_bands: {list(constraints.allowed_bands)}",
        f"- obstacle_rects (blocks AP placement; validator input): {list(constraints.obstacle_rects)}",
        "",
        "Current predicted metrics:",
        json.dumps(metrics_dict, sort_keys=True, default=str),
    ]
    if include_image:
        lines.append("")
        lines.append("A PNG render of the current heatmap layer is attached as the image input.")
    lines.extend(
        [
            "",
            "Respond with ONLY a JSON object (no prose) using exactly this schema:",
            '{"ap_moves": [[ap_id, x_ft, y_ft], ...], '
            '"rotation_changes": [[ap_id, rotation_deg], ...], '
            '"channel_reassignments": [[ap_id, channel], ...], '
            '"power_changes": [[ap_id, delta_dbm], ...], '
            '"notes": "brief rationale"}',
            "Use empty lists where a category has no changes. power_changes are DELTAS in dBm.",
        ]
    )
    return "\n".join(lines)


def get_proposer(
    config: Optional[dict],
    transport: Optional[Transport] = None,
    sleep: SleepFn = time.sleep,
) -> VLMProposer:
    """Factory: pick multimodal vs text-only per config (no network I/O here).

    ``config`` is the dict returned by :func:`load_config`. A non-empty
    ``vlm.multimodal_model`` selects :class:`OllamaProposer` (dual path);
    otherwise a :class:`TextOnlyProposer` is returned. Unknown/missing keys
    fall back to the module defaults. ``transport``/``sleep`` are injectable
    for tests (no real sockets).
    """
    vlm_cfg = (config or {}).get("vlm") or {}
    endpoint = vlm_cfg.get("endpoint") or DEFAULT_ENDPOINT
    timeout_s = float(vlm_cfg.get("timeout_s", DEFAULT_TIMEOUT_S))
    text_model = vlm_cfg.get("text_model") or DEFAULT_TEXT_MODEL
    multimodal_model = vlm_cfg.get("multimodal_model")

    if multimodal_model:
        return OllamaProposer(
            endpoint=endpoint,
            multimodal_model=str(multimodal_model),
            text_model=str(text_model),
            timeout_s=timeout_s,
            transport=transport,
            sleep=sleep,
        )
    return TextOnlyProposer(
        endpoint=endpoint,
        model=str(text_model),
        timeout_s=timeout_s,
        transport=transport,
        sleep=sleep,
    )
