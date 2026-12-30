# SPDX-License-Identifier: MIT
"""RFBench M3 — rfbengine.vlm tests (engine-style, Qt-free, NO network).

Spec §13: mock the proposer / inject a fake transport; never a real LLM call.
Every Ollama interaction here goes through an injected ``transport`` callable,
so no socket is ever opened (CI-safe).
"""

from __future__ import annotations

import base64
import dataclasses
import json

import pytest

from rfbengine.metrics import MetricsPacket, PerApSummary
from rfbengine.vlm import (
    DEFAULT_BACKOFF_BASE_S,
    DEFAULT_ENDPOINT,
    DEFAULT_MULTIMODAL_MODEL,
    DEFAULT_TEXT_MODEL,
    DEFAULT_TIMEOUT_S,
    OllamaProposer,
    ProposalError,
    TextOnlyProposer,
    VLMConstraints,
    VLMProposal,
    VLMProposer,
    extract_json_block,
    get_proposer,
    load_config,
    parse_proposal,
)


# ------------------------------------------------------------------ fixtures


def make_constraints(**overrides) -> VLMConstraints:
    fields = dict(
        floor_width_ft=100.0,
        floor_height_ft=80.0,
        locked_ap_ids=frozenset({"ap-locked-1"}),
        tx_bounds_dbm=(-100.0, 60.0),
        allowed_bands=("2.4", "5", "6"),
    )
    fields.update(overrides)
    return VLMConstraints(**fields)


def make_metrics() -> MetricsPacket:
    return MetricsPacket(
        coverage_pct=82.5,
        cci_score=0.4,
        roaming_overlap_pct=25.0,
        ap_count=2,
        per_ap=[
            PerApSummary(
                ap_id="ap-1", position_ft=(10.0, 10.0), channel=36,
                tx_power_dbm=20.0, cell_edge_radius_ft=42.0,
            ),
            PerApSummary(
                ap_id="ap-2", position_ft=(60.0, 50.0), channel=1,
                tx_power_dbm=17.0, cell_edge_radius_ft=None,
            ),
        ],
    )


class FakeTransport:
    """Injected transport: records calls, replays scripted responses/errors."""

    def __init__(self, responses):
        # Each item: bytes (success body), Exception instance (raise), or
        # callable(body_bytes) -> bytes for dynamic behaviour.
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, url: str, body: bytes, timeout_s: float) -> bytes:
        self.calls.append(
            {"url": url, "body": json.loads(body), "timeout_s": timeout_s}
        )
        if not self.responses:
            raise AssertionError("FakeTransport exhausted: unexpected extra call")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(body)
        return item


class SleepRecorder:
    def __init__(self):
        self.delays: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def ollama_body(text: str) -> bytes:
    """Wrap model prose the way Ollama's /api/generate does."""
    return json.dumps({"model": "x", "response": text, "done": True}).encode()


@pytest.fixture
def constraints() -> VLMConstraints:
    return make_constraints()


@pytest.fixture
def metrics() -> MetricsPacket:
    return make_metrics()


# ------------------------------------------------------------------ schema


class TestSchema:
    def test_constraints_frozen(self):
        c = make_constraints()
        with pytest.raises(dataclasses.FrozenInstanceError):
            c.floor_width_ft = 1.0

    def test_constraints_defaults_match_spec_caps(self):
        c = make_constraints()
        assert c.max_ap_moves == 3
        assert c.max_channel_reassignments == 1
        assert c.max_power_changes == 2
        assert c.max_rotation_changes == 3
        assert c.obstacle_rects == ()

    def test_constraints_custom_caps(self):
        c = make_constraints(max_ap_moves=1, max_channel_reassignments=0)
        assert c.max_ap_moves == 1
        assert c.max_channel_reassignments == 0

    def test_proposal_frozen(self):
        p = VLMProposal(ap_moves=(), rotation_changes=(), channel_reassignments=(), power_changes=())
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.ap_moves = ()

    def test_proposal_defaults(self):
        p = VLMProposal(ap_moves=(), rotation_changes=(), channel_reassignments=(), power_changes=())
        assert p.notes == ""
        assert p.raw == {}
        # default_factory: each instance gets its own dict
        p2 = VLMProposal(ap_moves=(), rotation_changes=(), channel_reassignments=(), power_changes=())
        assert p.raw is not p2.raw

    def test_locked_ap_ids_is_frozenset(self):
        c = make_constraints(locked_ap_ids=frozenset({"a", "b"}))
        assert isinstance(c.locked_ap_ids, frozenset)
        assert c.locked_ap_ids == frozenset({"a", "b"})

    def test_proposer_is_abc(self):
        with pytest.raises(TypeError):
            VLMProposer()  # type: abstract instantiation must fail


# ------------------------------------------------------------------ parse_proposal caps


GOOD_PAYLOAD = {
    "ap_moves": [["ap-1", 12.0, 34.0]],
    "rotation_changes": [["ap-2", 90.0]],
    "channel_reassignments": [["ap-2", 44]],
    "power_changes": [["ap-1", -3.0]],
    "notes": "spread CCI",
}


class TestParseProposal:
    def test_happy_path(self):
        p = parse_proposal(GOOD_PAYLOAD, make_constraints())
        assert p.ap_moves == (("ap-1", 12.0, 34.0),)
        assert p.rotation_changes == (("ap-2", 90.0),)
        assert p.channel_reassignments == (("ap-2", 44),)
        assert p.power_changes == (("ap-1", -3.0),)
        assert p.notes == "spread CCI"
        assert p.raw == GOOD_PAYLOAD

    def test_empty_payloads_ok(self):
        p = parse_proposal({"ap_moves": [], "rotation_changes": [],
                            "channel_reassignments": [], "power_changes": []},
                           make_constraints())
        assert p.ap_moves == () and p.channel_reassignments == ()

    def test_over_cap_ap_moves_raises(self):
        payload = dict(GOOD_PAYLOAD, ap_moves=[["ap-1", 1.0, 1.0]] * 4)
        with pytest.raises(ProposalError, match="AP-move cap"):
            parse_proposal(payload, make_constraints())

    def test_over_cap_channel_reassignments_raises(self):
        payload = dict(GOOD_PAYLOAD, channel_reassignments=[["ap-1", 1], ["ap-2", 6]])
        with pytest.raises(ProposalError, match="channel-reassignment cap"):
            parse_proposal(payload, make_constraints())

    def test_over_cap_power_changes_raises(self):
        payload = dict(GOOD_PAYLOAD, power_changes=[["ap-1", 1.0], ["ap-2", 1.0], ["ap-1", 2.0]])
        with pytest.raises(ProposalError, match="power-change cap"):
            parse_proposal(payload, make_constraints())

    def test_over_cap_rotation_changes_raises(self):
        payload = dict(GOOD_PAYLOAD, rotation_changes=[["ap-1", 1.0]] * 4)
        with pytest.raises(ProposalError, match="rotation-change cap"):
            parse_proposal(payload, make_constraints())

    def test_at_cap_accepted(self):
        payload = dict(
            GOOD_PAYLOAD,
            ap_moves=[["ap-1", 1.0, 1.0]] * 3,
            channel_reassignments=[["ap-1", 1]],
            power_changes=[["ap-1", 1.0], ["ap-2", 1.0]],
            rotation_changes=[["ap-1", 1.0]] * 3,
        )
        p = parse_proposal(payload, make_constraints())
        assert len(p.ap_moves) == 3

    def test_malformed_entry_raises(self):
        with pytest.raises(ProposalError):
            parse_proposal({"ap_moves": [["ap-1", 1.0]]}, make_constraints())  # len 2, need 3

    def test_non_dict_payload_raises(self):
        with pytest.raises(ProposalError):
            parse_proposal([1, 2, 3], make_constraints())

    def test_channel_id_type_preserved(self):
        p = parse_proposal({"channel_reassignments": [["ap-1", "36-40"]]}, make_constraints())
        assert p.channel_reassignments == (("ap-1", "36-40"),)


# ------------------------------------------------------------------ extract_json_block


class TestExtractJsonBlock:
    def test_plain_json(self):
        assert extract_json_block('{"a": 1}') == {"a": 1}

    def test_fenced_block(self):
        text = 'Here you go:\n```json\n{"a": 1, "b": [2, 3]}\n```\nHope that helps.'
        assert extract_json_block(text) == {"a": 1, "b": [2, 3]}

    def test_fenced_block_no_language_tag(self):
        assert extract_json_block("```\n{\"a\": 1}\n```") == {"a": 1}

    def test_prose_wrapped(self):
        text = 'Sure! {"ap_moves": [["ap-1", 1.0, 2.0]], "notes": "x"} — capped per spec.'
        assert extract_json_block(text)["ap_moves"] == [["ap-1", 1.0, 2.0]]

    def test_braces_inside_strings_do_not_confuse_scan(self):
        text = 'prose {"notes": "has } and { braces", "n": 1} tail'
        assert extract_json_block(text) == {"notes": "has } and { braces", "n": 1}

    def test_escaped_quotes_inside_strings(self):
        text = r'wrap {"s": "quote \" inside"} end'
        assert extract_json_block(text) == {"s": 'quote " inside'}

    def test_no_json_raises(self):
        with pytest.raises(ProposalError):
            extract_json_block("I cannot help with that.")

    def test_empty_raises(self):
        with pytest.raises(ProposalError):
            extract_json_block("")

    def test_non_string_raises(self):
        with pytest.raises(ProposalError):
            extract_json_block(None)


# ------------------------------------------------------------------ retry / backoff


class TestRetryBackoff:
    def test_retries_then_succeeds(self):
        transport = FakeTransport([
            ConnectionError("refused"),
            ConnectionError("refused"),
            ollama_body(json.dumps(GOOD_PAYLOAD)),
        ])
        sleeps = SleepRecorder()
        prop = OllamaProposer(transport=transport, sleep=sleeps, backoff_base_s=1.0)
        p = prop.propose(None, make_metrics(), make_constraints())
        assert p.ap_moves == (("ap-1", 12.0, 34.0),)
        assert len(transport.calls) == 3
        assert sleeps.delays == [1.0, 2.0]  # exponential: base * 2**attempt

    def test_exhausted_retries_raises_proposal_error(self):
        transport = FakeTransport([TimeoutError("t")] * 3)
        prop = OllamaProposer(transport=transport, sleep=SleepRecorder(), backoff_base_s=0.0)
        with pytest.raises(ProposalError, match="3 attempt"):
            prop.propose(None, make_metrics(), make_constraints())
        assert len(transport.calls) == 3

    def test_over_cap_not_retried(self):
        over = ollama_body(json.dumps(dict(GOOD_PAYLOAD, ap_moves=[["ap-1", 1.0, 1.0]] * 4)))
        transport = FakeTransport([over])
        prop = OllamaProposer(transport=transport, sleep=SleepRecorder())
        with pytest.raises(ProposalError, match="cap"):
            prop.propose(None, make_metrics(), make_constraints())
        assert len(transport.calls) == 1  # deterministic violation: no retry

    def test_unparseable_output_retries(self):
        transport = FakeTransport([
            ollama_body("no json here"),
            ollama_body(json.dumps(GOOD_PAYLOAD)),
        ])
        prop = OllamaProposer(transport=transport, sleep=SleepRecorder(), backoff_base_s=0.0)
        p = prop.propose(None, make_metrics(), make_constraints())
        assert len(p.ap_moves) == 1
        assert len(transport.calls) == 2

    def test_timeout_passed_through(self):
        transport = FakeTransport([ollama_body(json.dumps(GOOD_PAYLOAD))])
        prop = OllamaProposer(endpoint="http://example:11434", timeout_s=7.5,
                               transport=transport, sleep=SleepRecorder())
        prop.propose(None, make_metrics(), make_constraints())
        call = transport.calls[0]
        assert call["timeout_s"] == 7.5
        assert call["url"] == "http://example:11434/api/generate"

    def test_endpoint_trailing_slash_normalized(self):
        transport = FakeTransport([ollama_body(json.dumps(GOOD_PAYLOAD))])
        prop = OllamaProposer(endpoint="http://example:11434/", transport=transport,
                               sleep=SleepRecorder())
        prop.propose(None, make_metrics(), make_constraints())
        assert transport.calls[0]["url"] == "http://example:11434/api/generate"


# ------------------------------------------------------------------ dual path


class TestDualPath:
    def test_png_present_routes_to_multimodal_model(self):
        transport = FakeTransport([ollama_body(json.dumps(GOOD_PAYLOAD))])
        prop = OllamaProposer(transport=transport, sleep=SleepRecorder())
        p = prop.propose(b"\x89PNG fake bytes", make_metrics(), make_constraints())
        assert len(p.ap_moves) == 1
        assert prop.last_path == "multimodal"
        body = transport.calls[0]["body"]
        assert body["model"] == DEFAULT_MULTIMODAL_MODEL
        assert body["images"] == [base64.b64encode(b"\x89PNG fake bytes").decode()]
        assert body["stream"] is False

    def test_png_none_routes_to_text_model(self):
        transport = FakeTransport([ollama_body(json.dumps(GOOD_PAYLOAD))])
        prop = OllamaProposer(transport=transport, sleep=SleepRecorder())
        prop.propose(None, make_metrics(), make_constraints())
        assert prop.last_path == "text"
        body = transport.calls[0]["body"]
        assert body["model"] == DEFAULT_TEXT_MODEL
        assert "images" not in body

    def test_multimodal_failure_falls_back_to_text(self):
        # Multimodal path exhausts its retries (3 attempts), then the text
        # fallback serves the turn.
        transport = FakeTransport([
            ConnectionError("multimodal down"),
            ConnectionError("multimodal down"),
            ConnectionError("multimodal down"),
            ollama_body(json.dumps(GOOD_PAYLOAD)),
        ])
        prop = OllamaProposer(transport=transport, sleep=SleepRecorder(), backoff_base_s=0.0)
        p = prop.propose(b"png", make_metrics(), make_constraints())
        assert len(p.ap_moves) == 1
        assert prop.last_path == "text"
        # first three calls were multimodal (with image), fourth the text fallback
        for call in transport.calls[:3]:
            assert call["body"]["model"] == DEFAULT_MULTIMODAL_MODEL
            assert "images" in call["body"]
        assert transport.calls[3]["body"]["model"] == DEFAULT_TEXT_MODEL
        assert "images" not in transport.calls[3]["body"]

    def test_text_only_proposer_never_sends_png(self, metrics, constraints):
        # spec §15: gemma4:26b never receives a PNG — even if one is passed in.
        transport = FakeTransport([ollama_body(json.dumps(GOOD_PAYLOAD))])
        prop = TextOnlyProposer(transport=transport, sleep=SleepRecorder())
        p = prop.propose(b"\x89PNG definitely", metrics, constraints)
        assert len(p.ap_moves) == 1
        body = transport.calls[0]["body"]
        assert body["model"] == DEFAULT_TEXT_MODEL
        assert "images" not in body

    def test_over_cap_multimodal_raises_not_falls_back(self):
        over = ollama_body(json.dumps(dict(GOOD_PAYLOAD, ap_moves=[["ap-1", 1.0, 1.0]] * 4)))
        transport = FakeTransport([over])
        prop = OllamaProposer(transport=transport, sleep=SleepRecorder())
        with pytest.raises(ProposalError, match="cap"):
            prop.propose(b"png", make_metrics(), make_constraints())
        assert len(transport.calls) == 1  # no text fallback attempted

    def test_prompt_contains_metrics_and_locked_ids(self):
        transport = FakeTransport([ollama_body(json.dumps(GOOD_PAYLOAD))])
        prop = TextOnlyProposer(transport=transport, sleep=SleepRecorder())
        prop.propose(None, make_metrics(), make_constraints())
        prompt = transport.calls[0]["body"]["prompt"]
        assert "ap-locked-1" in prompt          # channel_source passthrough
        assert "82.5" in prompt                  # coverage_pct in prompt
        assert "at most 3" in prompt              # caps stated to the model
        assert "format" not in prompt  # sanity: prompt is text, not the envelope


# ------------------------------------------------------------------ factory


class TestGetProposer:
    def test_multimodal_model_selected(self):
        cfg = {"vlm": {"multimodal_model": DEFAULT_MULTIMODAL_MODEL,
                       "text_model": DEFAULT_TEXT_MODEL,
                       "endpoint": DEFAULT_ENDPOINT, "timeout_s": 42}}
        prop = get_proposer(cfg, transport=FakeTransport([]), sleep=SleepRecorder())
        assert isinstance(prop, OllamaProposer)
        assert prop.multimodal_model == DEFAULT_MULTIMODAL_MODEL
        assert prop.text_model == DEFAULT_TEXT_MODEL
        assert prop.timeout_s == 42.0

    def test_no_multimodal_model_gives_text_only(self):
        cfg = {"vlm": {"text_model": "gemma4:26b"}}
        prop = get_proposer(cfg, transport=FakeTransport([]), sleep=SleepRecorder())
        assert isinstance(prop, TextOnlyProposer)
        assert prop.model == "gemma4:26b"

    def test_empty_config_uses_defaults(self):
        prop = get_proposer({}, transport=FakeTransport([]), sleep=SleepRecorder())
        assert isinstance(prop, TextOnlyProposer)
        assert prop.model == DEFAULT_TEXT_MODEL
        assert prop.url == DEFAULT_ENDPOINT + "/api/generate"
        assert prop.timeout_s == DEFAULT_TIMEOUT_S

    def test_none_config_uses_defaults(self):
        prop = get_proposer(None, transport=FakeTransport([]), sleep=SleepRecorder())
        assert isinstance(prop, TextOnlyProposer)

    def test_factory_proposer_works_end_to_end(self):
        cfg = {"vlm": {"multimodal_model": "qwen4:test", "text_model": "gemma4:test"}}
        transport = FakeTransport([ollama_body(json.dumps(GOOD_PAYLOAD))])
        prop = get_proposer(cfg, transport=transport, sleep=SleepRecorder())
        p = prop.propose(b"png", make_metrics(), make_constraints())
        assert p.raw == GOOD_PAYLOAD
        assert transport.calls[0]["body"]["model"] == "qwen4:test"


# ------------------------------------------------------------------ load_config


class TestLoadConfig:
    def test_loads_pinned_schema(self, tmp_path):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            "vlm:\n"
            "  endpoint: 'http://localhost:11434'\n"
            "  multimodal_model: 'qwen4:35b-a3b-q4_K_M'\n"
            "  text_model: 'gemma4:26b'\n"
            "  timeout_s: 120\n"
            "grid:\n  feet_per_cell: 1.0\n"
            "metrics:\n  min_rssi_dbm: -67.0\n"
            "optimizer:\n  min_delta_pct: 0.5\n  max_iterations: 20\n"
            "  convergence_delta_pct: 0.1\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_file)
        assert cfg["vlm"]["endpoint"] == "http://localhost:11434"
        assert cfg["vlm"]["multimodal_model"] == "qwen4:35b-a3b-q4_K_M"
        assert cfg["vlm"]["text_model"] == "gemma4:26b"
        assert cfg["vlm"]["timeout_s"] == 120
        assert cfg["grid"]["feet_per_cell"] == 1.0
        assert cfg["metrics"]["min_rssi_dbm"] == -67.0
        assert cfg["optimizer"] == {
            "min_delta_pct": 0.5, "max_iterations": 20, "convergence_delta_pct": 0.1,
        }

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nope.yaml")

    def test_empty_file_returns_empty_dict(self, tmp_path):
        f = tmp_path / "empty.yaml"
        f.write_text("", encoding="utf-8")
        assert load_config(f) == {}

    def test_repo_config_yaml_matches_pinned_defaults(self):
        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        cfg = load_config(repo_root / "config.yaml")
        assert cfg["vlm"] == {
            "endpoint": "http://localhost:11434",
            "multimodal_model": "qwen4:35b-a3b-q4_K_M",
            "text_model": "gemma4:26b",
            "timeout_s": 120,
        }
        assert cfg["grid"]["feet_per_cell"] == 1.0
        assert cfg["metrics"]["min_rssi_dbm"] == -67.0
        assert cfg["optimizer"] == {
            "min_delta_pct": 0.5, "max_iterations": 20, "convergence_delta_pct": 0.1,
        }
