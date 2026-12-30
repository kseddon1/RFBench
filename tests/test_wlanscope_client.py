# SPDX-License-Identifier: MIT
"""wlanscope client + puller tests — hermetic (fake node), no network, no Qt."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

from rfbengine.survey import load_survey
from rfbui.wlanscope_client import (
    BssReading,
    FreshReadingAccumulator,
    WlanscopeClient,
    WlanscopeError,
    collect_window,
    node_url,
    token_from_env,
)

ROOT = Path(__file__).resolve().parent.parent


class FakeNode:
    """Serves /health and /state; each /state poll advances frame counters."""

    def __init__(self, token="s3cret", script=None):
        self.token = token
        self.polls = 0
        self.seen_headers = []
        # bssid -> list of (rssi, frames_advanced) per poll
        self.script = script or {
            "AA:AA:AA:AA:AA:01": [(-60, 3), (-62, 2), (-62, 0), (-70, 1)],
            "aa:aa:aa:aa:aa:02": [(-80, 1), (-81, 1), (-79, 1), (-80, 1)],
        }
        self.counts = {b: 100 for b in self.script}

    def __call__(self, url, headers, timeout):
        self.seen_headers.append(dict(headers))
        if self.token and headers.get("Authorization") != f"Bearer {self.token}":
            raise WlanscopeError(f"{url}: unauthorized (check the token env var)")
        if url.endswith("/health"):
            return {"status": "ok", "sensor": "wifianalyzer2"}
        if url.endswith("/state"):
            aps = []
            for b, steps in self.script.items():
                rssi, adv = steps[min(self.polls, len(steps) - 1)]
                self.counts[b] += adv
                aps.append({"bssid": b, "ssid": "Socrates", "band": "5g",
                            "channel": 36, "rssi": rssi, "rssi_avg": -1.0,
                            "samples": self.counts[b], "age": 0.5 if adv else 9.0})
            self.polls += 1
            return {"sensor": "wifianalyzer2", "aps": aps}
        raise WlanscopeError(f"{url}: HTTP 404")


def _instant():
    t = [0.0]
    return (lambda s: t.__setitem__(0, t[0] + s)), (lambda: t[0])


def test_node_url_defaults():
    assert node_url("192.168.254.100") == "http://192.168.254.100:8088"
    assert node_url("http://h:9000/") == "http://h:9000"


def test_fresh_readings_median_and_frames():
    node = FakeNode()
    c = WlanscopeClient("n", "s3cret", fetch=node)
    sleep, clock = _instant()
    res = {r.bssid: r for r in collect_window(c.readings, 8.0, 2.0, sleep=sleep, clock=clock)}
    a = res["aa:aa:aa:aa:aa:01"]
    # Poll 3 repeated -62 with no new frames: stale, ignored -> [-60, -62, -70].
    assert a.n_readings == 3 and a.rssi_dbm == -62.0
    assert a.band == "5" and a.channel == 36
    # Frames before the first poll are outside the window: 1 + 2 + 0 + 1.
    assert a.n_frames == 1 + 2 + 0 + 1
    assert res["aa:aa:aa:aa:aa:02"].rssi_dbm == pytest.approx(-80.0)
    assert node.polls == 4


def test_first_poll_stale_value_not_counted():
    acc = FreshReadingAccumulator(max_age_s=2.0)
    acc.add([BssReading("b", "", "5", 36, -50.0, 10, age_s=30.0)])
    assert acc.results() == []
    acc.add([BssReading("b", "", "5", 36, -55.0, 11, age_s=0.1)])
    assert acc.results()[0].rssi_dbm == -55.0


def test_token_sent_as_bearer_never_exposed():
    node = FakeNode()
    c = WlanscopeClient("n", "s3cret", fetch=node)
    c.readings()
    assert node.seen_headers[-1]["Authorization"] == "Bearer s3cret"
    assert "s3cret" not in repr(c)
    bad = WlanscopeClient("n", "wrong", fetch=node)
    with pytest.raises(WlanscopeError) as ei:
        bad.readings()
    assert "s3cret" not in str(ei.value) and "wrong" not in str(ei.value)


def test_token_from_env(monkeypatch):
    monkeypatch.setenv("WS_TOK", "abc")
    assert token_from_env("WS_TOK") == "abc"
    assert token_from_env(None) is None
    monkeypatch.delenv("WS_TOK")
    with pytest.raises(WlanscopeError):
        token_from_env("WS_TOK")


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "pull_wlanscope_survey", ROOT / "tools" / "pull_wlanscope_survey.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_puller_writes_survey_and_appends(tmp_path, monkeypatch):
    tool = _load_tool()
    monkeypatch.setenv("WS_TOK", "s3cret")
    ap_map = tmp_path / "map.json"
    ap_map.write_text(json.dumps({"AA:AA:AA:AA:AA:01": "ap-lobby"}))
    out = tmp_path / "f.survey.json"
    sleep, clock = _instant()
    argv = ["--node", "192.168.254.101", "--token-env", "WS_TOK", "--out", str(out),
            "--floor-id", "floor_1", "--x", "12", "--y", "8", "--band", "5",
            "--ap-map", str(ap_map), "--window", "8", "--interval", "2"]
    buf = io.StringIO()
    rc = tool.run(argv, fetch=FakeNode(), sleep=sleep, clock=clock, now=lambda: 1.0,
                  out=buf, err=buf)
    assert rc == 0, buf.getvalue()
    sf = load_survey(out)
    assert sf.floor_id == "floor_1"
    assert sf.sensors[0].sensor_id == "wifianalyzer2"
    assert (sf.sensors[0].x_ft, sf.sensors[0].y_ft) == (12.0, 8.0)
    assert len(sf.samples) == 2
    assert {s.source for s in sf.samples} == {"wlanscope:wifianalyzer2"}
    assert sf.target_map() == {"aa:aa:aa:aa:aa:01": "ap-lobby"}
    assert any(t.bssid == "aa:aa:aa:aa:aa:02" and t.ap_id is None for t in sf.targets)
    assert "s3cret" not in out.read_text() and "s3cret" not in buf.getvalue()
    # Second run appends; registered position reused without --x/--y.
    i = argv.index("--x")
    argv2 = argv[:i] + argv[i + 4:]  # drop --x 12 --y 8
    rc = tool.run(argv2, fetch=FakeNode(), sleep=sleep, clock=clock, now=lambda: 2.0,
                  out=buf, err=buf)
    assert rc == 0 and len(load_survey(out).samples) == 4


def test_puller_unreachable_exit_3(tmp_path):
    tool = _load_tool()

    def dead(url, headers, timeout):
        raise WlanscopeError(f"{url}: unreachable (refused)")

    buf = io.StringIO()
    rc = tool.run(["--node", "x", "--out", str(tmp_path / "s.json"), "--x", "1", "--y", "1"],
                  fetch=dead, out=buf, err=buf)
    assert rc == 3 and "unreachable" in buf.getvalue()


def test_client_module_is_qt_free():
    src = (ROOT / "rfbui" / "wlanscope_client.py").read_text()
    assert "PyQt6" not in src
