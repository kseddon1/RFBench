# SPDX-License-Identifier: MIT
"""stdlib client for wlanscope's read-only HTTP API (goal v1.7.1 R1/R2/R15).

Qt-free and importable headless; shared by ``rfbui/survey_panel.py`` and
``tools/pull_wlanscope_survey.py``. wlanscope stays a black box: only
``GET /health``, ``GET /state`` (brief) and ``GET /bss/<bssid>`` are used.

wlanscope facts this module depends on (checked against wlanscope/api.py and
wlanscope/model.py, 2026-12-30):

* ``/state`` -> ``{"sensor": id, "aps": [{"bssid", "ssid", "band", "channel",
  "rssi", "rssi_avg", "samples", "age", ...}]}``; ``/bss/<bssid>`` -> one such
  dict. Band labels are ``"2g"/"5g"/"6g"``.
* ``rssi`` is the LAST frame's RSSI; ``rssi_avg`` is an EMA (alpha 0.2) — NOT
  a window mean. ``samples`` is a cumulative frame counter.
* Auth: ``Authorization: Bearer <token>`` when the node sets ``api_token``.

Collection therefore polls ``rssi`` and keeps a reading only when
``samples`` advanced since the previous poll (a stale poll repeats the same
last value); the window result is the MEDIAN of fresh readings and
``n_frames`` = Δ``samples``.

Tokens are read from an environment variable named by the caller and are
never logged, returned, or included in error messages.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from rfbengine.survey import Sample, normalize_bssid

__all__ = [
    "BAND_MAP",
    "DEFAULT_PORT",
    "WlanscopeError",
    "BssReading",
    "WindowResult",
    "WlanscopeClient",
    "FreshReadingAccumulator",
    "node_url",
    "token_from_env",
    "collect_window",
    "collect_windows",
    "dwell_reading",
    "results_to_samples",
]

BAND_MAP: dict[str, str] = {"2g": "2.4", "5g": "5", "6g": "6"}
DEFAULT_PORT = 8088

#: ``fetch(url, headers, timeout) -> parsed JSON``; injectable for tests.
Fetch = Callable[[str, dict, float], Any]


class WlanscopeError(RuntimeError):
    """Node unreachable / unauthorized / malformed reply (token-free message)."""


def node_url(host: str) -> str:
    """``host[:port]`` or a URL -> ``http://host:port`` (default port 8088)."""
    h = host.strip().rstrip("/")
    if not h:
        raise WlanscopeError("empty node address")
    if "://" not in h:
        h = "http://" + h
    scheme, _, rest = h.partition("://")
    if ":" not in rest.split("/")[0]:
        rest = rest.split("/")[0] + f":{DEFAULT_PORT}"
    return f"{scheme}://{rest.split('/')[0]}"


def token_from_env(var: Optional[str]) -> Optional[str]:
    """Token from the named env var (``None``/empty name -> no auth)."""
    if not var:
        return None
    val = os.environ.get(var)
    if val is None:
        raise WlanscopeError(f"environment variable {var!r} is not set")
    return val


def _urllib_fetch(url: str, headers: dict, timeout: float) -> Any:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise WlanscopeError(f"{url}: unauthorized (check the token env var)") from None
        raise WlanscopeError(f"{url}: HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise WlanscopeError(f"{url}: unreachable ({reason})") from None
    except ValueError:
        raise WlanscopeError(f"{url}: reply is not JSON") from None


@dataclass(frozen=True)
class BssReading:
    bssid: str
    ssid: str
    band: Optional[str]  # RFBench band key, None if unknown
    channel: Optional[int]
    rssi_dbm: Optional[float]
    samples: int
    age_s: float


def _reading(d: dict) -> Optional[BssReading]:
    if not isinstance(d, dict) or not d.get("bssid"):
        return None
    rssi = d.get("rssi")
    ch = d.get("channel")
    try:
        return BssReading(
            bssid=normalize_bssid(d["bssid"]), ssid=str(d.get("ssid") or ""),
            band=BAND_MAP.get(str(d.get("band") or "")),
            channel=int(ch) if isinstance(ch, (int, float)) else None,
            rssi_dbm=float(rssi) if isinstance(rssi, (int, float)) else None,
            samples=int(d.get("samples") or 0),
            age_s=float(d.get("age") or 0.0),
        )
    except (TypeError, ValueError):
        return None


class WlanscopeClient:
    """One wlanscope node."""

    def __init__(self, host: str, token: Optional[str] = None, *,
                 fetch: Optional[Fetch] = None, timeout_s: float = 5.0) -> None:
        self.base_url = node_url(host)
        self._token = token
        self._fetch = fetch or _urllib_fetch
        self._timeout = float(timeout_s)

    def __repr__(self) -> str:  # never show the token
        return f"WlanscopeClient({self.base_url!r})"

    def _get(self, path: str) -> Any:
        headers = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return self._fetch(self.base_url + path, headers, self._timeout)

    def health(self) -> dict:
        d = self._get("/health")
        if not isinstance(d, dict):
            raise WlanscopeError(f"{self.base_url}/health: unexpected reply")
        return d

    def sensor_id(self) -> str:
        return str(self.health().get("sensor") or "")

    def readings(self) -> list[BssReading]:
        d = self._get("/state")
        aps = d.get("aps") if isinstance(d, dict) else None
        if not isinstance(aps, list):
            raise WlanscopeError(f"{self.base_url}/state: no 'aps' list")
        return [r for r in (_reading(a) for a in aps) if r is not None]

    def bss_reading(self, bssid: str) -> Optional[BssReading]:
        try:
            return _reading(self._get(f"/bss/{normalize_bssid(bssid)}"))
        except WlanscopeError as exc:
            if "HTTP 404" in str(exc):
                return None  # not heard (yet)
            raise


@dataclass
class WindowResult:
    bssid: str
    ssid: str
    band: Optional[str]
    channel: Optional[int]
    rssi_dbm: float     # median of fresh readings
    n_readings: int
    n_frames: int       # Δ samples over the window


@dataclass
class _Track:
    ssid: str = ""
    band: Optional[str] = None
    channel: Optional[int] = None
    first_samples: Optional[int] = None
    last_samples: Optional[int] = None
    values: list[float] = field(default_factory=list)


class FreshReadingAccumulator:
    """Median of FRESH ``rssi`` readings per BSSID (goal R2).

    A reading is fresh when ``samples`` advanced since the previous poll of
    that BSSID; on the first poll it counts only if ``age_s <= max_age_s``.
    """

    def __init__(self, max_age_s: float = 2.0) -> None:
        self.max_age_s = float(max_age_s)
        self._tracks: dict[str, _Track] = {}

    def add(self, readings: Iterable[BssReading]) -> None:
        for r in readings:
            t = self._tracks.setdefault(r.bssid, _Track())
            t.ssid = r.ssid or t.ssid
            t.band = r.band or t.band
            t.channel = r.channel if r.channel is not None else t.channel
            if t.last_samples is None:
                fresh = r.age_s <= self.max_age_s
                t.first_samples = r.samples - (1 if fresh else 0)
            else:
                fresh = r.samples > t.last_samples
            t.last_samples = r.samples
            if fresh and r.rssi_dbm is not None:
                t.values.append(r.rssi_dbm)

    def results(self) -> list[WindowResult]:
        out = []
        for bssid in sorted(self._tracks):
            t = self._tracks[bssid]
            if not t.values:
                continue
            out.append(WindowResult(
                bssid=bssid, ssid=t.ssid, band=t.band, channel=t.channel,
                rssi_dbm=float(statistics.median(t.values)),
                n_readings=len(t.values),
                n_frames=max(0, (t.last_samples or 0) - (t.first_samples or 0)),
            ))
        return out


def collect_window(poll: Callable[[], list[BssReading]], window_s: float,
                   interval_s: float, *, sleep: Callable[[float], None] = time.sleep,
                   clock: Callable[[], float] = time.monotonic,
                   should_stop: Optional[Callable[[], bool]] = None,
                   on_poll: Optional[Callable[[int], None]] = None) -> list[WindowResult]:
    """Poll ``poll()`` every ``interval_s`` for ``window_s``; per-BSS medians.

    ``sleep``/``clock`` are injectable so tests run instantly. Poll errors
    propagate (caller decides whether a dead node aborts the window).
    """
    acc = FreshReadingAccumulator(max_age_s=max(interval_s, 1.0))
    start = clock()
    n = 0
    while True:
        acc.add(poll())
        n += 1
        if on_poll is not None:
            on_poll(n)
        if should_stop is not None and should_stop():
            break
        if clock() - start + interval_s >= window_s:
            break
        sleep(interval_s)
    return acc.results()


def collect_windows(polls: dict[str, Callable[[], list[BssReading]]], window_s: float,
                    interval_s: float, *, sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic,
                    should_stop: Optional[Callable[[], bool]] = None,
                    on_poll: Optional[Callable[[int], None]] = None,
                    ) -> tuple[dict[str, list[WindowResult]], dict[str, str]]:
    """:func:`collect_window` over several nodes in ONE window (round-robin).

    A node that errors is dropped for the rest of the window and reported in
    the returned ``errors`` map; the others keep collecting.
    """
    accs = {k: FreshReadingAccumulator(max_age_s=max(interval_s, 1.0)) for k in polls}
    errors: dict[str, str] = {}
    start = clock()
    n = 0
    while True:
        for key in sorted(polls):
            if key in errors:
                continue
            try:
                accs[key].add(polls[key]())
            except WlanscopeError as exc:
                errors[key] = str(exc)
        n += 1
        if on_poll is not None:
            on_poll(n)
        if len(errors) == len(polls):
            break
        if should_stop is not None and should_stop():
            break
        if clock() - start + interval_s >= window_s:
            break
        sleep(interval_s)
    return {k: a.results() for k, a in accs.items() if k not in errors}, errors


def dwell_reading(poll: Callable[[], Optional[BssReading]], dwell_s: float,
                  interval_s: float = 0.5, *, sleep: Callable[[float], None] = time.sleep,
                  clock: Callable[[], float] = time.monotonic) -> Optional[WindowResult]:
    """Walk-stamp dwell on one BSS (``GET /bss/<bssid>``); median of fresh
    readings, or ``None`` when nothing fresh was heard."""
    acc = FreshReadingAccumulator(max_age_s=max(interval_s, 1.0))
    start = clock()
    while True:
        r = poll()
        if r is not None:
            acc.add([r])
        if clock() - start + interval_s >= dwell_s:
            break
        sleep(interval_s)
    res = acc.results()
    return res[0] if res else None


def results_to_samples(results: Iterable[WindowResult], *, x_ft: float, y_ft: float,
                       source: str, t: float,
                       band_filter: Optional[str] = None) -> list[Sample]:
    """Window results -> survey samples at the receiver position.

    Readings whose band wlanscope did not report (or outside ``band_filter``)
    are dropped: the survey schema requires ``band``.
    """
    out = []
    for r in results:
        if r.band is None or (band_filter and r.band != band_filter):
            continue
        out.append(Sample(t=float(t), x_ft=float(x_ft), y_ft=float(y_ft),
                          bssid=r.bssid, rssi_dbm=r.rssi_dbm, band=r.band,
                          channel=r.channel, source=source, n_frames=r.n_frames))
    return out
