# SPDX-License-Identifier: MIT
"""RFBench M1 wave 1 — channel authority.

Static 802.11 channel catalog (2.4 / 5 / 6 GHz) plus the CCI overlap math.
Pure stdlib; no Qt/Ollama imports (hard rule). Channel constants are protocol
data loaded from ``data/channels.json``; that file's provenance block records
the vendor sources used to verify the channel->center-frequency mappings.

Verified center-frequency formulas (see data/channels.json provenance):

* 2.4 GHz: channels 1-13, center = 2407 + 5*n MHz (ch 1 = 2412 ... ch 13 =
  2472); channel 14 = 2484 MHz (Japan, 802.11b-only special case).
* 5 GHz: center = 5000 + 5*n MHz. UNII-1 36/40/44/48, UNII-2/2A DFS
  52-64, UNII-2E DFS 100-144 (step 4), UNII-3 149-165 (step 4).
* 6 GHz: the 20 MHz plan is 59 channels numbered 1, 5, 9, ..., 233 with
  center = 5950 + 5*n MHz (ch 1 = 5955 ... ch 233 = 7115 MHz).

Overlap formula (pinned; each property is tested in tests/test_channels.py)
--------------------------------------------------------------------------
A ``(channel, width)`` pair occupies the spectrum interval
``[center - width/2, center + width/2]`` where ``center`` comes from the
catalog. Then::

    overlap_fraction(a, b) = max(0, min(hi_a, hi_b) - max(lo_a, lo_b))
                             / min(width_a, width_b)

Properties (each has a test):

* symmetry: ``fraction(a, b) == fraction(b, a)`` exactly (float-identical);
* same channel + same width -> 1.0;
* same channel, different widths -> 1.0 (the narrower channel is fully
  contained; spec §8 semantics: "same channel = full");
* disjoint spectra -> 0.0;
* for a fixed channel pair, non-decreasing as either width grows over the
  catalog width set {20, 40, 80, 160}.

Channel identifiers
-------------------
``is_valid`` / ``overlap_fraction`` / ``resolve`` accept a channel number as
``int``, numeric ``str`` (e.g. ``"36"``), band-qualified ``str``
``"band:channel"`` (e.g. ``"6:5"``), or a ``(band, channel)`` tuple. Plain
channel numbers are ambiguous when the same number exists in more than one
band (1 in both 2.4 GHz and 6 GHz; 149-165 in both 5 GHz and 6 GHz); such
lookups raise ``ValueError`` instead of guessing. Band-qualified identifiers
always resolve exactly. Cross-band pairs always yield 0.0 overlap because the
2.4 / 5 / 6 GHz spectra are disjoint.

Width validity is band-level (the band's allowed width list), NOT per-channel
spectral containment: e.g. ``is_valid("6", 1, 160)`` is True even though a
160 MHz channel centered on 6 GHz ch 1 would extend below the band edge.
Enforcing regulatory containment is an explicit non-goal (spec §2).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

__all__ = [
    "BANDS",
    "ChannelCatalog",
    "ChannelInfo",
    "default_channels_path",
    "load_default_catalog",
]

#: Canonical band keys (spec §4 AP record band enum).
BANDS: tuple[str, ...] = ("2.4", "5", "6")

#: Anything accepted as a channel identifier by resolve/is_valid/overlap_fraction.
ChannelId = Union[int, str, tuple]


@dataclass(frozen=True)
class ChannelInfo:
    """One valid ``(band, channel, width_mhz)`` combination from the catalog.

    ``channels_for_band`` returns the flattened width-aware table: one row per
    valid combination, sorted by ``(channel, width_mhz)``. ``dfs`` reflects US
    FCC rules; ``notes`` is the per-channel note from data/channels.json.
    """

    channel: int
    band: str
    width_mhz: int
    dfs: bool
    notes: str


def default_channels_path() -> Path:
    """Absolute path of the built-in catalog ``data/channels.json``."""
    return Path(__file__).resolve().parent.parent / "data" / "channels.json"


class ChannelCatalog:
    """Static channel catalog + CCI overlap math (see module docstring)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._raw: dict[str, Any] = data
        self._centers: dict[str, dict[int, float]] = {}
        self._dfs: dict[str, dict[int, bool]] = {}
        self._notes: dict[str, dict[int, str]] = {}
        self._widths: dict[str, list[int]] = {}
        self._rows: dict[str, list[ChannelInfo]] = {}
        self._number_bands: dict[int, list[str]] = {}
        self._parse(data)

    # ------------------------------------------------------------------ load

    @staticmethod
    def load(path: Union[str, Path]) -> "ChannelCatalog":
        """Load and validate the catalog JSON at *path*."""
        p = Path(path)
        try:
            with p.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except OSError as exc:
            raise ValueError(f"cannot read channel catalog {p}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"channel catalog {p} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("channel catalog root must be a JSON object")
        return ChannelCatalog(data)

    # -------------------------------------------------------------- internals

    def _parse(self, data: dict[str, Any]) -> None:
        bands = data.get("bands")
        if not isinstance(bands, dict) or not bands:
            raise ValueError("channels catalog: 'bands' object missing or empty")
        for raw_band, bdata in bands.items():
            band = str(raw_band).strip()
            if not isinstance(bdata, dict):
                raise ValueError(f"band {band!r}: entry must be a JSON object")
            widths = self._parse_widths(band, bdata.get("widths_mhz"))
            centers, dfs_map, notes_map = self._parse_channels(band, bdata.get("channels"))
            self._widths[band] = widths
            self._centers[band] = centers
            self._dfs[band] = dfs_map
            self._notes[band] = notes_map
            self._rows[band] = [
                ChannelInfo(channel=c, band=band, width_mhz=w,
                            dfs=dfs_map[c], notes=notes_map[c])
                for c in sorted(centers)
                for w in widths
            ]
        # Ambiguity index, canonical band order first for stable messages.
        ordered = [b for b in BANDS if b in self._centers]
        ordered += sorted(b for b in self._centers if b not in BANDS)
        for band in ordered:
            for channel in self._centers[band]:
                self._number_bands.setdefault(channel, []).append(band)

    @staticmethod
    def _parse_widths(band: str, widths: Any) -> list[int]:
        if not isinstance(widths, list) or not widths:
            raise ValueError(f"band {band!r}: 'widths_mhz' must be a non-empty list")
        parsed: list[int] = []
        for w in widths:
            wf = ChannelCatalog._norm_width(w)
            if not float(wf).is_integer():
                raise ValueError(f"band {band!r}: width {w!r} must be integral MHz")
            parsed.append(int(wf))
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"band {band!r}: duplicate widths in 'widths_mhz'")
        return sorted(parsed)

    @staticmethod
    def _parse_channels(band: str, entries: Any) -> tuple[dict[int, float], dict[int, bool], dict[int, str]]:
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"band {band!r}: 'channels' must be a non-empty list")
        centers: dict[int, float] = {}
        dfs_map: dict[int, bool] = {}
        notes_map: dict[int, str] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"band {band!r}: channel entry must be a JSON object")
            channel = ChannelCatalog._norm_channel(entry.get("channel"))
            center = entry.get("center_mhz")
            if isinstance(center, bool) or not isinstance(center, (int, float)):
                raise ValueError(f"band {band!r} channel {channel}: 'center_mhz' must be a number")
            dfs = entry.get("dfs", False)
            if not isinstance(dfs, bool):
                raise ValueError(f"band {band!r} channel {channel}: 'dfs' must be a boolean")
            notes = entry.get("notes", "")
            if not isinstance(notes, str):
                raise ValueError(f"band {band!r} channel {channel}: 'notes' must be a string")
            if channel in centers:
                raise ValueError(f"band {band!r}: duplicate channel {channel}")
            centers[channel] = float(center)
            dfs_map[channel] = dfs
            notes_map[channel] = notes
        return centers, dfs_map, notes_map

    @staticmethod
    def _norm_channel(channel: Any) -> int:
        """Coerce a channel identifier to its integer channel number."""
        if isinstance(channel, bool):
            raise ValueError(f"invalid channel number {channel!r}")
        if isinstance(channel, int):
            return channel
        if isinstance(channel, str):
            try:
                return int(channel.strip())
            except ValueError:
                raise ValueError(f"invalid channel number {channel!r}") from None
        raise ValueError(f"invalid channel number {channel!r}")

    @staticmethod
    def _norm_width(width: Any) -> float:
        """Coerce a width (MHz) to a positive finite float."""
        if isinstance(width, bool):
            raise ValueError(f"invalid channel width {width!r}")
        try:
            w = float(width)
        except (TypeError, ValueError):
            raise ValueError(f"invalid channel width {width!r}") from None
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"invalid channel width {width!r}")
        return w

    def _require_band(self, band: Any) -> str:
        b = str(band).strip()
        if b not in self._widths:
            raise ValueError(f"unknown band {band!r}; expected one of {sorted(self._widths)}")
        return b

    # ------------------------------------------------------------------ public

    @property
    def bands(self) -> list[str]:
        """Band keys present in the catalog (file order)."""
        return list(self._widths)

    def channel_numbers(self, band: str) -> list[int]:
        """Sorted valid channel numbers for *band*."""
        b = self._require_band(band)
        return sorted(self._centers[b])

    def widths_for_band(self, band: str) -> list[int]:
        """Sorted allowed widths (MHz) for *band*."""
        b = self._require_band(band)
        return list(self._widths[b])

    def channels_for_band(self, band: str) -> list[ChannelInfo]:
        """Flattened width-aware table: one ChannelInfo per valid
        ``(channel, width)`` combination, sorted by ``(channel, width)``."""
        b = self._require_band(band)
        return list(self._rows[b])

    def center_mhz(self, band: str, channel: Any) -> float:
        """Center frequency (MHz) of a band-qualified channel."""
        b = self._require_band(band)
        c = self._norm_channel(channel)
        try:
            return self._centers[b][c]
        except KeyError:
            raise ValueError(f"band {b!r} has no channel {c}") from None

    def is_dfs(self, band: str, channel: Any) -> bool:
        """DFS flag (US FCC rules) for a band-qualified channel."""
        b = self._require_band(band)
        c = self._norm_channel(channel)
        try:
            return self._dfs[b][c]
        except KeyError:
            raise ValueError(f"band {b!r} has no channel {c}") from None

    def is_valid(self, band: Any, channel: Any, width_mhz: Any) -> bool:
        """True iff ``(band, channel, width)`` is a catalog-valid combination.

        Never raises: unknown bands, malformed channels, and disallowed widths
        all return False. Width validity is band-level (see module docstring).
        """
        try:
            b = str(band).strip()
            c = self._norm_channel(channel)
            w = self._norm_width(width_mhz)
        except ValueError:
            return False
        return (b in self._widths
                and c in self._centers.get(b, {})
                and w in self._widths[b])

    def resolve(self, channel_id: ChannelId) -> tuple[str, float]:
        """Resolve a channel identifier to ``(band, center_mhz)``.

        Accepts ``(band, channel)`` tuples, ``"band:channel"`` strings, plain
        ``int``/numeric-``str`` channel numbers (ValueError when the number is
        ambiguous across bands or unknown).
        """
        if isinstance(channel_id, (tuple, list)):
            if len(channel_id) != 2:
                raise ValueError(f"band-qualified channel id must be a 2-tuple, got {channel_id!r}")
            band, channel = channel_id
            b = self._require_band(band)
            return b, self._lookup_center(b, channel)
        if isinstance(channel_id, str):
            s = channel_id.strip()
            if ":" in s:
                band_part, _, chan_part = s.partition(":")
                b = self._require_band(band_part)
                return b, self._lookup_center(b, chan_part)
            return self._resolve_plain(s)
        if isinstance(channel_id, int) and not isinstance(channel_id, bool):
            return self._resolve_plain(channel_id)
        raise ValueError(f"unsupported channel identifier {channel_id!r}")

    def _lookup_center(self, band: str, channel: Any) -> float:
        b = self._require_band(band)
        c = self._norm_channel(channel)
        try:
            return self._centers[b][c]
        except KeyError:
            raise ValueError(f"band {b!r} has no channel {c}") from None

    def _resolve_plain(self, channel: Any) -> tuple[str, float]:
        c = self._norm_channel(channel)
        bands = self._number_bands.get(c)
        if not bands:
            raise ValueError(f"channel number {c} is not in the catalog")
        if len(bands) > 1:
            raise ValueError(
                f"channel number {c} is ambiguous across bands {bands}; "
                "use band-qualified 'band:channel' or a (band, channel) tuple"
            )
        b = bands[0]
        return b, self._centers[b][c]

    def overlap_fraction(self, ch_a: ChannelId, width_a: Any,
                         ch_b: ChannelId, width_b: Any) -> float:
        """CCI contention fraction in [0, 1]; formula in the module docstring.

        ``fraction(a, b) == fraction(b, a)`` holds exactly (the expression is
        symmetric in its operands). Same channel + same width -> 1.0; disjoint
        spectra -> 0.0. Widths are not validated against the catalog here (use
        :meth:`is_valid` for that); they only need to be positive numbers.
        """
        _, c_a = self.resolve(ch_a)
        _, c_b = self.resolve(ch_b)
        w_a = self._norm_width(width_a)
        w_b = self._norm_width(width_b)
        lo = max(c_a - w_a / 2.0, c_b - w_b / 2.0)
        hi = min(c_a + w_a / 2.0, c_b + w_b / 2.0)
        overlap = hi - lo
        if overlap <= 0.0:
            return 0.0
        return overlap / min(w_a, w_b)


def load_default_catalog() -> ChannelCatalog:
    """Load the built-in ``data/channels.json`` catalog."""
    return ChannelCatalog.load(default_channels_path())
