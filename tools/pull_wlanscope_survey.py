#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pull one collection window from a wlanscope node into an RFBench survey file.

stdlib only (goal v1.7.1 §5, R1/R2). wlanscope stays a black box: read-only
``GET /health`` + ``GET /state``. One sample per heard BSS is appended at the
sensor's registered position (median of fresh readings over the window).

Examples::

    export WLANSCOPE_TOKEN_100=...            # never pass tokens on argv
    .venv_rfb/bin/python tools/pull_wlanscope_survey.py \\
        --node 192.168.254.100 --token-env WLANSCOPE_TOKEN_100 \\
        --out ~/surveys/floor_1.survey.json --floor-id floor_1 \\
        --x 12 --y 8 --band 2.4 --window 300 --interval 2 \\
        --ap-map ap_map.json

``--ap-map`` is ``{"aa:bb:cc:dd:ee:ff": "ap-lobby", ...}``; mappings are
merged into the survey's ``targets``. The sensor registry entry
(``sensor_id`` from ``/health``) is created/updated with ``--x/--y/--band``;
if they are omitted the position already registered in the survey is used.

Exit codes: 0 ok, 2 bad arguments/survey, 3 node unreachable/unauthorized.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rfbengine.floor import VALID_BANDS  # noqa: E402
from rfbengine.survey import (  # noqa: E402
    Sensor,
    SurveyError,
    SurveyFile,
    load_survey,
    normalize_bssid,
    save_survey,
)
from rfbui.wlanscope_client import (  # noqa: E402
    WlanscopeClient,
    WlanscopeError,
    collect_window,
    results_to_samples,
    token_from_env,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--node", required=True, help="host[:port] (default port 8088)")
    p.add_argument("--token-env", help="env var holding the node's API bearer token")
    p.add_argument("--out", required=True, help="survey JSON to create or append to")
    p.add_argument("--floor-id", default="", help="floor_id for a NEW survey file")
    p.add_argument("--sensor-id", help="override the sensor id reported by /health")
    p.add_argument("--x", type=float, help="sensor x (ft, floor-plan origin top-left)")
    p.add_argument("--y", type=float, help="sensor y (ft, +y down)")
    p.add_argument("--band", choices=VALID_BANDS, help="keep only this band")
    p.add_argument("--ap-map", help="JSON file {bssid: ap_id} merged into targets")
    p.add_argument("--window", type=float, default=300.0, help="seconds (default 300)")
    p.add_argument("--interval", type=float, default=2.0, help="poll period s (default 2)")
    return p


def run(argv=None, *, fetch=None, sleep=time.sleep, clock=time.monotonic,
        now=time.time, out=sys.stdout, err=sys.stderr) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out).expanduser()
    try:
        sf = load_survey(out_path) if out_path.exists() else SurveyFile(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            floor_id=args.floor_id)
        ap_map = {}
        if args.ap_map:
            ap_map = json.loads(Path(args.ap_map).expanduser().read_text("utf-8"))
            if not isinstance(ap_map, dict):
                raise SurveyError("--ap-map must be a JSON object {bssid: ap_id}")
    except (SurveyError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=err)
        return 2

    try:
        client = WlanscopeClient(args.node, token_from_env(args.token_env), fetch=fetch)
        sensor_id = args.sensor_id or client.sensor_id() or args.node
    except WlanscopeError as exc:
        print(f"error: {exc}", file=err)
        return 3

    sensor = sf.sensor(sensor_id)
    if sensor is None:
        sensor = Sensor(sensor_id=sensor_id, host=args.node, role="fixed")
        sf.sensors.append(sensor)
    if args.x is not None:
        sensor.x_ft = args.x
    if args.y is not None:
        sensor.y_ft = args.y
    if args.band:
        sensor.band = args.band
    if sensor.x_ft is None or sensor.y_ft is None:
        print(f"error: sensor {sensor_id!r} has no position; pass --x/--y", file=err)
        return 2

    print(f"collecting from {client.base_url} ({sensor_id}) for {args.window:g}s ...",
          file=out)
    try:
        results = collect_window(client.readings, args.window, args.interval,
                                 sleep=sleep, clock=clock)
    except WlanscopeError as exc:
        print(f"error: {exc}", file=err)
        return 3

    samples = results_to_samples(results, x_ft=sensor.x_ft, y_ft=sensor.y_ft,
                                 source=f"wlanscope:{sensor_id}", t=now(),
                                 band_filter=args.band or sensor.band)
    sf.samples.extend(samples)
    for bssid, ap_id in ap_map.items():
        sf.set_target(normalize_bssid(bssid), str(ap_id) if ap_id else None)
    ssids = {r.bssid: r.ssid for r in results}
    known = {normalize_bssid(t.bssid) for t in sf.targets}
    for s in samples:  # record every heard BSS so the panel can map it later
        if s.bssid not in known:
            sf.set_target(s.bssid, None, ssid=ssids.get(s.bssid, ""))
            known.add(s.bssid)
    try:
        save_survey(sf, out_path)
    except (SurveyError, OSError) as exc:
        print(f"error: {exc}", file=err)
        return 2
    mapped = sf.target_map()
    n_mapped = sum(1 for s in samples if s.bssid in mapped)
    print(f"wrote {len(samples)} sample(s) ({n_mapped} from mapped APs) -> {out_path}",
          file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
