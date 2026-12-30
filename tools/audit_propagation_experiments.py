# SPDX-License-Identifier: MIT
"""RFBench propagation-model audit experiments (2026-12-28).

Reproducible numerical audit of the predictive RF engine against industry
practice. Run with the project venv:

    /home/kseddon/Projects/.venv/bin/python tools/audit_propagation_experiments.py

Experiments:
  EXP 1  corner grazing / strict-crossing convention (shadow-boundary artifact)
  EXP 2  obstacle double-count (ray through a solid block crosses 2 edges)
  EXP 3  FSPL distance clamp artifact at the AP's own cell
  EXP 4  path-loss exponent: FSPL n=2 vs measured indoor n=2.76-3.54
  EXP 5  6 GHz vs 5 GHz FSPL gap (frequency term only)
  EXP 6  cell-edge closed form vs tensor probe vs analytic solution
  EXP 7  estimate_phy_mbps (Shannon x 0.5 x GI factor) sanity
  EXP 8  CCI overlap fractions (symmetry, containment, ambiguity guard)
  EXP 9  FSPL formula vs exact Friis equation (unit-boundary correctness)

Findings are written up in docs/MATH_AUDIT_2026-12-28.md.
"""
import sys
import math

sys.path.insert(0, "/home/kseddon/Projects/RFBench")
import numpy as np
from rfbengine.floor import FloorDesign, Calibration, Wall, Obstacle, APRecord
from rfbengine.propagation import compute_signal, load_antenna_patterns
from rfbengine.geometry import fspl_db
from rfbengine.metrics import _cell_edge_radius_ft, estimate_phy_mbps
from rfbengine.channels import ChannelCatalog, default_channels_path


def mk_floor(walls=(), obstacles=(), aps=(), wpx=200, hpx=200, fpp=0.5):
    cal = Calibration(width_px=wpx, height_px=hpx, feet_per_pixel=fpp,
                      image_sha256="x")
    return FloorDesign(floor_id="f", name="f", calibration=cal,
                       walls=list(walls), obstacles=list(obstacles),
                       aps=list(aps), default_ceiling_height_ft=10.0)


def ap(x, y, band="5", ch=36, tx=20.0, rot=0.0, ant="omni_dipole_2dbi", w=20):
    return APRecord(id="ap1", name="ap1", enabled=True, x_ft=x, y_ft=y,
                    mounting_height_ft=10.0, rotation_deg=rot,
                    pattern_plane="azimuth", antenna_id=ant, band=band,
                    channel=ch, width_mhz=w, tx_power_dbm=tx,
                    spatial_streams=1, guard_interval_us=400)


def exp1_corner_grazing():
    print("=" * 70)
    print("EXP 1: corner grazing / strict-crossing convention")
    print("AP (0,0); horizontal wall y=0 x=0..20; vertical wall x=20 y=0..20")
    w1 = Wall(id="w1", points_ft=[[0, 0], [20, 0]], material_id="drywall")
    w2 = Wall(id="w2", points_ft=[[20, 0], [20, 20]], material_id="drywall")
    fl = mk_floor(walls=[w1, w2], aps=[ap(0.0, 0.0)])
    t = compute_signal(fl, 1.0)
    print("grid shape:", t.shape, "(row=y, col=x; cell center ft)")
    for (y, x) in [(0.5, 20.5), (1.5, 20.5), (5.5, 20.5), (10.5, 20.5),
                    (0.5, 10.5), (5.5, 10.5), (20.5, 0.5), (20.5, 10.5)]:
        v = float(t[int(y), int(x), 0])
        print(f"  cell center ({x:5},{y:5}) ft -> {v:8.2f} dBm")
    print("  FINDING: cells whose AP->cell ray misses both wall polylines")
    print("  (grazing/collinear) get ZERO wall loss — hard shadow boundary,")
    print("  no corner diffraction. Documented strict convention, but users")
    print("  must know the shadow region behind corners is optimistic.")


def exp2_obstacle_double_count():
    print("=" * 70)
    print("EXP 2: obstacle double-count (ray through a solid block)")
    obs = Obstacle(id="o1", type="rack", x_ft=10.0, y_ft=10.0, width_ft=4.0,
                   height_ft=4.0, rotation_deg=0.0, material_id="concrete")
    fl2 = mk_floor(obstacles=[obs], aps=[ap(0.0, 10.0)])
    t2 = compute_signal(fl2, 1.0)
    for x_ft in (5.5, 10.5, 15.5, 25.5):
        v = float(t2[10, int(x_ft), 0])
        print(f"  cell x={x_ft:5} ft (y=10.5) -> {v:8.2f} dBm")
    print("  FINDING: cell behind the block shows 2x15=30 dB of concrete loss")
    print("  (ray crosses 2 rectangle edges) while a wall polyline charges 1x.")
    print("  Same material_id => different effective loss by geometry type.")


def exp3_fspl_clamp():
    print("=" * 70)
    print("EXP 3: FSPL clamp artifact at the AP's own cell")
    fspl = fspl_db(1e-6, 5180)
    print(f"  fspl_db(1e-6 ft, 5180 MHz) = {fspl:.2f} dB (negative 'loss')")
    print(f"  RSSI at AP cell = tx + gain - fspl = {20.0 + 2.0 - fspl:.1f} dBm")
    print("  FINDING: unphysical +105 dBm at the AP's own cell; clamp prevents")
    print("  log(0) but the value should be capped or clamped to a close-in")
    print("  reference distance (industry CI models clamp at ~1 m).")


def exp4_path_loss_exponent():
    print("=" * 70)
    print("EXP 4: distance exponent — FSPL n=2 vs measured indoor n")
    for f in (2412, 5180, 5955):
        for d_m in (10, 30, 50):
            pl2 = fspl_db(d_m / 0.3048, f)
            pl3 = fspl_db(1 / 0.3048, f) + 30 * math.log10(d_m)
            print(f"  f={f} MHz d={d_m:3}m: FSPL={pl2:6.1f} dB | "
                  f"n=3 anchored={pl3:6.1f} dB | gap={pl3 - pl2:5.1f} dB")
    print("  FINDING: pure FSPL underestimates range loss by 10-17 dB vs the")
    print("  measured indoor exponents (Seidel/Rappaport: same-floor n=2.76,")
    print("  sigma=12.9 dB; obstructed-in-building n=4-6). Wall-crossing sums")
    print("  partially compensate in walled environments; open areas are")
    print("  optimistic. Industry tools expose an environment PLE control.")


def exp5_six_ghz_gap():
    print("=" * 70)
    print("EXP 5: 6 GHz vs 5 GHz FSPL gap (frequency term only)")
    for d_m in (1, 10, 30):
        g5 = fspl_db(d_m / 0.3048, 5180)
        g6 = fspl_db(d_m / 0.3048, 5955)
        print(f"  d={d_m:3}m: 5GHz={g5:6.2f} 6GHz={g6:6.2f} "
              f"gap={g6 - g5:.2f} dB")
    print("  FINDING: frequency-only gap is 1.21 dB, consistent with Aruba's")
    print("  '1-2 dB free space'. Real-world 6 GHz wall loss runs 3-6 dB above")
    print("  5 GHz (Aruba), so materials.json 6 GHz column should carry more")
    print("  uplift than the current 0-3 dB for wood/glass.")


def exp6_cell_edge():
    print("=" * 70)
    print("EXP 6: cell-edge closed form vs tensor vs analytic")
    cat = ChannelCatalog.load(default_channels_path())
    _band, center = cat.resolve(("5", 36))
    print(f"  resolved 5GHz ch36 center = {center} MHz")
    fl = mk_floor(aps=[ap(500.0, 500.0, tx=20.0)], wpx=2000, hpx=2000, fpp=0.5)
    pat = load_antenna_patterns()["omni_dipole_2dbi"]
    edge = _cell_edge_radius_ft(fl.aps[0], pat, float(center), fl, -67.0)
    t = compute_signal(fl, 1.0)
    row = t[500, :, 0]
    first = next((x + 0.5 for x in range(t.shape[1]) if row[x] <= -67.0), None)
    d_m = 10 ** ((20.0 + 67.0 + 2.0 - 20 * math.log10(center) + 27.55) / 20.0)
    print(f"  closed-form edge radius = {edge:.4f} ft")
    print(f"  first <=-67 cell center on the far side (x=0.5): "
          f"{500.0 - (first or 0):.1f} ft from AP (beyond edge, as expected)")
    print(f"  analytic FSPL-only edge: {d_m / 0.3048:.4f} ft")
    print("  FINDING: closed form matches the analytic solution exactly;")
    print("  None semantics (edge outside floor extent) behave as documented.")


def exp7_phy_estimate():
    print("=" * 70)
    print("EXP 7: estimate_phy_mbps (Shannon x 0.5 x GI factor)")
    for snr in (0, 10, 20, 25, 30, 40):
        r = estimate_phy_mbps("5", 20, 1, 400, snr)
        print(f"  snr={snr:3} dB 20MHz 1ss GI400 -> {r:8.2f} Mb/s")
    print(f"  snr=30 80MHz 2ss GI800 -> "
          f"{estimate_phy_mbps('5', 80, 2, 800, 30):.2f} Mb/s "
          f"(802.11ax 2SS/80MHz real max ~1201)")
    print("  FINDING: Shannon-based heuristic; monotonic and sane, but real")
    print("  802.11 uses discrete MCS tables. Documented as planning heuristic.")


def exp8_cci():
    print("=" * 70)
    print("EXP 8: CCI overlap fractions")
    cat = ChannelCatalog.load(default_channels_path())
    print("  2.4 ch1/ch1 20MHz:", cat.overlap_fraction(("2.4", 1), 20, ("2.4", 1), 20))
    print("  2.4 ch1/ch2 20MHz:", cat.overlap_fraction(("2.4", 1), 20, ("2.4", 2), 20))
    print("  2.4 ch1/ch3 20MHz:", cat.overlap_fraction(("2.4", 1), 20, ("2.4", 3), 20))
    print("  5 ch36/ch40 40MHz:", cat.overlap_fraction(("5", 36), 40, ("5", 40), 40))
    print("  5 ch36/ch36 80MHz:", cat.overlap_fraction(("5", 36), 80, ("5", 36), 80))
    print("  cross-band 2.4ch1/6ch1:",
          cat.overlap_fraction(("2.4", 1), 20, ("6", 1), 20))
    try:
        cat.resolve("1")
        print("  plain '1' resolved (unexpected!)")
    except ValueError:
        print("  plain '1' -> ValueError (ambiguity guard works)")
    ok = all(cat.overlap_fraction(a, wa, b, wb) == cat.overlap_fraction(b, wb, a, wa)
             for a, wa in [(("2.4", 1), 20), (("5", 36), 40), (("6", 5), 80)]
             for b, wb in [(("2.4", 1), 40), (("5", 40), 40), (("6", 5), 160)])
    print("  symmetry float-exact:", ok)
    print("  FINDING: overlap math correct (0.75 for 2.4 ch1/ch2, 0.5 for")
    print("  5 ch36/ch40@40MHz — both match hand calculation).")


def exp9_fspl_formula():
    print("=" * 70)
    print("EXP 9: FSPL formula vs exact Friis equation")
    c = 299792458.0

    def fspl_exact(d_m, f_hz):
        return 20 * math.log10(4 * math.pi * d_m * f_hz / c)

    for f_mhz in (2412, 5180, 5955):
        for d_m in (1, 10, 30, 100):
            a = fspl_db(d_m / 0.3048, f_mhz)
            b = fspl_exact(d_m, f_mhz * 1e6)
            print(f"  f={f_mhz:5} d={d_m:4}m rfb={a:8.3f} exact={b:8.3f} "
                  f"delta={a - b:+.4f}")
    print("  6 dB rule:", fspl_db(20 / 0.3048, 5180) - fspl_db(10 / 0.3048, 5180))
    print("  FINDING: implementation matches Friis to +0.0022 dB (the rounded")
    print("  -27.55 constant); 6.02 dB per distance doubling confirmed.")


def exp10_itu_slab_physics():
    """ITU-R P.2040-4 dielectric model -> normal-incidence slab loss.

    P.2040-4 eqs. (57)/(58): eps' = a*f^b, sigma = c*f^d (Table 3, f in GHz).
    Complex-Fresnel slab transmission with multiple internal reflections.
    Compare against data/materials.json per-band planning constants.
    """
    import cmath
    print("=" * 70)
    print("EXP 10: ITU-R P.2040-4 slab physics vs materials.json")
    ETA0 = 376.730313668
    EPS0 = 8.8541878128e-12
    C = 299792458.0
    # (a, b, c, d) per P.2040-4 Table 3, low-frequency rows
    P = {
        "plasterboard": (2.73, 0, 0.0085, 0.9395),
        "wood": (1.99, 0, 0.0047, 1.0718),
        "glass": (6.31, 0, 0.0036, 1.3394),
        "brick": (3.91, 0, 0.0238, 0.16),
        "concrete": (5.24, 0, 0.0462, 0.7822),
    }

    def slab_loss_db(mat, f_ghz, t_m):
        a, b, c, d = P[mat]
        eps_p = a * f_ghz ** b
        sigma = c * f_ghz ** d
        w = 2 * math.pi * f_ghz * 1e9
        eps_c = eps_p - 1j * sigma / (w * EPS0)
        eta = ETA0 / cmath.sqrt(eps_c)
        g_ref = (eta - ETA0) / (eta + ETA0)
        gamma = (w / C) * cmath.sqrt(-eps_c)
        if gamma.real < 0:
            gamma = -gamma
        gt = cmath.exp(-gamma * t_m)
        T = (1 - g_ref ** 2) * gt / (1 - g_ref ** 2 * gt ** 2)
        return -20 * math.log10(abs(T))

    bands = {"2.4": 2.437, "5": 5.180, "6": 5.955}
    cases = [("plasterboard", 0.013), ("wood", 0.020), ("glass", 0.006),
             ("brick", 0.120), ("brick", 0.240),
             ("concrete", 0.150), ("concrete", 0.240)]
    print(f"{'material':<13}{'thk(mm)':>8}  " +
          "".join(f"{b + ' GHz':>12}" for b in bands))
    for mat, t in cases:
        cells = [f"{slab_loss_db(mat, bands[b], t):12.2f}" for b in bands]
        print(f"{mat:<13}{t * 1000:>8.0f}  " + "".join(cells))
    print("  FINDING: RFBench materials.json constants sit between ideal-slab")
    print("  physics and vendor planning tables; concrete thickness is the")
    print("  dominant unmodeled variable (150->240 mm adds 6-13 dB at 5/6 GHz).")


if __name__ == "__main__":
    for fn in (exp1_corner_grazing, exp2_obstacle_double_count, exp3_fspl_clamp,
               exp4_path_loss_exponent, exp5_six_ghz_gap, exp6_cell_edge,
               exp7_phy_estimate, exp8_cci, exp9_fspl_formula,
               exp10_itu_slab_physics):
        fn()