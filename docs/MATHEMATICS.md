# RFBench Mathematics Reference

How RFBench's predictive RF engine computes the coverage heatmap, and why each
piece of the math is what it is. This is the durable reference for the model;
the audit that validated it against industry practice lives in
`MATH_AUDIT_2026-12-28.md` (findings F1–F11, ITU validation V1–V6) and the
module contracts live in `ARCHITECTURE.md`.

Everything here describes code that is **headless, Qt-free, pure, and
deterministic**: identical inputs produce bitwise-identical outputs, frozen by
the golden-snapshot test in `tests/test_propagation.py`.

---

## 1. Scope and lineage

RFBench is a **2-D predictive site-survey planner** for indoor floor plans. It
answers one question per grid cell: *what RSSI would an enabled AP produce here?*
It is a **mean-field planner**, not a ray tracer: it predicts the deterministic
mean of the propagation environment and handles multipath fading statistically
(via the material-loss table), not per-wavelength.

The model family is the industry-standard **multi-wall / COST-231** form. The
same structure appears in three independent places:

| Tool / standard | Equation |
|---|---|
| RFBench `compute_signal` | `rssi = tx + gain(pattern) − FSPL(d) − Σ wall_loss` |
| Altair WinProp COST-Multi-Wall | `l_MW = l_FS + l_c + k_f·l_f + Σᵢ k_wi·l_wi` |
| ITU-R P.1238-13 eq. (2) | `L_total = L(d₀) + N·log₁₀(d/d₀) + L_f(n)` |

All three are *free-space term + per-obstacle penetration terms*. RFBench's
architecture is therefore correct and industry-standard; the audit findings are
about calibration and missing realism knobs, not about the model family.

What the model deliberately does **not** do (2-D indoor scope): elevation
patterns, diffraction around corners, multipath fading, refraction (Snell),
regional/corridor waveguiding, or regulatory spectral containment.

---

## 2. Units and numerical conventions

These conventions are hard rules (see `ARCHITECTURE.md` §Hard rules):

- **Feet** for all planar geometry and heights. No `_m`-suffixed geometry
  fields exist anywhere in the engine.
- **The only metre-facing conversion is at the RF boundary**, in `fspl_db` /
  the vectorized FSPL: `1 ft = 0.3048 m` **exactly** (`FT_PER_M = 0.3048`).
- **dBm** for power; **MHz** for frequency and channel width.
- **float64 internally, float32 on output.** Every intermediate is float64 with
  a *fixed association order*, so the same input is bitwise-reproducible. The
  final tensor is cast to float32 once, on assignment into the output array.
- **Tensor order `(grid_y, grid_x, num_radios)`**, matching canvas row/column
  order. Origin at the floor plan's top-left, +x right, +y down.
- Angles in degrees. Azimuth convention: `atan2(dy, dx)` from the AP, with
  +x axis = 0° and +y (screen-down) positive.

---

## 3. Grid model

The grid is derived from the floor plan's calibration pixel extent
(`propagation.grid_dims`):

```
extent_x_ft = width_px  * feet_per_pixel
extent_y_ft = height_px * feet_per_pixel
grid_x = ceil(extent_x_ft / grid_ft_per_cell)
grid_y = ceil(extent_y_ft / grid_ft_per_cell)
```

Cell `(i, j)` **center** sits at:

```
x = (j + 0.5) * grid_ft_per_cell      # feet, from left edge
y = (i + 0.5) * grid_ft_per_cell      # feet, from top edge
```

The half-cell offset means a cell center is never exactly on a grid line, which
keeps the ray-crossing tests well away from degenerate on-edge cases.

`compute_signal` returns a float32 tensor of shape `(grid_y, grid_x,
num_radios)` where `num_radios` is the count of **enabled** APs in `floor.aps`
order (disabled APs produce no slice). `compute_signal_dirty` recomputes a
rectangular half-open index region `[y0,y1) × [x0,x1)` for all radio slices and
returns a **new** array; because the per-cell math is region-independent, values
inside the region are bitwise-identical to a full recompute.

---

## 4. The per-cell signal model

For every enabled AP `k` and every cell `(i, j)`:

```
rssi_dbm = tx_power_dbm + pattern_gain_dbi(angle) − FSPL(d) − wall_loss_db
```

- `tx_power_dbm` — the AP's transmit power (dBm).
- `pattern_gain_dbi(angle)` — azimuth antenna pattern gain (§6).
- `FSPL(d)` — free-space path loss (§5).
- `wall_loss_db` — sum of per-crossing material losses along the straight ray
  AP → cell center (§7).

This is a **mean-field** model: it predicts the average received power, with
wall penetration folded into a per-crossing dB table. It does not simulate
fading; the fade-margin discussion in the audit (F4) is the place where a
statistical allowance would be added.

---

## 5. Free-space path loss

```
FSPL_dB = 20·log₁₀(d_m) + 20·log₁₀(f_MHz) − 27.55
```

with `d_m` converted from feet at the RF boundary:
`d_m = max(d_ft, FSPL_DISTANCE_EPS_FT) · FT_PER_M`.

- This is the standard rounded form of the Friis equation for metres/MHz. It
  matches the exact Friis form `20·log₁₀(4πdf/c)` to **+0.0022 dB** across
  2.4/5/6 GHz and 1–100 m (audit EXP 9).
- **Anchor check:** 1 m @ 2400 MHz → `0 + 20·log₁₀(2400) − 27.55 = 40.05 dB`.
- **6.02 dB per distance doubling** (exact: `20·log₁₀(2) = 6.0206`).
- The frequency term is `20·log₁₀(f)`, i.e. **6 dB per frequency doubling** —
  this is the entire 6 GHz-vs-5 GHz free-space difference in the model (≈1.21 dB
  between 5 and 6 GHz; Aruba quotes 1–2 dB free-space, consistent).
- The distance exponent is implicitly **n = 2** (free space). See audit F3 for
  the environment path-loss-exponent knob that would generalize this.

**Close-in clamp.** `FSPL_DISTANCE_EPS_FT` is the distance floor that keeps
`log₁₀` finite for co-located AP/client pairs. It is currently
`1.0 / FT_PER_M` (**1 metre**, the industry close-in reference convention),
replacing the old `1e-6` ft epsilon which produced an unphysical FSPL of
−83.6 dB (RSSI ≈ +105 dBm) at the cell containing an AP (audit F8). Changing
this constant changes the AP's own-cell value and therefore requires a deliberate
golden-snapshot refresh.

---

## 6. Antenna pattern model

From `data/antennas.json`, via `AntennaPattern`. Only the **azimuth** plane is
modeled (2-D scope); elevation is recorded metadata, excluded from v1.4 math.

- **Isotropic** (`beamwidth_deg = null`): constant `gain_dbi` in all azimuths.
- **Directional** (`beamwidth_deg` set): a **hard rectangular beam**. Cells whose
  azimuth from the AP lies within `±beamwidth_deg/2` of the bore-sight
  (= the AP's `rotation_deg`) get the main-lobe gain `gain_dbi`; every other
  cell gets the sidelobe gain `gain_dbi + sidelobe_db`. The lobe edge is
  **inclusive** (`|diff| <= half_bw`).

The angular difference is wrapped to `(-180, +180]` before the test:

```
diff = ((angle − boresight + 180) mod 360) − 180
in_main = |diff| <= beamwidth_deg / 2
```

This is a simplification (audit F7): real patterns roll off smoothly
(cosine/Gaussian), so a rectangular beam over-values gain just outside the
beamwidth and under-values near the edge. It is a documented planning
simplification, shared by several 2-D planners.

Catalog (`data/antennas.json`): `omni_dipole_2dbi` (2 dBi, omni),
`omni_collinear_6dbi` (6 dBi, omni), `patch_90deg` (7 dBi, 90°, −12 dB
sidelobe), `sector_120deg` (9 dBi, 120°, −10 dB), `yagi_30deg` (14 dBi, 30°,
−15 dB). A directional entry with a beamwidth but a null sidelobe is rejected at
load — the sector model needs both to stay honest; no sidelobe is fabricated.

---

## 7. Wall and obstacle loss (ray-crossing)

The loss term is a **vectorized ray-crossing count**. For each enabled AP and
each cell, the straight segment AP → cell-center is tested against every wall
polyline segment and every obstacle rectangle edge (`propagation.floor_loss_segments`):

- **Walls** contribute every consecutive point pair of each polyline
  (`zip(pts, pts[1:])`).
- **Obstacles** are rotated rectangles (rotation about the center, same
  convention as `floor._point_in_obstacle`). Each contributes **4 edge segments**
  when a `material_id` is set, and **nothing** when `material_id` is None
  (treated as open/transparent — no loss is fabricated). Degenerate rectangles
  (width or height ≤ 0) contribute nothing.

Each proper crossing adds the crossed material's `loss_db[band]` for that AP's
band ("2.4"/"5"/"6").

**Proper-crossing convention (deliberately strict open interval).** A crossing
is counted **iff the orientation products of BOTH endpoint tests are strictly
negative**:

```
orient(A, C, P1) · orient(A, C, P2) < 0   AND
orient(P1, P2, A) · orient(P1, P2, C) < 0
```

where A = AP, C = cell center, P1/P2 = segment endpoints. Rays that exactly
graze a wall endpoint or run collinear along a wall contribute **zero** loss.
This is stricter than `geometry.segments_intersect` (which counts touching as an
intersection) and is frozen by the golden snapshot.

> **Known inconsistency (audit F1, pending fix):** because a solid rectangular
> obstacle has 4 edges, a ray to a cell behind it crosses **two** edges and is
> charged `loss_db` **twice**, while a ray through a wall polyline crosses it
> once and is charged once. The materials table says "loss per single crossing,"
> but "crossing" means the whole wall for a polyline and one face for a
> rectangle. Resolving this (count an obstacle traversal as one enter/exit pair,
> or halve obstacle edge loss, or document the convention) is the top open item.

---

## 8. Materials table

`data/materials.json` — per-band obstacle penetration loss, **dB per single
crossing**. Every value is an **engineering estimate, not a measurement**, and
the file carries a provenance block saying so. Band keys are the spec §4 enum
`"2.4"`, `"5"`, `"6"`.

| id | name | 2.4 GHz | 5 GHz | 6 GHz | notes |
|---|---|---|---|---|---|
| `drywall` | Drywall partition | 3 | 4 | 5 | typical planning range 2–6 dB; Cisco/Aruba/Ekahau cite ~3–4 dB per interior wall |
| `wood` | Wood stud/panel (with air cavity) | 2 | 3 | 3 | 1–4 dB; cavity/insulation dominates variance more than the wood |
| `glass` | Standard window glass | 2 | 3 | 3 | 2–4 dB; **low-E/metalized coatings reach 20–40+ dB** — treat as clear glass only |
| `brick` | Brick masonry wall | 6 | 7 | 9 | 4–12 dB depending on thickness/mortar; hollow brick at low end |
| `concrete` | Concrete / cinderblock wall | 12 | 15 | 18 | 10–30+ dB; rebar and slab thickness dominate |
| `metal_stud` | Metal stud wall (drywall both sides) | 4 | 6 | 8 | 3–15 dB, highly construction-dependent; grounded facing can add sharp nulls |

**How to read the table.** Values assume a single homogeneous crossing; a real
path may cross several materials, and the engine sums them. Loss increases mildly
with frequency in this table (dielectric loss tangent), which matches Huawei's
gypsum convention (3/4/9) but not the ITU dielectric fit (plasterboard loss is
flat-to-decreasing with frequency — audit V5).

**Thickness is the dominant unmodeled variable for concrete/brick.** ITU-R
P.2040-4 slab physics (audit V5, EXP 10) shows 150 mm → 240 mm concrete adds
**6–13 dB** at 5/6 GHz. RFBench's single concrete constant (12/15/18) is
approximately "150 mm at 2.4 GHz" and under-predicts thick concrete at 5/6 GHz
by up to ~15 dB. Vendor cross-check: Cisco brick ~10 / concrete ~12 / drywall
~3; Ekahau drywall 3 / brick 10 / concrete 10 / elevator shaft 30; Huawei
gypsum 3/4/9, common glass 7/12, 240 mm concrete 25/30/35. RFBench's brick @ 7
and concrete @ 15 sit at/below the low end of these tables (audit F5/F6).

**Expanded catalog (2026-12-30).** 24 entries were added; the six above are
unchanged (golden snapshot and tests reference them). Each entry's `notes`
state its basis:

| basis | ids |
|---|---|
| ITU-R P.2040-4 slab physics (EXP 10 method) | `concrete_100mm` 8/13/15, `concrete_150mm` 12/19/21, `concrete_200mm` 15/25/28, `concrete_300mm` 21/37/41 |
| ITU physics + NIST IR 6055 rebar increment (+2/+7/+9) | `concrete_reinforced_200mm` 17/32/37 |
| Ondalux per-band defaults, cross-checked vs NIST / Ekahau / Aruba | `cubicle_partition` 1/2/2, `wood_solid` 4/6/7, `door_wood` 3/4/5, `door_metal` 15/19/21, `glass_low_e` 18/23/26, `concrete_block` 10/13/15, `metal_wall` 25/30/32, `elevator_shaft` 30/35/38 |
| blended vendor / NIST / ITU | `brick_double` 10/13/15 |
| HPE Aruba dB-per-metre guidance, split over 2 edge crossings | `shelving_dry_goods` 1.5/2/2.5, `shelving_liquids` 5/6/7 |
| labeled engineering estimates (no published per-band figure) | `drywall_double`, `plaster_wood_lath`, `plaster_metal_lath`, `glass_double`, `concrete_block_filled`, `stone_wall`, `exterior_wood_frame`, `foil_insulation` |

This closes the thickness gap (audit F11) by offering concrete at four
thicknesses instead of a single dimension. NIST's lab measurements run well
above ITU physics for thick concrete (203 mm: 29/48/54 vs 15/25/28), so the
ITU-based entries are the optimistic bound. Use v1.7 RF calibration (§17) to
pull them toward a measured site. Obstacle materials are charged per edge
crossing, so a ray through an obstacle pays the value twice (§7); the
shelving entries are sized with that in mind. Still not modeled: human bodies
and water/fish tanks as such (use `shelving_liquids` as a proxy).

---

## 9. Channel catalog and CCI

### Channel catalog (`data/channels.json`, `channels.py`)

Verified center-frequency formulas:

- **2.4 GHz:** channels 1–13, `center = 2407 + 5·n` MHz (ch 1 = 2412 … ch 13 =
  2472); channel 14 = 2484 MHz (Japan, 802.11b-only special case). 14 entries.
- **5 GHz:** `center = 5000 + 5·n` MHz. UNII-1 36/40/44/48; UNII-2/2A DFS
  52–64; UNII-2E DFS 100–144 (step 4); UNII-3 149–165 (step 4). 25 entries,
  DFS flags exactly on UNII-2 (52–64) and UNII-2E (100–144).
- **6 GHz:** the 20 MHz plan is 59 channels numbered 1, 5, 9, …, 233 with
  `center = 5950 + 5·n` MHz (ch 1 = 5955 … ch 233 = 7115). Matches the FCC
  6 GHz plan. No DFS in the US 6 GHz plan.

Allowed widths: 2.4 GHz `[20, 40]`; 5 GHz and 6 GHz `[20, 40, 80, 160]`. Width
validity is band-level, **not** per-channel spectral containment (enforcing
regulatory containment is an explicit non-goal).

**Channel identifiers** accept an `int`, numeric `str`, band-qualified `str`
(`"6:5"`), or a `(band, channel)` tuple. Plain channel numbers that are ambiguous
across bands (1 exists in both 2.4 and 6 GHz; 149–165 in both 5 and 6 GHz)
**raise `ValueError` instead of guessing**. `propagation._resolve_ap_freq` always
resolves band-qualified, so cross-band collisions never arise inside the signal
path.

### Overlap fraction (CCI)

A `(channel, width)` pair occupies `[center − width/2, center + width/2]`. Then:

```
overlap_fraction(a, b) = max(0, min(hi_a, hi_b) − max(lo_a, lo_b)) / min(width_a, width_b)
```

Properties (each tested in `tests/test_channels.py`): symmetric (float-exact);
same channel + same width → 1.0; same channel, different widths → 1.0 (the
narrower is fully contained); disjoint spectra → 0.0; non-decreasing as either
width grows. Cross-band pairs always yield 0.0 (the 2.4/5/6 GHz spectra are
disjoint).

### The CCI view (`propagation.compute_cci`)

A separate, additive view (the frozen signal path is untouched). Per cell, every
unordered pair of enabled APs whose predicted RSSI is ≥ `min_rssi_dbm` (default
`CCI_DEFAULT_MIN_RSSI_DBM = -67.0`) contributes the spectral overlap fraction of
their `(band, channel, width)`. Accumulated in float64 in fixed pair order
(`i < j` over `floor.aps`), cast to float32 once. Fewer than two enabled APs →
all zeros.

> **Interpretation warning (audit F9):** this is a **co-channel contention
> index**, not C/(N+I) / SINR. It sums pairwise spectral-overlap fractions where
> both APs cover the cell. It is a reasonable planning visualization but must not
> be read as a signal-to-interference-and-noise ratio.

---

## 10. Metrics (`metrics.py`)

`metrics_packet(tensor, floor, cutoff_dbm=-67.0)` produces a frozen
`MetricsPacket`. The default cutoff **−67 dBm** is the Cisco VoIP/WLAN cell-edge
guideline.

- **`coverage_pct`** — % of grid cells whose **max-over-enabled-radios** signal
  ≥ `cutoff_dbm`.
- **`roaming_overlap_pct`** — % of cells covered (≥ cutoff) by **≥ 2** enabled
  radios. 0.0 when fewer than 2 enabled APs. Maps to Cisco's "two APs heard at
  −67 dBm" roaming rule; the 20–30% target band matches Cisco's 15–20%
  cell-overlap guidance.
- **`cci_score`** — mean pairwise channel `overlap_fraction` over all unordered
  enabled-AP pairs, 0..1 (1 = every pair fully co-channel). 0.0 when < 2 APs.
- **`ap_count`** — number of enabled APs (== `tensor.shape[2]`).
- **`per_ap`** — one `PerApSummary` per enabled AP, in `floor.aps` order.

### Cell-edge radius (closed form)

`PerApSummary.cell_edge_radius_ft` is the radius along the **0° azimuth** (+x
ray from the AP) at which predicted signal first drops to ≤ `cutoff_dbm`, using
the **same physics** as `compute_signal`:

```
signal(r) = tx_power_dbm + gain(0° azimuth) − FSPL(r) − L(r)
```

`FSPL(r)` is strictly increasing in `r` and `L(r)` is a non-decreasing step
function, so `signal(r)` is non-increasing and the crossing radius is **unique**.
It is solved in **closed form per constant-loss interval** between wall-crossing
thresholds (no iteration → fully deterministic):

```
20·log₁₀(r_m) = base − L − 20·log₁₀(f) + 27.55
r_m = 10^((base − L − 20·log₁₀(f) + 27.55) / 20)
r_ft = r_m / FT_PER_M
```

where `base = tx_power_dbm + gain0 − cutoff_dbm`. A wall segment crosses the
ray's horizontal line iff its endpoints strictly straddle `y = y_ft`; the
crossing distance is `r_w = t1/dys`. Thresholds with `r_w ≤ 0` or degenerate
segments (`dys = 0`) contribute nothing — the same strict convention as
`propagation._ap_block`. Searched within `0 < r ≤ extent_x_ft − x_ft`. Returns
**`None`** when the signal never reaches the cutoff within the floor extent (the
predicted cell edge lies outside the plan in that direction) or when the AP is at/
past the edge.

---

## 11. Scoring gate (`scoring.py`)

```
score = coverage_weight · coverage_pct
      − cci_penalty     · cci_score
      + roaming_bonus    (when roaming_overlap_pct is in the target band)
      − ap_penalty      · ap_count
```

Default weights: `coverage_weight = 1.0`, `cci_penalty = 0.5`,
`roaming_bonus = 0.3`, `ap_penalty = 0.05`. Units are deliberately
heterogeneous and compensated by the weights: coverage dominates (weight 1.0 on a
0..100 scale), CCI is a mild 0..1 penalty, the roaming bonus is a flat award for
landing in the **20–30% target band** (`ROAMING_TARGET_BAND = (20.0, 30.0)`,
inclusive — a band, not a hard constraint), and the AP penalty is per radio.

The apply/rollback test used by the optimizer loop is
`score_new ≥ score_current + min_delta`. Pure float arithmetic on immutable
inputs: identical packets and weights always produce bitwise-identical scores.

---

## 12. PHY rate estimate (`metrics.estimate_phy_mbps`)

A **Shannon-based heuristic** for screening proposals before paying for a tensor
recompute. It **never** triggers an RF recompute.

```
snr_lin   = 10^(snr_db / 10)
shannon   = spatial_streams · width_mhz · log₂(1 + snr_lin)      [Mb/s]
gi_factor = 1 − 0.1 · log₂(guard_interval_us / GI_REFERENCE_US)  # GI_REFERENCE_US = 400
result    = shannon · ETA_PLANNING · gi_factor                    # ETA_PLANNING = 0.5
```

- `width_mhz` in MHz makes `shannon` land directly in Mb/s.
- `gi_factor`: each doubling of the guard interval costs 10 percentage points
  (400 µs → 1.0, 800 → 0.9, 1600 → 0.8).
- `ETA_PLANNING = 0.5` is the conservative Shannon-to-realized planning factor.

Monotonic in `snr_db`, `width_mhz`, `spatial_streams`. Band-agnostic beyond
validating the band enum — no per-band physics is fabricated here. (Audit F10:
real 802.11 uses discrete MCS tables; this under-reads high SNR and over-reads
low SNR relative to MCS laddering. Fine for screening; map SNR→MCS through the
real table if capacity is ever shown as "expected throughput.")

---

## 13. Determinism and the golden snapshot

The signal model is **pinned and frozen** by `tests/test_propagation.py`:
same input → bitwise-identical output. The test pins a `GOLDEN_SHA256` digest and
exact spot values. **Any change to the math (FSPL constant, clamp, material
table, pattern model) requires a deliberate golden-snapshot refresh**, not a
silent one — the refresh must record the old→new digest and a model-version note.

The dirty-slice path is guarded: `grid_ft_per_cell > 0`, tensor must be 3-D,
`tensor.shape[2]` must equal the enabled-AP count (an AP add/remove or
enable/disable change means `num_radios` changed → full recompute required, spec
§9), spatial shape must match, and `dirty_region` must be in range.

---

## 14. Known limitations (audit cross-reference)

Full detail, ranking, and ITU validation in `MATH_AUDIT_2026-12-28.md`:

| # | Limitation | Status |
|---|---|---|
| F1 | Obstacle double-count (rectangle = 2 crossings) | open — top priority |
| F2 | No diffraction; hard shadow boundaries at corners | documented simplification |
| F3 | Path-loss exponent fixed at n=2 (no environment PLE) | recommendation |
| F4 | No fade margin / shadow-fading allowance | recommendation |
| F5 | 6 GHz material column optimistic for wood/glass | recommendation |
| F6 | Brick/concrete below some vendor tables; missing materials | recommendation |
| F7 | Antenna pattern is a hard rectangular beam | documented simplification |
| F8 | FSPL clamp unphysical at the AP's own cell | **fixed** (1 m close-in); golden snapshot refreshed ab6ebf27… → 2ab4e2df… (2026-12-28) |
| F9 | CCI view is a contention index, not SINR | label it |
| F10 | Shannon-based PHY estimate | heuristic, documented |
| F11 | Concrete thickness dominates unmodeled variance | new finding (from ITU V5) |

---

## 15. References

- ITU-R P.1238-13 (09/2025) — indoor propagation, eq. (1)/(2), Tables 2–6.
- ITU-R P.2040-4 (09/2025) — materials dielectric coefficients, eqs. (57)/(58).
- Altair WinProp COST-Multi-Wall model (MathML-extracted).
- Cisco Wireless RF Reference Guide (9800); Cisco site-survey guidelines; Cisco
  mesh AP design guide 8.0.
- HPE Aruba Wi-Fi design/deployment + Wi-Fi 6E planning.
- Ekahau "Easy Steps to Great Wi-Fi" + wall-calibration KB.
- Hamina heatmap/walls documentation.
- Huawei WLAN planning guide.
- Seidel & Rappaport, IEEE TAP 40(2) 1992 — indoor path-loss exponents.
- ITU-R HDB-44 / KIT wave-propagation notes — Fresnel zones, knife-edge
  diffraction.

---

## 16. v1.6 algorithmic optimizer energy (algo_opt.py)

The v1.6 optimizer minimizes the goal §1 energy over AP location + channel
(k and tx power fixed):

```
E = lam_cov * Σ_g w_g * max(0, tau_dbm - R_i*_g)^2      (coverage deficit)
  + lam_cci * Σ_g w_g * max(0, tau_sinr - SINR_g)^2     (interference deficit)
```

- `R_i,g` = `propagation.compute_signal` RSSI (dBm) — the pinned model,
  untouched (golden snapshot unchanged).
- `i*_g = argmax_i R_i,g` — best AP per cell; only that AP's power counts as
  serving power at cell g.
- `tau_dbm` = `metrics.min_rssi_dbm` (default −67 dBm); `tau_sinr` =
  `algo_optimizer.sinr_floor_db` (default 15 dB); `lam_cov`/`lam_cci` default
  1.0; `w_g` = per-cell traffic weight, uniform 1.0 unless the config hook
  `algo_optimizer.cell_weights` supplies an exact-length list.
- **SINR adapter** (minimal, per goal §7): `P_serving = 10^(R_i*_g/10)` mW;
  interference `I_g = Σ_{j≠i*_g} overlap_fraction(ch_i*, ch_j) * P_j,g` using
  the pinned catalog spectral overlap (1.0 co-channel same width, fractional
  partial, 0.0 disjoint); `SINR_g = 10*log10(P_serving / (I_g + noise_mw))`
  with `noise_mw` (default 1e-10 mW) keeping the denominator non-zero at cell
  edge. No new channel data is invented.
- Magnitude note: E is the unnormalized cell sum, so it scales with floor area
  and deficit size; with pinned `t0 = 5.0`, uphill proposals with
  `dE > ~700*T` are rejected outright (exp underflow guard), i.e. SA behaves
  as stochastic descent on a typical floor. `t0`/`cooling` are config-tunable
  for larger floors. See the algo_opt.py module docstring.

## 17. v1.7 RF calibration fit (`survey.py`)

Fits per-(material, band) wall-loss corrections from measured RSSI. The
propagation math is untouched (golden snapshot unchanged): calibration only
supplies an override loss table via `compute_signal(..., material_losses=…)`.

**Points.** Survey samples group by `(source, bssid, band, x, y)` with
position rounded to 0.1 ft; a point's RSSI is the median of its samples.
Every count below is in points. Repeated polls at a fixed sensor are one
observation, not many.

**Residual.** For a calibratable point `p` (BSSID mapped to an enabled AP
whose radio on `p.band` is enabled, `p` on the floor):

    r_p = measured_p − predicted_p

`predicted_p` = nearest 1-ft cell `(⌊y⌋, ⌊x⌋)` of that (AP, band) slice of
`compute_signal` with the RAW catalog losses. Deltas are always relative to
`data/materials.json`, so re-fitting replaces a calibration rather than stacking on it.

**Model.**

    r_p = c_rx(p) + o_ap(p) − Σ_m n_{m,b}(p) · δ_{m,b} + ε_p

- `n_{m,b}(p)` = proper crossings of material `m` on the segment AP → cell
  centre `(⌊x⌋+0.5, ⌊y⌋+0.5)`. The scalar test mirrors `_ap_block` exactly:
  `t1 ≠ 0`, `s1·s2 < 0`, `sign(t2) = −sign(t1)`. A count is therefore
  exactly a crossing the heatmap charges. This includes the known obstacle
  double-count (a ray through a rectangle crosses 2 edges), which is
  deliberately not fixed here.
- Because loss is additive per crossing, raising a material's loss by `δ`
  lowers the prediction by exactly `n·δ`. The model is linear in `δ` as long
  as the 0 dB floor below is not hit.
- **Sign:** `δ > 0` ⇒ the material attenuates more than the catalog says.
  Corrected loss = `max(0, catalog_{m,b} + δ_{m,b})`.
- `c_rx` is one intercept per receiver (`source`). It absorbs receive gain:
  Pi dongles and phones are not the 0 dBi receiver the model assumes.
- `o_ap` is a per-AP offset that absorbs TX power or antenna error.

**Solve.** Ridge with unpenalised intercepts:

    min_b ‖X b − r‖² + λ ‖P b‖²,   P = diag(0 for c_rx, 1 otherwise)

This is solved with `numpy.linalg.lstsq` on the augmented system
`[X; √λ P] b = [r; 0]` (`survey.ridge_lambda`, default 1.0). Ridge shrinks
the deltas slightly: with λ = 1 and about 50–100 points per column,
expect a few percent of shrinkage.

**Guards.**
1. *Column exclusion.* A (material, band) column exists only with
   ≥ `min_samples` (default 8) supporting points (points with `n > 0`). An AP
   column likewise needs ≥ `min_samples` points. Absent columns have
   delta/offset 0 and are reported as "insufficient samples". Columns are
   excluded rather than zeroed after the solve, because zeroing would leave
   the other coefficients fitted to a model that still contained them.
2. *Clamp → fix → re-solve.* Any free coefficient past its bound
   (`max_delta_db` 10 dB, `max_ap_offset_db` 6 dB) is clamped and fixed, and
   the rest are re-solved. This repeats until nothing violates a bound, with
   at most as many passes as there are columns.
3. Deterministic: no RNG, sorted columns and points.

**Applied vs diagnostic.** Only `δ` is applied (bundle `rf_calibration`,
heatmap + CCI only). `c_rx` and `o_ap` are reported, never applied, because
a client's receiver is not the survey sensor's.

**Stats.**
- `rmse_before`: residuals after removing each receiver's mean.
- `rmse_fit`: residuals of the full model `X b`.
- `rmse_applied`: points re-predicted through `compute_signal` with the
  corrected losses, minus the per-receiver mean.
- MAE is computed the same way for each, and per-band values are reported
  too.
- `rmse_before_raw` keeps the receiver bias in.

**Limitation (user decision 2026-12-30).** Metrics, export and the SA
optimizer still read the raw catalog, so the optimizer optimizes against
uncalibrated losses.
