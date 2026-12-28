# RFBench Wireless Site-Survey Mathematics Audit — 2026-12-28

Scope: audit of the predictive RF engine (`rfbengine/geometry.py`,
`propagation.py`, `metrics.py`, `channels.py`, `scoring.py`, `floor.py`,
`optimizer.py`, `data/materials.json`, `data/antennas.json`,
`data/channels.json`) against industry good practice for 2-D Wi-Fi site
survey design.

Method: full read of the engine math; cross-check against Cisco, HPE Aruba,
Ekahau, Hamina, Huawei planning documentation and the Rappaport/Seidel
path-loss literature; nine numerical experiments run against the real engine
code (`tools/audit_propagation_experiments.py`, reproducible); the repo's own
golden-snapshot test suite (132 core RF tests) passes.

Verdict: **the core mathematics is correct and honestly documented.** The
signal model (FSPL + per-crossing wall loss + azimuth pattern) is a legitimate
predictive-survey model of the same family commercial tools use (Hamina's
"Walls + Objects" mode is FSPL + flat-plane wall attenuation). Ten findings
below, ranked; none invalidate the design, but F1 is a real internal
inconsistency and F3/F4 are the two gaps that most affect prediction realism.

---

## What is verified correct

1. **FSPL formula.** `20log10(d_m) + 20log10(f_MHz) - 27.55` matches the
   Friis equation `20log10(4*pi*d*f/c)` to +0.0022 dB across 2.4/5/6 GHz and
   1–100 m (EXP 9). The -27.55 constant is the standard rounded form for
   metres/MHz (cf. ITU-style formulations; ensatellite.com derivation;
   arXiv 2604.19427 eq. 1). Anchor 1 m @ 2400 MHz = 40.05 dB ✓. 6.02 dB per
   distance doubling ✓. The 1e-6 ft clamp prevents log(0) (see F8 for the
   artifact it creates).
2. **Channel catalog.** 2.4 GHz: 2407+5n, ch 14 = 2484 ✓. 5 GHz: 25 channels,
   DFS flags exactly on UNII-2 (52–64) and UNII-2E (100–144) ✓. 6 GHz: 59
   channels at 5950+5n, ch 1 = 5955, ch 233 = 7115 ✓ (matches the FCC 6 GHz
   plan). Ambiguity guard on plain channel numbers (2.4 ch 1 vs 6 GHz ch 1)
   raises instead of guessing ✓.
3. **CCI overlap math.** Symmetric (float-exact), same channel = 1.0,
   containment semantics correct, cross-band = 0.0 (EXP 8). 2.4 ch1/ch2 =
   0.75 and 5 ch36/ch40@40MHz = 0.5 both match hand calculation.
4. **Cell-edge closed form.** `_cell_edge_radius_ft` matches the analytic
   FSPL solution to 4 decimal places (425.7506 ft) and the tensor probe;
   `None` semantics (edge outside floor extent) behave as documented (EXP 6).
5. **dBm→watts.** `10^((dBm-30)/10)` exact (-30 dBm = 1 µW, 30 dBm = 1 W) ✓.
6. **Coverage metric semantics match industry guidance.** -67 dBm cell edge
   is the Cisco VoIP/WLAN guideline; "two APs heard at -67 dBm or greater"
   maps to `roaming_overlap_pct`; the 20–30% roaming target band matches
   Cisco's 15–20% cell-overlap guidance (Cisco mesh design guide).
7. **Units discipline.** Feet internally, metres only at the RF boundary
   (1 ft = 0.3048 m exact), float64 internals with fixed association order,
   float32 output, golden-frozen by test. This is better engineering than most
   planning tools.
8. **Data honesty.** materials.json and antennas.json carry provenance blocks
   labeling every value an engineering estimate, not a measurement — the same
   philosophy Ekahau and Hamina document ("defaults are a starting point;
   calibrate with measured survey data").

---

## Findings (ranked)

### F1 — Obstacle double-count: same material, different loss by geometry type
A ray to a cell behind a solid obstacle block crosses **two** rectangle edges
and is charged `loss_db` twice; a ray through a wall polyline crosses it once
and is charged once. Verified (EXP 2): a concrete obstacle (15 dB @ 5 GHz per
crossing in materials.json) puts -68 dBm behind the block where the table
implies -53 dBm. The materials table says "loss_db per single crossing," but
"crossing" means the whole wall for a polyline and one face for a rectangle.
Either walls are under-charged (a real wall has two surfaces) or obstacles are
over-charged. **Fix:** count obstacle crossings as an enter/exit pair (one
traversal), or halve obstacle edge loss, or document the convention explicitly.
This is the only true internal inconsistency found.

### F2 — No diffraction; hard shadow boundaries at corners
The strict proper-crossing convention gives **zero** loss to rays that graze a
wall endpoint or run collinear along a wall (EXP 1: cells along the wall line
and diagonally behind an L-corner receive 0 dB of wall loss). Real propagation
has knife-edge diffraction around corners (ITU-R HDB-44: 6 dB when the edge
bisects the first Fresnel zone; <1.1 dB error when the edge stays out of the
first Fresnel zone — KIT wave-propagation notes), and corridors act as
waveguides. Industry 2-D planners also simplify (Hamina: "walls are modeled as
flat planes, so the angle the signal travels through the wall will not affect
attenuation"), so this is within industry practice — but the corner-shadow
optimism should be documented in ARCHITECTURE.md so users know the model
cannot predict corridor carry or corner leakage.

### F3 — Path-loss exponent fixed at n=2 (no environment/PLE control)
FSPL implies n=2. Measured indoor exponents (Rappaport/Seidel, IEEE TAP 1992;
Monash tabulation): same-floor office n=2.76 (σ=12.9 dB), obstructed-in-
building n=4–6, factories n=2–3. EXP 4 quantifies the gap vs an n=3 anchor:
10 dB at 10 m, 14.8 dB at 30 m, 17 dB at 50 m. Wall-crossing sums partially
compensate in walled environments, but open areas (warehouses, large rooms,
long corridors) will be optimistic at range. Hamina exposes exactly this knob
("Environment Type changes the Path Loss Exponent"). **Recommendation:** add
an optional per-floor PLE (n) setting, default 2.0, documented.

### F4 — No fade margin / shadow-fading allowance
Predictions are deterministic means; industry practice adds fade margin
(Cisco mesh guide: 9 dB) or models log-normal shadowing (σ ≈ 8–13 dB indoors;
Seidel measured 12.9 dB). A design that hits -67 dBm exactly at the cell edge
will have real-world holes. **Recommendation:** document that predictions are
means without margin, and/or expose a fade-margin dB knob applied to the
coverage cutoff or predicted RSSI.

### F5 — 6 GHz material column is optimistic for wood and glass
RFBench 6 GHz uplifts: drywall +1, brick +2, concrete +3, metal_stud +2,
wood 0, glass 0. Aruba's real-world testing: 6 GHz runs **3–6 dB** above 5 GHz
through materials (vs 1–2 dB free-space). Huawei's planning table shows roughly
2x the 5 GHz value at 6 GHz for many materials (gypsum 4→9, hollow wood 3→8,
common glass 7→12, brick 15→20). Wood and glass carrying zero uplift will
over-predict 6 GHz coverage. Also note thickness dependence the table cannot
express: Huawei lists 240 mm concrete at 25–35 dB vs RFBench's 15 (their
"concrete" is presumably thinner/rebar-light). Values are defensible as
planning estimates; recommend +2–3 dB on wood/glass 6 GHz entries and a
thickness note.

### F6 — Brick/concrete values sit below several vendor tables
Cisco RF Reference Guide: brick ~10 dB, concrete ~12 dB, drywall ~3 dB.
Ekahau: drywall 3, brick 10, concrete 10, elevator shaft 30. RFBench: brick
7 @ 5 GHz, concrete 15. Within the published spread, but brick at 7 is at the
low end of every table seen; consider 8–10 for the default and let users
calibrate. Missing materials that industry tables include: elevator shaft
(30 dB), metal door, low-E glass (20–40 dB; the glass entry warns about it but
offers no material), human bodies, water/fish tanks, filing cabinets/racks
(the Obstacle type "rack" exists but has no matching material entry beyond the
generic six).

### F7 — Antenna pattern is a hard rectangular beam
Main lobe flat within ±BW/2, flat sidelobe outside. Real patterns roll off
(cosine/Gaussian); the rectangular model over-values gain just outside the
beamwidth and under-values near the edge, so directional placement error is
penalized less than reality. Documented simplification; acceptable for
planning. Elevation patterns are metadata-only by design (2-D scope) — fine.

### F8 — FSPL clamp produces an unphysical value at the AP's own cell
`FSPL_DISTANCE_EPS_FT = 1e-6` yields FSPL = -83.6 dB, i.e. RSSI ≈ +105 dBm at
the cell containing the AP (EXP 3). Harmless for heatmaps (clipped) but it
skews any statistic that includes that cell and looks wrong in exports.
Industry close-in (CI) models clamp at a reference distance (~1 m) instead.
**Recommendation:** clamp distance to a close-in reference (1 m / 3.28 ft) or
cap predicted RSSI at a sane maximum.

### F9 — CCI view is a contention index, not SINR
`compute_cci` sums pairwise spectral-overlap fractions where both APs cover the
cell. That is a reasonable planning visualization (better than a naive co-channel
count) but must not be read as C/(N+I). The global `cci_score` (mean pairwise
overlap) is a design-space metric for the optimizer — fine, documented.
Recommendation: label it "co-channel contention index" in UI/docs.

### F10 — Shannon-based PHY estimate
`estimate_phy_mbps` = Shannon × 0.5 × GI factor, documented as a heuristic.
Real 802.11 uses discrete MCS tables; at SNR 30 dB / 20 MHz the model gives
99.7 Mb/s vs ~287 Mb/s real 802.11ax 1SS max (it under-reads high SNR,
over-reads low SNR relative to MCS laddering). GI factor (10 pts per doubling)
is the right order vs real GI/(GI+T_sym) overhead. Fine for screening; if
capacity numbers are ever shown to users as "expected throughput," map
SNR→MCS through the actual MCS table instead.

---

## Physics refresher (for the docs page)

- **Reflection** occurs at smooth surfaces large compared with λ (metal studs,
  glass, elevator shafts); it creates multipath — delayed copies that interfere
  with the direct path (Rappaport). A 2-D mean-field model cannot represent
  the resulting fading; that is what the fade margin (F4) stands in for.
- **Diffraction** bends energy around obstacles (knife-edge model; 6 dB when
  the edge bisects the first Fresnel zone). RFBench models none of it (F2).
- **Scattering** off rough surfaces / objects contributes to the shadow-fading
  variance, not the mean.
- **Refraction** (Snell's law at material boundaries) is negligible for
  planning-grade Wi-Fi design and is ignored by mainstream 2-D planners too;
  only full ray-tracing tools (Ekahau AI Pro ray-trace mode, Remcom) model it.
- **Multipath fading** is small-scale (wavelength-scale); predictive tools
  output mean fields and handle fading statistically via margin/fade models.

## Industry sources used (accessed 2026-12-28)

- Cisco Wireless RF Reference Guide (controller 9800) — material attenuation
  table (brick 10, concrete 12, drywall 3 dB).
- Cisco "Understand Site Survey Guidelines for WLAN Deployment" — -67 dBm /
  SNR 25 dB voice targets, 20% cell overlap, two-AP hearing rule.
- Cisco Wireless Mesh AP Design Guide 8.0 — fade margin 9 dB, coverage hole
  2–10%, cell overlap 15–20%.
- HPE Aruba "Wi-Fi design and deployment" + Wi-Fi 6E planning pages —
  6 GHz vs 5 GHz: 1–2 dB FSPL, 3–6 dB real-world material delta; -65/-60 dBm
  primary coverage; rack attenuation 3 dB/m dry goods, 10 dB/m liquids.
- Ekahau "Easy Steps to Great Wi-Fi" + Wall-calibration KB — drywall 3, brick
  10, concrete 10, elevator shaft 30 dB; measure-then-calibrate workflow.
- Hamina docs (heatmaps, walls) — flat-plane walls, angle-independent
  attenuation; Environment Type → PLE; ITU-based frequency curve anchored at
  5 GHz; fast ray-tracing option.
- Huawei WLAN planning guide — per-thickness attenuation table incl. 6 GHz.
- Seidel & Rappaport, IEEE TAP 40(2) 1992 — indoor n and σ measurements.
- Rappaport path-loss exponent tabulation (free space 2; urban 2.7–3.5;
  obstructed-in-building 4–6; factories 2–3).
- ITU-R HDB-44 / KIT wave-propagation notes — Fresnel zones, knife-edge
  diffraction, 6 dB half-plane rule, <1.1 dB when edge outside first Fresnel
  zone.
- ensatellite.com FSPL derivation — the -27.55 constant form (m, MHz).

## Validation against ITU-R primary sources (2026-12-28, second pass)

Sources studied: ITU-R P.1238-13 (09/2025), ITU-R P.2040-4 (09/2025),
Altair WinProp COST-Multi-Wall documentation.

### V1 — RFBench's architecture IS the industry-standard model

WinProp's COST-Multi-Wall (MW) model, extracted from its MathML:

    l_MW = l_FS + l_c + k_f·l_f + Σᵢ k_wi·l_wi

i.e., free-space loss + constant + floor-penetration terms + the sum of
per-wall penetration losses along the direct path. RFBench's `compute_signal`
(tx + pattern gain − FSPL − Σ per-crossing wall loss) is structurally
identical (minus the floor term and regression constant, both out of 2-D
single-floor scope). ITU-R P.1238-13 eq. (2) is the same family:
L_total = L(d₀) + N·log₁₀(d/d₀) + L_f(n), with L(d₀) = 20log₁₀(f_MHz) − 28
at 1 m. RFBench's FSPL anchor (−27.55) is the exact Friis constant vs ITU's
rounded −28 — a 0.45 dB difference in RFBench's favor. **Verdict: the
model family is correct and industry-standard.**

### V2 — Distance exponent: RFBench's n=2 matches ITU LoS guidance

P.1238-13 Table 2 (site-general model L = 10α·log₁₀d + β + 10γ·log₁₀f):
Office LoS α=1.47, NLoS α=2.39; Corridor LoS 1.57, NLoS 2.78; Industrial
LoS 2.27, NLoS 2.80; Conference room LoS 1.56, NLoS 1.40. The Rec's own
text: LoS paths and large open rooms have "a distance power loss coefficient
of around 20" (n=2 — exactly RFBench's FSPL term); corridors ~18 (waveguide,
less than free space); obstructed through-wall paths "can increase the power
distance coefficient to about 40" (n=4). **This confirms F3's recommendation
with ITU numbers: RFBench's n=2 default is correct for LoS/open-plan, and an
environment PLE knob should offer α≈2.4–2.8 (NLoS office/corridor/industrial)
or ~4 for heavily obstructed paths.**

### V3 — Floor/wall penetration: RFBench's concrete values sit inside ITU ranges

P.1238-13 Table 5 (floor penetration loss L_f, dB per floor): 2.4 GHz
residential 5 (house) / 10 (apartment, per concrete wall); office 5.2 GHz
13–16; office 5.8 GHz 22; commercial 28. RFBench's concrete 12/15/18
(2.4/5/6 GHz) falls inside this spread and matches the 2.4 GHz apartment
figure (10) closely. **Consistent.**

### V4 — Fade margin: ITU quantifies the shadow-fading σ RFBench lacks

P.1238-13 Table 6 (log-normal shadow-fading σ, dB): Office LoS 3.4, NLoS
6.6; Commercial 6.6–6.8; Factory 1.6–6.7; Corridor 1.4–6.4. Table 2 σ:
2.6–7.6. Cisco's 9 dB fade margin sits at the top of the ITU range. **F4
recommendation now has ITU backing: expose a fade-margin knob defaulting to
σ≈3 dB (LoS office) to ≈7 dB (NLoS corridor).**

### V5 — P.2040-4 dielectric physics vs RFBench's materials.json (EXP 10)

P.2040-4 eqs. (57)/(58): ε′ = a·f^b, σ = c·f^d (Table 3 gives a,b,c,d per
material class). Computing normal-incidence slab transmission loss (complex
Fresnel + multiple internal reflections) at 2.437/5.180/5.955 GHz:

| material | thickness | 2.4 GHz | 5 GHz | 6 GHz | RFBench (2.4/5/6) |
|---|---|---|---|---|---|
| plasterboard | 13 mm | 1.1 | 1.0 | 0.8 | 3/4/5 |
| wood | 20 mm | 0.8 | 0.7 | 0.9 | 2/3/3 |
| glass | 6 mm | 1.9 | 3.3 | 3.1 | 2/3/3 |
| brick | 120 mm | 3.4 | 4.0 | 4.5 | 6/7/9 |
| brick | 240 mm | 6.5 | 7.3 | 7.1 | (same entry) |
| concrete | 150 mm | 11.5 | 19.3 | 21.4 | 12/15/18 |
| concrete | 240 mm | 17.3 | 30.1 | 33.4 | (same entry) |
| solid metal | 1 mm | — | >4000 | — | (mirror; n/a) |

Observations:
1. **Order of magnitude agrees.** RFBench's entries sit between the ideal
   slab physics and the vendor planning tables (Huawei concrete 240 mm =
   25/30/35 tracks the ITU physics 17/30/33 closely at 5/6 GHz; Cisco's
   "concrete 12 dB" tracks the ITU 150 mm @ 2.4 GHz figure of 11.5).
2. **Thickness is the dominant variable for concrete and it is unmodeled.**
   ITU physics: 150 mm → 240 mm adds 6–13 dB at 5/6 GHz. RFBench's single
   concrete constant (12/15/18) is approximately "150 mm at 2.4 GHz" and
   under-predicts thick concrete at 5/6 GHz by up to ~15 dB. This sharpens
   F5/F6: either document the assumed thickness equivalence or add a
   thickness dimension for concrete/brick.
3. **Frequency-trend direction differs by material.** ITU physics: glass and
   brick rise with frequency (glass 1.9→3.3; brick 3.4→4.5), concrete rises
   steeply (tanδ·f^0.78), but plasterboard and wood are flat-to-decreasing
   (plasterboard 1.1→0.8). RFBench raises all materials with frequency
   (drywall 3→4→5). RFBench's drywall uplift matches Huawei's gypsum
   3/4/9 convention but not the ITU dielectric fit — acceptable as a planning
   choice, worth a doc note.
4. **Glass is the one place RFBench matches ITU physics almost exactly** at
   5 GHz (3 vs 3.3) — and ITU confirms glass loss is impedance-mismatch
   dominated (ε′≈6.3), so low-E coatings (metal film, ε′→conductor) will
   behave like the metal row: total reflection. The materials.json warning
   about low-E glass is physically sound.

### V6 — Net verdict after primary-source validation

The engine's mathematics are correct and its approach is the industry-standard
COST-231/ITU multi-wall family. The ITU sources convert three findings from
"recommendation" to "quantified requirement": F3 (environment α per P.1238
Table 2), F4 (fade margin per P.1238 Tables 2/6), F5/F6 (concrete thickness
dimension per P.2040 physics). No finding is reversed; V5 adds the thickness
dimension as a new first-class finding (F11).

## Recommended next steps (priority order)

1. Resolve F1 (obstacle double-count) — the one internal inconsistency.
2. Add the two realism knobs: environment PLE (F3) and fade margin (F4).
3. Rebalance the 6 GHz material column (+2–3 dB wood/glass) and consider
   brick 8–10 dB @ 5 GHz; add elevator/metal-door/low-E materials (F5/F6).
4. Document F2 (corner shadows), F7 (rectangular pattern), F9 (contention
   index) in ARCHITECTURE.md so the model's limits are explicit to users.
5. Optional polish: close-in distance clamp (F8); SNR→MCS table for PHY
   estimates (F10).