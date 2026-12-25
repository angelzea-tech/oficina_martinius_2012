# -*- coding: utf-8 -*-
"""
2D Synthetic Oficina Formation Facies, Rock-Physics, Seismic, AVO, Pre-Stack Gathers,
Spectral Decomposition & 5-Well (3 Good / 2 Bad) Model
Based on A.W. Martinius et al. / Marine and Petroleum Geology 35 (2012) 354–380
Extended upward with Overburden (Mesa / Las Piedras / Freites) from 0 m to -800 ft (~244 m),
and downward into the Cretaceous/Cambrian Basement to 650 m TD.
"""

import os
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
from scipy.ndimage import gaussian_filter
import segyio
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Ensure outputs go to the script's directory
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
LAS_DIR = os.path.join(OUT_DIR, "wells_las")
os.makedirs(LAS_DIR, exist_ok=True)
SEGY_DIR = os.path.join(OUT_DIR, "segy")
os.makedirs(SEGY_DIR, exist_ok=True)

FT_TO_M = 0.3048

# ==========================================
# 1. DEFINE 2D GRID FROM SURFACE (0 m) TO TD (650 m)
# ==========================================
# Horizontal: S (X = 0 m) -> N (X = 4,990 m), matching Martinius et al. (2012)
nx = 500          # 500 traces * 10 m = 5,000 m lateral extent
nz = 650          # 650 samples * 1.0 m = 650 m TD (keeps Basement inside grid!)
dx = 10.0         # Trace spacing (m)
dz = 1.0          # Depth sampling (m)

x = np.arange(nx) * dx
z = np.arange(nz) * dz
X, Z = np.meshgrid(x, z)
U = X / (nx * dx) # Normalized lateral position: 0.0 (South) to 1.0 (North)

# Facies IDs (combining Overburden + Martinius et al. 2012 + Basement):
# 0: Mudstone / Shale (Overburden Mesa/Las Piedras, Freites Seal, Floodplain, Clay Plug)
# 1: Crevasse Splay / Overburden Sand
# 2: Point Bar (Inclined Heterolithic Stratification / moderate reservoir)
# 3: Channel Fill (Clean Heavy Oil Sand — primary fluvial/distributary pay)
# 4: Mouth Bar (Clean Delta-Front Heavy Oil Sand — good deltaic pay)
# 5: Coal / Lignite Seams
# 6: Cretaceous / Cambrian Basement
FACIES_NAMES = {
    0: "Mudstone / Shale",
    1: "Crevasse / Overburden Sand",
    2: "Point Bar (IHS)",
    3: "Channel Fill (Oil Sand)",
    4: "Mouth Bar (Oil Sand)",
    5: "Coal / Lignite",
    6: "Cretaceous/Cambrian Basement",
}

facies = np.zeros((nz, nx), dtype=int)

# Subtle northward regional dip (~0.5 deg) + gentle drape (keeps full Oficina 0–650 m inside grid)
dip = 0.008 * X + 2.5 * np.sin(X / 650.0)

# Helper: convert diagram depth in feet (positive downwards: 800 to 1600 ft) + dip -> meters
def d_ft(ft_val):
    return ft_val * FT_TO_M + dip

# ==========================================
# 2. STRATIGRAPHIC FRAMEWORK & FACIES BUILDER (0 m TO 650 m)
# ==========================================
# --- A. Overburden above Oficina Formation (0 m to Top Oficina -800 ft / ~244 m) ---
z_freites_top = 180.0 + 0.5 * dip
z_oficina_top = d_ft(800.0)    # ~243.8 m + dip (Top Zone A1)
z_delta_fluv  = d_ft(1300.0)   # ~396.2 m + dip (Deltaic / Fluvial MFS boundary)
z_base_ofic   = d_ft(1600.0) + 3.0 * np.cos(X / 420.0)  # ~487.7 m + dip + undulations

# Shallow Mesa & Las Piedras discontinuous overburden sands (0 to ~180 m)
overburden_sands = (Z < z_freites_top) & (
    (np.sin(Z / 12.0 + 0.0022 * X) > 0.30) |
    ((Z < 95.0) & (np.sin(Z / 9.0 - 0.0015 * X + 1.0) > 0.45))
)
facies[overburden_sands] = 1

# Freites Formation regional marine shale seal (180 m to Top Oficina ~244 m): stays Facies = 0

# --- Geometry Helpers in (u_norm [0..1], depth_ft [800..1600]) coordinates ---
def add_channel(u_start, u_end, top_ft, thick_ft, facies_id=3, asymmetry=0.15, power=1.35, clay_plug_u=None):
    """Concave-up erosional channel fill body in normalized (u, ft) coordinates."""
    u_c = 0.5 * (u_start + u_end)
    half_w = 0.5 * (u_end - u_start)
    uu = (U - u_c) / (half_w + 1e-9)
    in_w = np.abs(uu) <= 1.0
    uu_s = np.clip(uu + asymmetry * (1.0 - uu**2), -1.0, 1.0)
    z_top = d_ft(top_ft)
    incision = (thick_ft * FT_TO_M) * np.maximum(0.0, 1.0 - uu_s**2) ** power
    z_bot = z_top + incision
    mask = in_w & (Z >= z_top) & (Z <= z_bot)
    facies[mask] = facies_id

    if clay_plug_u is not None:
        plug_half_w = 0.032
        up = (U - clay_plug_u) / plug_half_w
        plug_mask = (
            (np.abs(up) <= 1.0)
            & mask
            & (Z <= z_top + 0.92 * incision * np.maximum(0.0, 1.0 - up**2))
        )
        facies[plug_mask] = 0

def add_mouth_bar(u_start, u_end, base_ft, thick_ft, flat_base=True, facies_id=4):
    """Convex-upward delta-front mouth bar lobe."""
    u_c = 0.5 * (u_start + u_end)
    half_w = 0.5 * (u_end - u_start)
    uu = (U - u_c) / (half_w + 1e-9)
    in_w = np.abs(uu) <= 1.0
    dome = (thick_ft * FT_TO_M) * np.maximum(0.0, 1.0 - uu**2) ** 0.75
    z_bot = d_ft(base_ft)
    if flat_base:
        z_top = z_bot - dome
    else:
        z_top = z_bot - 0.75 * dome
        z_bot = z_bot + 0.25 * dome
    mask = in_w & (Z >= z_top) & (Z <= z_bot)
    facies[mask] = facies_id

def add_point_bar(u_start, u_end, mid_ft, thick_ft, dip_dir=1.0, ihs=True):
    """Lensoid point bar with optional inclined lateral accretion (IHS) shale baffles."""
    u_c = 0.5 * (u_start + u_end)
    half_w = 0.5 * (u_end - u_start)
    uu = (U - u_c) / (half_w + 1e-9)
    in_w = np.abs(uu) <= 1.0
    h_half = 0.5 * (thick_ft * FT_TO_M) * np.maximum(0.0, 1.0 - uu**2) ** 0.9
    z_mid = d_ft(mid_ft)
    z_top = z_mid - h_half
    z_bot = z_mid + h_half
    mask = in_w & (Z >= z_top) & (Z <= z_bot)
    facies[mask] = 2

    if ihs:
        # Thin inclined mudstone lateral accretion drapes (visible in Martinius diagram)
        phase = np.sin(2.0 * np.pi * (dip_dir * uu * 2.2 + (Z - z_mid) / 9.0))
        baffle = mask & (phase > 0.87)
        facies[baffle] = 0

def add_crevasse(u_start, u_end, mid_ft, thick_ft, fingers=2):
    """Thin tabular crevasse splay sheet with slight interfingering taper."""
    u_c = 0.5 * (u_start + u_end)
    half_w = 0.5 * (u_end - u_start)
    uu = (U - u_c) / (half_w + 1e-9)
    in_w = np.abs(uu) <= 1.0
    taper = np.maximum(0.0, 1.0 - np.abs(uu) ** 1.6)
    ripple = 1.0 + 0.18 * np.sin(fingers * np.pi * uu)
    h_half = 0.5 * (thick_ft * FT_TO_M) * taper * ripple
    z_mid = d_ft(mid_ft)
    mask = in_w & (Z >= z_mid - h_half) & (Z <= z_mid + h_half)
    facies[mask] = 1

def add_coal(u_start, u_end, depth_ft, thick_m=2.0):
    """Thin organic coal / lignite seam."""
    z_c = d_ft(depth_ft)
    mask = (U >= u_start) & (U <= u_end) & (Z >= z_c) & (Z <= z_c + thick_m)
    facies[mask] = 5

# --- B. Oficina Formation Deltaic Zones (-800 to -1300 ft / 244 to 396 m) ---
# Zone A1 / B2 (upper): 800 - 910 ft
add_mouth_bar(0.00, 0.25, base_ft=860, thick_ft=42, flat_base=False)
add_point_bar(0.43, 0.86, mid_ft=865, thick_ft=68, dip_dir=1.0, ihs=True)

# Zone B1: 910 - 965 ft
add_crevasse(0.05, 0.34, mid_ft=932, thick_ft=18, fingers=2)
add_point_bar(0.32, 0.63, mid_ft=948, thick_ft=40, dip_dir=-1.0, ihs=True)
add_coal(0.64, 0.90, depth_ft=932, thick_m=2.5)

# Zone B2 (lower): 965 - 1030 ft
add_point_bar(0.00, 0.34, mid_ft=1005, thick_ft=44, dip_dir=1.0, ihs=True)
add_coal(0.36, 0.70, depth_ft=998, thick_m=2.5)
add_point_bar(0.67, 1.00, mid_ft=995, thick_ft=36, dip_dir=-1.0, ihs=True)

# Zone C1: 1030 - 1135 ft (Crevasse wings + central channel + twin mouth bars)
add_crevasse(0.22, 0.86, mid_ft=1092, thick_ft=24, fingers=4)
add_crevasse(0.30, 0.78, mid_ft=1108, thick_ft=18, fingers=3)
add_channel(0.45, 0.58, top_ft=1088, thick_ft=40, facies_id=3, asymmetry=0.0)
add_mouth_bar(0.39, 0.53, base_ft=1088, thick_ft=24, flat_base=True)
add_mouth_bar(0.53, 0.65, base_ft=1088, thick_ft=24, flat_base=True)

# Zone C2: 1135 - 1300 ft (Interfingering crevasse + S-C channels + large N mouth bar)
add_crevasse(0.08, 0.99, mid_ft=1185, thick_ft=26, fingers=5)
add_crevasse(0.20, 0.80, mid_ft=1215, thick_ft=28, fingers=4)
add_crevasse(0.05, 0.70, mid_ft=1248, thick_ft=22, fingers=3)
# Stacked South-Central Channel Fills
add_channel(0.16, 0.45, top_ft=1195, thick_ft=58, facies_id=3, asymmetry=0.18)
add_channel(0.11, 0.43, top_ft=1255, thick_ft=48, facies_id=3, asymmetry=-0.12)
# North prominent dome-shaped Mouth Bar overlying small Channel Fill
add_channel(0.75, 0.89, top_ft=1238, thick_ft=38, facies_id=3, asymmetry=0.05)
add_mouth_bar(0.68, 0.93, base_ft=1240, thick_ft=78, flat_base=True)

# --- C. Oficina Formation Fluvial Zones (-1300 to -1600 ft / 396 to 488 m) ---
# Zone D1D2: 1300 - 1400 ft
add_point_bar(0.00, 0.34, mid_ft=1340, thick_ft=38, dip_dir=1.0, ihs=True)
add_point_bar(0.76, 0.96, mid_ft=1332, thick_ft=32, dip_dir=-1.0, ihs=True)
add_channel(0.25, 0.72, top_ft=1312, thick_ft=34, facies_id=3, asymmetry=0.10)
add_channel(0.38, 0.67, top_ft=1338, thick_ft=34, facies_id=3, asymmetry=-0.15)
add_channel(0.00, 0.31, top_ft=1365, thick_ft=40, facies_id=3, asymmetry=0.15)
add_channel(0.22, 0.56, top_ft=1368, thick_ft=40, facies_id=3, asymmetry=-0.10)
add_channel(0.50, 0.99, top_ft=1362, thick_ft=42, facies_id=3, asymmetry=0.12)

# Zone D3: 1400 - 1465 ft (amalgamated fluvial channels above red unconformity)
add_channel(0.00, 0.38, top_ft=1402, thick_ft=54, facies_id=3, asymmetry=-0.12)
add_channel(0.25, 0.62, top_ft=1398, thick_ft=52, facies_id=3, asymmetry=0.10)
add_channel(0.56, 0.99, top_ft=1400, thick_ft=56, facies_id=3, asymmetry=-0.15)
add_channel(0.08, 0.42, top_ft=1428, thick_ft=42, facies_id=3, asymmetry=0.12)
add_channel(0.45, 0.88, top_ft=1426, thick_ft=42, facies_id=3, asymmetry=-0.10)

# Zone E1: 1465 - 1540 ft (multi-story amalgamated fluvial channels)
add_channel(0.00, 0.36, top_ft=1464, thick_ft=62, facies_id=3, asymmetry=0.15)
add_channel(0.22, 0.64, top_ft=1462, thick_ft=66, facies_id=3, asymmetry=-0.12)
add_channel(0.54, 0.99, top_ft=1465, thick_ft=64, facies_id=3, asymmetry=0.14)
add_channel(0.03, 0.52, top_ft=1498, thick_ft=52, facies_id=3, asymmetry=-0.10)
add_channel(0.48, 0.98, top_ft=1496, thick_ft=54, facies_id=3, asymmetry=0.10)

# Zone E2: 1540 - 1600 ft (basal fluvial channels resting on Base Oficina)
add_channel(0.00, 0.42, top_ft=1538, thick_ft=62, facies_id=3, asymmetry=0.08)
add_channel(0.32, 0.72, top_ft=1542, thick_ft=58, facies_id=3, asymmetry=-0.10)
add_channel(0.62, 1.00, top_ft=1536, thick_ft=64, facies_id=3, asymmetry=0.12)

# Local abandoned clay plugs in inter-channel mudstone corridors (realistic fluvial bypass)
# These correspond to our 2 non-commercial ("BAD") well corridors:
#   - u ~ 0.125 (X = 620 m): mudstone-dominated South margin + fluvial clay plugs
#   - u ~ 0.660 (X = 3300 m): inter-mouth-bar mud/coal corridor + fluvial clay plugs
for u_plug in [0.125, 0.660]:
    up_w = 0.036
    up = (U - u_plug) / up_w
    in_plug_x = np.abs(up) <= 1.0
    # Abandonment clay-plug mud fill in D1D2–E2 (leaves thin basal sand stringers so wells test low-NTG)
    for top_f, bot_f in [(1360, 1412), (1418, 1468), (1474, 1540), (1546, 1595)]:
        zt = d_ft(top_f)
        zb = d_ft(bot_f)
        z_curve_bot = zt + (zb - zt) * np.maximum(0.0, 1.0 - 0.65 * up**2)
        plug_mask = in_plug_x & (Z >= zt) & (Z <= z_curve_bot)
        facies[plug_mask] = 0

# Ensure Mudstone/Shale in Freites seal above Top Oficina stays clean shale
facies[(Z >= z_freites_top) & (Z < z_oficina_top)] = 0

# --- D. Cretaceous / Cambrian Basement (Base Oficina ~1600 ft / ~488 m to 650 m TD) ---
facies[Z >= z_base_ofic] = 6

# Key Stratigraphic Surfaces for plotting (matching Martinius et al. 2012)
mfs_surfaces_ft = [800.0, 910.0, 1025.0, 1130.0, 1300.0]   # Blue MFS lines
unconf_surfaces_ft = [1398.0, 1464.0, 1538.0]              # Red wavy unconformities

# ==========================================
# 3. ROCK PHYSICS: PHI, SW, RHOB, NPHI, RT, VP, VS & LFM STARTING MODELS
# ==========================================
np.random.seed(42)

rho_quartz = 2.65
rho_clay   = 2.58
rho_water  = 1.002
rho_hoil   = 1.016   # ~7.8 API extra-heavy oil (Orinoco Belt)

phi = 0.28 * np.exp(-Z / 2200.0)
sw  = np.ones_like(X)

# Facies-specific porosity & water saturation
phi[facies == 0] = 0.20 * np.exp(-Z[facies == 0] / 2500.0)   # Mudstone/Shale
sw[facies == 0]  = 1.00

phi[facies == 1] = 0.22                                        # Crevasse / Overburden sand
sw[facies == 1]  = np.where(Z[facies == 1] < z_oficina_top[facies == 1], 1.00, 0.58)

phi[facies == 2] = 0.26                                        # Point Bar (IHS)
sw[facies == 2]  = 0.35

phi[facies == 3] = 0.31                                        # Channel Fill (clean oil sand)
sw[facies == 3]  = 0.15

phi[facies == 4] = 0.29                                        # Mouth Bar (clean deltaic oil sand)
sw[facies == 4]  = 0.20

phi[facies == 5] = 0.08                                        # Coal / Lignite
sw[facies == 5]  = 1.00

phi[facies == 6] = 0.02                                        # Cretaceous/Cambrian Basement
sw[facies == 6]  = 1.00

# Bulk density (g/cc)
rho_fluid = sw * rho_water + (1.0 - sw) * rho_hoil
rho_matrix = np.where(facies == 0, rho_clay, rho_quartz)
rho = (1.0 - phi) * rho_matrix + phi * rho_fluid
rho[facies == 5] = 1.38
rho[facies == 6] = 2.68

# Neutron Porosity (NPHI, v/v) — classic shale/coal elevated, sand matches phi
nphi = phi.copy()
nphi[facies == 0] = phi[facies == 0] + 0.14   # Clay bound water effect
nphi[facies == 1] = phi[facies == 1] + 0.04
nphi[facies == 2] = phi[facies == 2] + 0.02
nphi[facies == 5] = 0.52                      # High hydrogen index in coal
nphi[facies == 6] = 0.03

# Deep Resistivity (RT, ohm.m) via Archie approximation (high in heavy oil pay!)
rw = 0.18
rt = np.clip(rw / ((phi ** 1.9 + 1e-4) * (sw ** 2.0 + 1e-3)), 1.0, 2000.0)
rt[facies == 0] = 3.5
rt[facies == 5] = 120.0
rt[facies == 6] = 850.0

# P-wave Velocity (Vp, m/s)
vp = 1650.0 + 1.15 * Z
vp[facies == 1] += 130.0
vp[facies == 2] += 250.0
vp[facies == 3] += 370.0
vp[facies == 4] += 320.0
vp[facies == 5] = 1750.0
vp[facies == 6] = 5200.0 + 0.5 * (Z[facies == 6] - z_base_ofic[facies == 6])

# Correlated geological noise
noise = gaussian_filter(np.random.randn(nz, nx), sigma=(1.5, 3.0), mode="nearest")
noise /= np.std(noise)
vp  *= (1.0 + 0.020 * noise)
rho *= (1.0 + 0.011 * noise)
nphi = np.clip(nphi + 0.012 * noise, 0.01, 0.65)
rt   = np.clip(rt * np.exp(0.18 * noise), 1.0, 2000.0)

# Castagna & Greenberg-Castagna Shear Velocity (Vs, m/s)
vp_kms = vp / 1000.0
vs_kms = np.zeros_like(vp_kms)

# 0: Mudstone/Shale -> Castagna (1985) Mudrock Line
vs_kms[facies == 0] = 0.8621 * vp_kms[facies == 0] - 1.1724

# 1: Crevasse / Overburden Sand (Vsh = 0.35) -> Greenberg-Castagna VRH mix
def vrh_mix(vp_arr, vsh):
    vs_sh = 0.8621 * vp_arr - 1.1724
    vs_sd = 0.8042 * vp_arr - 0.8559
    return 0.5 * ((vsh * vs_sh + (1.0 - vsh) * vs_sd) + 1.0 / (vsh / vs_sh + (1.0 - vsh) / vs_sd))

vs_kms[facies == 1] = vrh_mix(vp_kms[facies == 1], vsh=0.35)
# 2: Point Bar (IHS, Vsh = 0.25) -> Greenberg-Castagna VRH mix
vs_kms[facies == 2] = vrh_mix(vp_kms[facies == 2], vsh=0.25)
# 3: Channel Fill (Clean Heavy Oil Sand, So = 85%) -> Bitumen-stiffened trend
vs_kms[facies == 3] = 0.8350 * vp_kms[facies == 3] - 0.8200
# 4: Mouth Bar (Clean Deltaic Oil Sand, So = 80%) -> Bitumen-stiffened trend
vs_kms[facies == 4] = 0.8250 * vp_kms[facies == 4] - 0.8300
# 5: Coal / Lignite
vs_kms[facies == 5] = 0.5200 * vp_kms[facies == 5] - 0.1000
# 6: Cretaceous/Cambrian Basement
vs_kms[facies == 6] = 0.5800 * vp_kms[facies == 6] - 0.0500

vs = np.maximum(vs_kms * 1000.0, 450.0)
vs *= (1.0 + 0.012 * gaussian_filter(np.random.randn(nz, nx), sigma=(1.5, 3.0), mode="nearest"))

# Smooth Low-Frequency Starting Models (Vp0, Vs0, Rho0)
vp_start_depth  = gaussian_filter(vp,  sigma=(30.0, 35.0), mode="nearest")
vs_start_depth  = gaussian_filter(vs,  sigma=(30.0, 35.0), mode="nearest")
rho_start_depth = gaussian_filter(rho, sigma=(30.0, 35.0), mode="nearest")

# ==========================================
# 4. DEFINE & PERFORATE 5 WELLS (3 GOOD, 2 BAD)
# ==========================================
wells = [
    {"name": "Well_B1_South_Shale",     "wx": 620.0,  "type": "BAD",  "color": "#e74c3c", "label": "B1"},
    {"name": "Well_G1_South_Channels",  "wx": 1450.0, "type": "GOOD", "color": "#00e676", "label": "G1"},
    {"name": "Well_G2_Central_Complex", "wx": 2500.0, "type": "GOOD", "color": "#00e676", "label": "G2"},
    {"name": "Well_B2_Mud_Coal",        "wx": 3300.0, "type": "BAD",  "color": "#e74c3c", "label": "B2"},
    {"name": "Well_G3_North_MouthBar",  "wx": 4050.0, "type": "GOOD", "color": "#00e676", "label": "G3"},
]

# Compute exact reservoir summary inside the Oficina interval (Top A1 to Base Oficina)
gr_map = {0: 108.0, 1: 68.0, 2: 46.0, 3: 24.0, 4: 29.0, 5: 16.0, 6: 48.0}
wy_2d_line = 1000.0

well_summaries = []
well_logs = {}

for w in wells:
    ix = int(round(w["wx"] / dx))
    w["ix"] = ix
    fac_w = facies[:, ix]
    gr_w = np.clip(
        np.array([gr_map[f] for f in fac_w]) + 4.0 * np.random.randn(nz),
        10.0, 150.0
    )

    in_oficina = (z >= z_oficina_top[0, ix]) & (z < z_base_ofic[0, ix])
    # Pay definition: clean oil-bearing reservoir facies (Point Bar=2, Channel=3, Mouth Bar=4) with Sw <= 0.45 & GR <= 60
    pay_mask = in_oficina & np.isin(fac_w, [2, 3, 4]) & (sw[:, ix] <= 0.45)
    # Perforation mask: contiguous perforated intervals in pay zones >= 3 m thick
    perf_mask = np.zeros(nz, dtype=int)
    idx_pay = np.where(pay_mask)[0]
    if len(idx_pay) > 0:
        splits = np.where(np.diff(idx_pay) > 2)[0] + 1
        for grp in np.split(idx_pay, splits):
            if len(grp) >= 3:
                perf_mask[grp] = 1

    gross_m = float(np.sum(in_oficina) * dz)
    net_pay_m = float(np.sum(pay_mask) * dz)
    perf_m = float(np.sum(perf_mask) * dz)
    ntg = net_pay_m / gross_m if gross_m > 0 else 0.0
    avg_phi = float(np.mean(phi[pay_mask, ix])) if net_pay_m > 0 else 0.0
    avg_sw  = float(np.mean(sw[pay_mask, ix]))  if net_pay_m > 0 else 1.0
    avg_rt  = float(np.mean(rt[pay_mask, ix]))  if net_pay_m > 0 else 0.0
    coal_m  = float(np.sum(in_oficina & (fac_w == 5)) * dz)
    shale_m = float(np.sum(in_oficina & (fac_w == 0)) * dz)

    well_summaries.append({
        "Well": w["name"],
        "Label": w["label"],
        "Class": w["type"],
        "X_m": w["wx"],
        "Trace": ix + 1,
        "Top_Oficina_m": round(float(z_oficina_top[0, ix]), 1),
        "Base_Oficina_m": round(float(z_base_ofic[0, ix]), 1),
        "Gross_m": round(gross_m, 1),
        "Net_Pay_m": round(net_pay_m, 1),
        "Perforated_m": round(perf_m, 1),
        "NTG_pct": round(100.0 * ntg, 1),
        "Avg_Phi": round(avg_phi, 3),
        "Avg_Sw": round(avg_sw, 3),
        "Avg_Rt_ohmm": round(avg_rt, 1),
        "Shale_m": round(shale_m, 1),
        "Coal_m": round(coal_m, 1),
    })

    well_logs[w["name"]] = {
        "gr": gr_w,
        "perf": perf_mask,
        "pay": pay_mask.astype(int),
        "fac": fac_w,
    }

df_wells = pd.DataFrame(well_summaries)
df_wells.to_csv(os.path.join(OUT_DIR, "oficina_5wells_summary.csv"), index=False)
print("\n=== 5-WELL RESERVOIR SUMMARY (OFICINA FORMATION) ===")
print(df_wells[["Label", "Well", "Class", "X_m", "Gross_m", "Net_Pay_m", "Perforated_m", "NTG_pct", "Avg_Phi", "Avg_Sw", "Shale_m", "Coal_m"]].to_string(index=False))

# ==========================================
# 5. DEPTH-TO-TIME, SYNTHETIC SEISMIC & AVO (A, B, A+B)
# ==========================================
dt = 0.001   # 1 ms sample interval
nt = 700     # 700 ms TWT record length (comfortably covers 0 m to 650 m TD incl. basement!)
t_axis = np.arange(nt) * dt

twt_grid = 2.0 * np.cumsum(dz / vp, axis=0)
ai_depth = vp * rho

def ricker(f0, length=0.128, dt=0.001):
    t = np.arange(-length / 2, length / 2, dt)
    return (1.0 - 2.0 * (np.pi**2) * (f0**2) * (t**2)) * np.exp(-(np.pi**2) * (f0**2) * (t**2))

def custom_cwt_morlet(trace, fs, freqs, w=6.0):
    n = len(trace)
    n_fft = 1 << (2 * n - 1).bit_length()
    trace_fft = np.fft.fft(trace, n=n_fft)
    freq_bins = np.fft.fftfreq(n_fft, d=1.0 / fs)
    cwt_out = np.zeros((len(freqs), n))
    for idx, f0 in enumerate(freqs):
        sigma_f = f0 / w
        wavelet_fft = np.exp(-0.5 * ((freq_bins - f0) / sigma_f) ** 2)
        wavelet_fft[freq_bins <= 0] = 0.0
        wavelet_fft *= np.sqrt(f0)
        conv = np.fft.ifft(trace_fft * wavelet_fft)[:n]
        cwt_out[idx, :] = np.abs(conv)
    return cwt_out

wavelet = ricker(f0=42.0, dt=dt)

seismic = np.zeros((nt, nx))
avo_A = np.zeros((nt, nx))
avo_B = np.zeros((nt, nx))
avo_C = np.zeros((nt, nx))
vp_start_time = np.zeros((nt, nx))
vs_start_time = np.zeros((nt, nx))
rho_start_time = np.zeros((nt, nx))

for i in range(nx):
    ai_time = np.interp(t_axis, twt_grid[:, i], ai_depth[:, i])
    vp_t    = np.interp(t_axis, twt_grid[:, i], vp[:, i])
    vs_t    = np.interp(t_axis, twt_grid[:, i], vs[:, i])
    rho_t   = np.interp(t_axis, twt_grid[:, i], rho[:, i])

    vp_start_time[:, i]  = np.interp(t_axis, twt_grid[:, i], vp_start_depth[:, i])
    vs_start_time[:, i]  = np.interp(t_axis, twt_grid[:, i], vs_start_depth[:, i])
    rho_start_time[:, i] = np.interp(t_axis, twt_grid[:, i], rho_start_depth[:, i])

    rc = np.append((ai_time[1:] - ai_time[:-1]) / (ai_time[1:] + ai_time[:-1]), 0.0)
    seismic[:, i] = np.convolve(rc, wavelet, mode="same")

    # Shuey 3-term AVO Intercept (A), Gradient (B), and Curvature (C)
    # R(theta) = A + B*sin^2(theta) + C*sin^2(theta)*tan^2(theta)
    # Note: A - C = 0.5 * (drho / rho_bar) isolates the pure density reflectivity!
    dvp  = vp_t[1:] - vp_t[:-1]
    dvs  = vs_t[1:] - vs_t[:-1]
    drho = rho_t[1:] - rho_t[:-1]
    vp_bar  = 0.5 * (vp_t[1:] + vp_t[:-1])
    vs_bar  = 0.5 * (vs_t[1:] + vs_t[:-1])
    rho_bar = 0.5 * (rho_t[1:] + rho_t[:-1])

    r_A = np.append(0.5 * (dvp / vp_bar + drho / rho_bar), 0.0)
    r_B = np.append(
        0.5 * (dvp / vp_bar) - 2.0 * ((vs_bar / vp_bar) ** 2) * (drho / rho_bar + 2.0 * (dvs / vs_bar)),
        0.0
    )
    r_C = np.append(0.5 * (dvp / vp_bar), 0.0)

    avo_A[:, i] = np.convolve(r_A, wavelet, mode="same")
    avo_B[:, i] = np.convolve(r_B, wavelet, mode="same")
    avo_C[:, i] = np.convolve(r_C, wavelet, mode="same")

seismic += 0.05 * np.std(seismic) * np.random.randn(nt, nx)
avo_A   += 0.04 * np.std(avo_A) * np.random.randn(nt, nx)
avo_B   += 0.07 * np.std(avo_B) * np.random.randn(nt, nx)
avo_C   += 0.06 * np.std(avo_C) * np.random.randn(nt, nx)
AplusB  = avo_A + avo_B
AminusC = avo_A - avo_C

# ==========================================
# 5B. ANGLE GATHERS & OFFSET GATHERS (AKI-RICHARDS)
# ==========================================
def aki_richards_rpp(vp1, vs1, rho1, vp2, vs2, rho2, theta_rad):
    vp_bar  = 0.5 * (vp1 + vp2)[:, None]
    vs_bar  = 0.5 * (vs1 + vs2)[:, None]
    rho_bar = 0.5 * (rho1 + rho2)[:, None]

    dvp  = (vp2 - vp1)[:, None]
    dvs  = (vs2 - vs1)[:, None]
    drho = (rho2 - rho1)[:, None]

    theta = theta_rad[None, :]
    sin_th = np.clip(np.sin(theta), -0.95, 0.95)
    tan_th = np.tan(np.arcsin(sin_th))

    term_vp  = 0.5 * (1.0 + tan_th**2) * (dvp / vp_bar)
    term_vs  = -4.0 * ((vs_bar / vp_bar) ** 2) * (sin_th**2) * (dvs / vs_bar)
    term_rho = 0.5 * (1.0 - 4.0 * ((vs_bar / vp_bar) ** 2) * (sin_th**2)) * (drho / rho_bar)
    return term_vp + term_vs + term_rho

angles_deg = np.arange(0, 40, 2, dtype=float)     # 0 to 38 deg, step 2 deg (20 traces)
angles_rad = np.deg2rad(angles_deg)
n_ang = len(angles_deg)

offsets_m = np.arange(0, 1501, 25, dtype=float)   # 0 to 1500 m, step 25 m (61 traces)
n_off = len(offsets_m)

angle_gathers      = np.zeros((nt, n_ang, nx), dtype=np.float32)
offset_gathers     = np.zeros((nt, n_off, nx), dtype=np.float32)
offset_gathers_nmo = np.zeros((nt, n_off, nx), dtype=np.float32)

noise_level = 0.03

for i in range(nx):
    vp_t  = np.interp(t_axis, twt_grid[:, i], vp[:, i])
    vs_t  = np.interp(t_axis, twt_grid[:, i], vs[:, i])
    rho_t = np.interp(t_axis, twt_grid[:, i], rho[:, i])

    # 1. Angle Gather
    rc_ang = np.zeros((nt, n_ang))
    rc_ang[:-1, :] = aki_richards_rpp(
        vp_t[:-1], vs_t[:-1], rho_t[:-1],
        vp_t[1:],  vs_t[1:],  rho_t[1:],
        angles_rad
    )
    for j in range(n_ang):
        angle_gathers[:, j, i] = np.convolve(rc_ang[:, j], wavelet, mode="same")

    # 2. Offset-to-Angle Mapping via Dix Vrms
    vrms_t  = np.sqrt(np.cumsum(vp_t**2) / np.arange(1, nt + 1))
    vp_int  = 0.5 * (vp_t[:-1] + vp_t[1:])[:, None]
    vrms_in = 0.5 * (vrms_t[:-1] + vrms_t[1:])[:, None]
    t0_in   = t_axis[:-1, None] + 1e-6
    h_in    = offsets_m[None, :]

    sin_theta = (h_in * vp_int) / (vrms_in**2 * np.sqrt(t0_in**2 + (h_in / vrms_in)**2))
    mute_mask = np.abs(sin_theta) > np.sin(np.deg2rad(50.0))
    theta_off = np.arcsin(np.clip(sin_theta, 0.0, np.sin(np.deg2rad(50.0))))

    vp_bar  = 0.5 * (vp_t[:-1] + vp_t[1:])[:, None]
    vs_bar  = 0.5 * (vs_t[:-1] + vs_t[1:])[:, None]
    rho_bar = 0.5 * (rho_t[:-1] + rho_t[1:])[:, None]
    dvp  = (vp_t[1:] - vp_t[:-1])[:, None]
    dvs  = (vs_t[1:] - vs_t[:-1])[:, None]
    drho = (rho_t[1:] - rho_t[:-1])[:, None]

    sin_th = np.sin(theta_off)
    tan_th = np.tan(theta_off)

    rc_off = np.zeros((nt, n_off))
    rc_off[:-1, :] = (
        0.5 * (1.0 + tan_th**2) * (dvp / vp_bar)
        - 4.0 * ((vs_bar / vp_bar) ** 2) * (sin_th**2) * (dvs / vs_bar)
        + 0.5 * (1.0 - 4.0 * ((vs_bar / vp_bar) ** 2) * (sin_th**2)) * (drho / rho_bar)
    )
    rc_off[:-1, :][mute_mask] = 0.0

    for j, h in enumerate(offsets_m):
        trace = np.convolve(rc_off[:, j], wavelet, mode="same")
        offset_gathers[:, j, i] = trace
        t_nmo = np.sqrt(t_axis**2 + (h / vrms_t)**2)
        offset_gathers_nmo[:, j, i] = np.interp(t_axis, t_nmo, trace, left=0.0, right=0.0)

angle_gathers      += noise_level * np.std(angle_gathers) * np.random.randn(*angle_gathers.shape)
offset_gathers     += noise_level * np.std(offset_gathers) * np.random.randn(*offset_gathers.shape)
offset_gathers_nmo += noise_level * np.std(offset_gathers_nmo) * np.random.randn(*offset_gathers_nmo.shape)

print(f"\nAngle gathers shape:  {angle_gathers.shape}  (nt, n_angles, nx)")
print(f"Offset gathers shape: {offset_gathers.shape} (nt, n_offsets, nx)")

# ==========================================
# 6. SPECTRAL DECOMPOSITION (CUSTOM MORLET CWT)
# ==========================================
fs = 1.0 / dt
freqs = np.array([10.0, 22.0, 70.0])
w_morlet = 2.5

spec_cubes    = np.zeros((len(freqs), nt, nx))
spec_cubesA   = np.zeros((len(freqs), nt, nx))
spec_cubesB   = np.zeros((len(freqs), nt, nx))
spec_cubesC   = np.zeros((len(freqs), nt, nx))
spec_cubesApB = np.zeros((len(freqs), nt, nx))
spec_cubesAmC = np.zeros((len(freqs), nt, nx))

for i in range(nx):
    spec_cubes[:, :, i]    = custom_cwt_morlet(seismic[:, i], fs=fs, freqs=freqs, w=w_morlet)
    spec_cubesA[:, :, i]   = custom_cwt_morlet(avo_A[:, i],   fs=fs, freqs=freqs, w=w_morlet)
    spec_cubesB[:, :, i]   = custom_cwt_morlet(avo_B[:, i],   fs=fs, freqs=freqs, w=w_morlet)
    spec_cubesC[:, :, i]   = custom_cwt_morlet(avo_C[:, i],   fs=fs, freqs=freqs, w=w_morlet)
    spec_cubesApB[:, :, i] = custom_cwt_morlet(AplusB[:, i],  fs=fs, freqs=freqs, w=w_morlet)
    spec_cubesAmC[:, :, i] = custom_cwt_morlet(AminusC[:, i], fs=fs, freqs=freqs, w=w_morlet)

rgb_image    = np.zeros((nt, nx, 3))
rgb_imageB   = np.zeros((nt, nx, 3))
rgb_imageApB = np.zeros((nt, nx, 3))
rgb_imageAmC = np.zeros((nt, nx, 3))

for idx in range(3):
    band    = np.sqrt(spec_cubes[idx])
    bandB   = np.sqrt(spec_cubesB[idx])
    bandApB = np.sqrt(spec_cubesApB[idx])  # Properly compressed (no **2 canceling sqrt)
    bandAmC = np.sqrt(spec_cubesAmC[idx])

    p_low, p_high       = np.percentile(band, [5, 99])
    p_lowB, p_highB     = np.percentile(bandB, [5, 99])
    p_lowApB, p_highApB = np.percentile(bandApB, [5, 99])
    p_lowAmC, p_highAmC = np.percentile(bandAmC, [5, 99])

    rgb_image[:, :, idx]    = (band - p_low) / (p_high - p_low + 1e-9)
    rgb_imageB[:, :, idx]   = (bandB - p_lowB) / (p_highB - p_lowB + 1e-9)
    rgb_imageApB[:, :, idx] = (bandApB - p_lowApB) / (p_highApB - p_lowApB + 1e-9)
    rgb_imageAmC[:, :, idx] = (bandAmC - p_lowAmC) / (p_highAmC - p_lowAmC + 1e-9)

rgb_image    = np.clip(rgb_image, 0, 1)
rgb_imageB   = np.clip(rgb_imageB, 0, 1)
rgb_imageApB = np.clip(rgb_imageApB, 0, 1)
rgb_imageAmC = np.clip(rgb_imageAmC, 0, 1)

# Dominant Tuning Frequency (Hz) computed on AVO A - C (density reflectivity)
weights = spec_cubesAmC ** 2
dom_freq = np.sum(weights * freqs[:, None, None], axis=0) / (np.sum(weights, axis=0) + 1e-6)
total_energy = np.sqrt(np.sum(weights, axis=0))
dom_freq_masked = np.ma.masked_where(total_energy < np.percentile(total_energy, 42), dom_freq)

# ==========================================
# 7. SEG-Y EXPORTERS (POST-STACK & PRE-STACK FOR OPENDTECT / HRS)
# ==========================================
def export_2d_segy(filename, data_2d, dt_sec, dx_m, line_num=1):
    nt_l, nx_l = data_2d.shape
    dt_us = int(round(dt_sec * 1e6))
    spec = segyio.spec()
    spec.format = 1
    spec.samples = np.arange(nt_l) * (dt_sec * 1000.0)
    spec.tracecount = nx_l

    with segyio.create(filename, spec) as f:
        f.text[0] = segyio.tools.create_text_header({
            1: f"2D SYNTHETIC OFICINA (MARTINIUS 2012) - {os.path.basename(filename)}",
            2: f"SAMPLE RATE: {dt_sec*1000:.1f} MS | TRACE SPACING: {dx_m:.1f} M",
            3: "BYTE 21-24: CDP / TRACE NUMBER | BYTE 73-76: X COORD (M)",
            4: "BYTE 181-184: CDP_X (M) | BYTE 185-188: CDP_Y (M)"
        })
        f.bin[segyio.BinField.Interval] = dt_us
        f.bin[segyio.BinField.Samples] = nt_l
        f.bin[segyio.BinField.Format] = 1
        f.bin[segyio.BinField.MeasurementSystem] = 1

        for i in range(nx_l):
            trace_idx = i + 1
            x_coord = int(round(i * dx_m))
            y_coord = int(round(wy_2d_line))
            f.trace[i] = data_2d[:, i].astype(np.float32)
            f.header[i] = {
                segyio.TraceField.TRACE_SEQUENCE_LINE: trace_idx,
                segyio.TraceField.TRACE_SEQUENCE_FILE: trace_idx,
                segyio.TraceField.FieldRecord: line_num,
                segyio.TraceField.TraceNumber: trace_idx,
                segyio.TraceField.CDP: trace_idx,
                segyio.TraceField.CDP_TRACE: 1,
                segyio.TraceField.TRACE_SAMPLE_COUNT: nt_l,
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: dt_us,
                segyio.TraceField.CoordinateUnits: 1,
                segyio.TraceField.SourceGroupScalar: 1,
                segyio.TraceField.SourceX: x_coord,
                segyio.TraceField.SourceY: y_coord,
                segyio.TraceField.GroupX: x_coord,
                segyio.TraceField.GroupY: y_coord,
                segyio.TraceField.CDP_X: x_coord,
                segyio.TraceField.CDP_Y: y_coord,
                segyio.TraceField.INLINE_3D: line_num,
                segyio.TraceField.CROSSLINE_3D: trace_idx,
            }
    print(f"Exported: {os.path.basename(filename)} ({nx_l} traces, {nt_l} samples)")

def write_2d_segy(filename, data_2d):
    spec = segyio.spec()
    spec.format = 1
    spec.samples = np.arange(nt) * (dt * 1000.0)
    spec.tracecount = nx

    wy_meters = int(round(wy_2d_line))
    with segyio.create(filename, spec) as f:
        f.text[0] = segyio.tools.create_text_header({
            1:  "C01 CLIENT: OFICINA FORMATION - MARTINIUS ET AL. (2012) MODEL",
            2:  f"C02 LINE: OFICINA_2D_SN  |  DOMAIN: TWT (0 - {nt} MS, DT = 1 MS)",
            3:  "C03 COORDINATE UNITS: METERS (DIRECT UNSCALED, SCALAR BYTES 71-72 = 1)",
            4:  "C04 TRACE RANGE: 1 TO 500  |  TRACE SPACING: 10 METERS (S TO N)",
            5:  "C05 X COORDINATE RANGE: 0 M (TRACE 1) TO 4990 M (TRACE 500)",
            6:  f"C06 Y COORDINATE: {wy_meters} M (CONSTANT ALONG 2D LINE)",
            7:  "C07 OVERBURDEN: 0 - 244 M | OFICINA: 244 - 488 M | BASEMENT: 488 - 650 M",
            8:  "C08 TRACE HEADER BYTE LOCATIONS (1-BASED SEG-Y REV 1):",
            9:  "C09   BYTES  21-24  : CDP / ENSEMBLE NUMBER (1 - 500)",
            10: "C10   BYTES  71-72  : COORDINATE SCALAR = 1 (DIRECT METERS)",
            11: "C11   BYTES 181-184 : CDP X IN METERS (0 - 4990)",
            12: "C12   BYTES 185-188 : CDP Y IN METERS (1000)",
            13: "C13 --------------------------------------------------------------------",
            14: "C14 PERFORATED WELLS (3 GOOD, 2 BAD):",
            15: "C15   Well_B1_South_Shale     : X =  620 M (BAD) ",
            16: "C16   Well_G1_South_Channels  : X = 1450 M (GOOD)",
            17: "C17   Well_G2_Central_Complex : X = 2500 M (GOOD)",
            18: "C18   Well_B2_Mud_Coal        : X = 3300 M (BAD) ",
            19: "C19   Well_G3_North_MouthBar  : X = 4050 M (GOOD)",
            20: "C20 END TEXTUAL HEADER"
        })
        f.bin[segyio.BinField.Interval] = int(round(dt * 1e6))
        f.bin[segyio.BinField.Samples] = nt
        f.bin[segyio.BinField.Format] = 1
        f.bin[segyio.BinField.MeasurementSystem] = 1

        for i in range(nx):
            f.trace[i] = data_2d[:, i].astype(np.float32)
            x_m = int(round(x[i]))
            f.header[i] = {
                segyio.TraceField.TRACE_SEQUENCE_LINE: i + 1,
                segyio.TraceField.TRACE_SEQUENCE_FILE: i + 1,
                segyio.TraceField.FieldRecord: 1,
                segyio.TraceField.TraceNumber: i + 1,
                segyio.TraceField.CDP: i + 1,
                segyio.TraceField.CDP_TRACE: 1,
                segyio.TraceField.TraceIdentificationCode: 1,
                segyio.TraceField.SourceGroupScalar: 1,
                segyio.TraceField.SourceX: x_m,
                segyio.TraceField.SourceY: wy_meters,
                segyio.TraceField.GroupX: x_m,
                segyio.TraceField.GroupY: wy_meters,
                segyio.TraceField.CDP_X: x_m,
                segyio.TraceField.CDP_Y: wy_meters,
                segyio.TraceField.TRACE_SAMPLE_COUNT: nt,
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: int(round(dt * 1e6)),
                segyio.TraceField.DelayRecordingTime: 0,
            }
    print(f"Exported: {os.path.basename(filename)}")

def export_prestack_segy_hrs(filename, gathers_3d, fold_axis, dt_sec, x_coords,
                             y_coord=1000.0, gather_type="ANGLE"):
    nt_l, n_fold, nx_l = gathers_3d.shape
    total_traces = nx_l * n_fold
    dt_us = int(round(dt_sec * 1e6))
    spec = segyio.spec()
    spec.format = 1
    spec.samples = np.arange(nt_l) * (dt_sec * 1000.0)
    spec.tracecount = total_traces
    unit_label = "DEG" if gather_type.upper() == "ANGLE" else "M"

    with segyio.create(filename, spec) as f:
        f.text[0] = segyio.tools.create_text_header({
            1: f"C01 2D PRE-STACK {gather_type.upper()} GATHERS - OFICINA (MARTINIUS 2012)",
            2: f"C02 SORT ORDER: CDP (PRIMARY) / {gather_type.upper()} (SECONDARY)",
            3: f"C03 SAMPLES: {nt_l} | DT: {dt_sec*1000:.2f} MS | FOLD: {n_fold}",
            4: f"C04 {gather_type.upper()} RANGE: {fold_axis[0]:.1f} TO {fold_axis[-1]:.1f} {unit_label}",
            5: "C05 BYTES 21-24: CDP | 25-28: TRACE | 37-40: OFFSET/ANGLE",
            6: "C06 BYTES 71-72: SCALAR=1 | 181-184: CDP_X | 185-188: CDP_Y",
            7: "C07 END TEXTUAL HEADER"
        })
        f.bin[segyio.BinField.Interval] = dt_us
        f.bin[segyio.BinField.Samples] = nt_l
        f.bin[segyio.BinField.Format] = 1
        f.bin[segyio.BinField.MeasurementSystem] = 1
        f.bin[segyio.BinField.SortingCode] = 2

        tr_idx = 0
        for i in range(nx_l):
            cdp_num = i + 1
            x_m = int(round(x_coords[i]))
            y_m = int(round(y_coord))
            for j in range(n_fold):
                val = int(round(fold_axis[j]))
                f.trace[tr_idx] = gathers_3d[:, j, i].astype(np.float32)
                f.header[tr_idx] = {
                    segyio.TraceField.TRACE_SEQUENCE_LINE: tr_idx + 1,
                    segyio.TraceField.TRACE_SEQUENCE_FILE: tr_idx + 1,
                    segyio.TraceField.FieldRecord: cdp_num,
                    segyio.TraceField.TraceNumber: j + 1,
                    segyio.TraceField.CDP: cdp_num,
                    segyio.TraceField.CDP_TRACE: j + 1,
                    segyio.TraceField.TraceIdentificationCode: 1,
                    segyio.TraceField.offset: val,
                    segyio.TraceField.SourceGroupScalar: 1,
                    segyio.TraceField.SourceX: x_m,
                    segyio.TraceField.SourceY: y_m,
                    segyio.TraceField.GroupX: x_m,
                    segyio.TraceField.GroupY: y_m,
                    segyio.TraceField.CDP_X: x_m,
                    segyio.TraceField.CDP_Y: y_m,
                    segyio.TraceField.TRACE_SAMPLE_COUNT: nt_l,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: dt_us,
                    segyio.TraceField.DelayRecordingTime: 0,
                }
                tr_idx += 1
    print(f"Exported: {os.path.basename(filename)} ({total_traces} traces)")

print("\n=== EXPORTING SEG-Y FILES ===")
export_prestack_segy_hrs(
    os.path.join(SEGY_DIR, "oficina_angle_gathers.sgy"), angle_gathers, angles_deg,
    dt_sec=dt, x_coords=x, y_coord=wy_2d_line, gather_type="ANGLE"
)
export_prestack_segy_hrs(
    os.path.join(SEGY_DIR, "oficina_offset_gathers.sgy"), offset_gathers, offsets_m,
    dt_sec=dt, x_coords=x, y_coord=wy_2d_line, gather_type="OFFSET"
)
export_prestack_segy_hrs(
    os.path.join(SEGY_DIR, "oficina_offset_gathers_nmo.sgy"), offset_gathers_nmo, offsets_m,
    dt_sec=dt, x_coords=x, y_coord=wy_2d_line, gather_type="OFFSET"
)

write_2d_segy(os.path.join(SEGY_DIR, "oficina_0_to_TD_seismic.sgy"), seismic)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_LFM_velocity.sgy"), vp_start_time)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_LFM_vsvelocity.sgy"), vs_start_time)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_LFM_density.sgy"), rho_start_time)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_AVO_Intercept_A.sgy"), avo_A)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_AVO_Gradient_B.sgy"), avo_B)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_AVO_Curvature_C.sgy"), avo_C)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_AVO_AplusB.sgy"), AplusB)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_AVO_AminusC.sgy"), AminusC)
write_2d_segy(os.path.join(SEGY_DIR, "oficina_dominant_freq.sgy"), dom_freq)

for idx, freq_hz in enumerate(freqs):
    write_2d_segy(
        os.path.join(SEGY_DIR, f"oficina_SpecDecon_{int(freq_hz)}Hz.sgy"),
        spec_cubesAmC[idx]
    )

# Save RGB cube cleanly as .npy (3-channel RGB cannot be stored in standard 1-channel 2D SEG-Y)
np.save(os.path.join(SEGY_DIR, "oficina_rgb_image_AmC.npy"), rgb_imageAmC.astype(np.float32))
print("Exported: oficina_rgb_image_AmC.npy (3-channel RGB blend of AVO A - C; use individual Hz SEG-Ys in OpendTect)")

# ==========================================
# 8. EXPORT ALL 5 WELLS TO LAS 2.0
# ==========================================
def write_las2_file(filename, well_name, well_class, wx, wy, z_arr, twt_ms, gr_arr,
                    rho_arr, nphi_arr, rt_arr, vp_arr, vs_arr, sw_arr, facies_arr, perf_arr):
    dtc = 304800.0 / vp_arr
    dts = 304800.0 / vs_arr
    ai  = vp_arr * rho_arr
    step = float(z_arr[1] - z_arr[0])

    header = f"""~Version Information
 VERS.                  2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0
 WRAP.                   NO : ONE LINE PER DEPTH STEP
~Well Information
 STRT.M            {float(z_arr[0]):8.2f} : START DEPTH
 STOP.M            {float(z_arr[-1]):8.2f} : STOP DEPTH
 STEP.M            {step:8.2f} : STEP
 NULL.              -999.25 : NULL VALUE
 COMP.          OFICINA_SIM : COMPANY
 WELL.    {well_name:<18} : WELL NAME ({well_class})
 FLD .       FAJA_ORINOCO   : FIELD
 LOC .          VENEZUELA   : LOCATION
 XCOORD.M          {wx:8.2f} : SURFACE X COORDINATE
 YCOORD.M          {wy:8.2f} : SURFACE Y COORDINATE
~Curve Information
 DEPT.M                     : 1  MEASURED DEPTH (M)
 TWT .MS                    : 2  TWO-WAY TRAVELTIME (MS)
 GR  .API                   : 3  GAMMA RAY (API)
 RHOB.G/CC                  : 4  BULK DENSITY (G/CC)
 NPHI.V/V                   : 5  NEUTRON POROSITY (V/V)
 RT  .OHMM                  : 6  DEEP RESISTIVITY (OHM.M)
 DTC .US/FT                 : 7  COMPRESSIONAL SONIC SLOWNESS (US/FT)
 DTS .US/FT                 : 8  SHEAR SONIC SLOWNESS (US/FT)
 VP  .M/S                   : 9  P-WAVE VELOCITY (M/S)
 VS  .M/S                   : 10 S-WAVE VELOCITY (M/S)
 AI  .G/CC*M/S              : 11 ACOUSTIC IMPEDANCE
 SW  .V/V                   : 12 WATER SATURATION (V/V)
 FAC .UNITLESS              : 13 LITHOFACIES CODE (0-6)
 PERF.FLAG                  : 14 PERFORATED PAY FLAG (1=PERF, 0=NO)
~Parameter Information
~Other
 Synthetic Oficina Formation (Martinius et al., 2012) Well Log | Class: {well_class}
~Ascii
"""
    with open(filename, "w") as f:
        f.write(header)
        for k in range(len(z_arr)):
            f.write(
                f"{z_arr[k]:9.2f} {twt_ms[k]:9.3f} {gr_arr[k]:8.2f} {rho_arr[k]:8.4f} "
                f"{nphi_arr[k]:7.3f} {rt_arr[k]:9.2f} {dtc[k]:8.2f} {dts[k]:8.2f} "
                f"{vp_arr[k]:8.2f} {vs_arr[k]:8.2f} {ai[k]:10.2f} {sw_arr[k]:7.3f} "
                f"{int(facies_arr[k]):4d} {int(perf_arr[k]):4d}\n"
            )
    print(f"Saved LAS 2.0: {os.path.basename(filename)}")

print("\n=== EXPORTING 5 WELL LAS 2.0 FILES ===")
for w in wells:
    ix = w["ix"]
    wl = well_logs[w["name"]]
    write_las2_file(
        filename=os.path.join(LAS_DIR, f"{w['name']}.las"),
        well_name=w["name"],
        well_class=w["type"],
        wx=w["wx"],
        wy=wy_2d_line,
        z_arr=z,
        twt_ms=twt_grid[:, ix] * 1000.0,
        gr_arr=wl["gr"],
        rho_arr=rho[:, ix],
        nphi_arr=nphi[:, ix],
        rt_arr=rt[:, ix],
        vp_arr=vp[:, ix],
        vs_arr=vs[:, ix],
        sw_arr=sw[:, ix],
        facies_arr=facies[:, ix],
        perf_arr=wl["perf"],
    )

# ==========================================
# 9. VISUALIZATION (ALL QC PLOTS SAVED AS HIGH-RES PNGs)
# ==========================================
# Geological palette closely matching Martinius et al. (2012)
geo_colors = [
    "#a8b89a",  # 0: Mudstone / Shale (sage olive)
    "#fbf09b",  # 1: Crevasse / Overburden Sand (pale yellow)
    "#d48a46",  # 2: Point Bar IHS (orange-brown)
    "#ffea00",  # 3: Channel Fill (bright yellow)
    "#82b1e6",  # 4: Mouth Bar (light blue)
    "#1a1a1a",  # 5: Coal / Lignite (black)
    "#0f8a5f",  # 6: Cretaceous/Cambrian Basement (dark teal-green)
]
cmap_geo = ListedColormap(geo_colors)
norm_geo = BoundaryNorm(np.arange(-0.5, 7.5, 1.0), cmap_geo.N)

x_min, x_max = float(x[0]), float(x[-1])
z_min, z_max = float(z[0]), float(z[-1])
t_ms = t_axis * 1000.0
t_max_ms = float(t_ms[-1])

def overlay_wells_depth(ax, show_perfs=True, y_label=18):
    for w in wells:
        ix = w["ix"]
        ax.axvline(w["wx"], color=w["color"], lw=1.6, ls="--" if w["type"] == "BAD" else "-", alpha=0.9, zorder=5)
        ax.text(
            w["wx"], y_label, f"{w['label']}\n({w['type']})",
            ha="center", va="top", fontsize=8, fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc=w["color"], ec="black", lw=0.7),
            zorder=6, clip_on=True
        )
        if show_perfs:
            perf_idx = np.where(well_logs[w["name"]]["perf"] == 1)[0]
            if len(perf_idx) > 0:
                ax.scatter(
                    np.full(len(perf_idx[::3]), w["wx"]), z[perf_idx[::3]],
                    s=10, color="#ff1744" if w["type"] == "BAD" else "#000000",
                    marker="_", linewidths=1.5, zorder=7
                )

def overlay_wells_time(ax, y_label=18):
    for w in wells:
        ax.axvline(w["wx"], color=w["color"], lw=1.4, ls="--" if w["type"] == "BAD" else "-", alpha=0.85, zorder=5)
        ax.text(
            w["wx"], y_label, f"{w['label']} ({w['type']})",
            ha="center", va="top", fontsize=7.5, fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.18", fc=w["color"], ec="black", lw=0.6),
            zorder=6, clip_on=True
        )

def overlay_horizons(ax):
    # Blue MFS lines
    for ft_mfs in mfs_surfaces_ft:
        ls = "--" if ft_mfs == 1300.0 else "-"
        ax.plot(x, d_ft(ft_mfs)[0, :], color="#1565c0", lw=1.4, ls=ls, alpha=0.9, zorder=4)
    # Red wavy unconformities
    for ft_u in unconf_surfaces_ft:
        wave = 2.0 * np.sin(x / 180.0 + ft_u)
        ax.plot(x, d_ft(ft_u)[0, :] + wave, color="#c62828", lw=1.3, alpha=0.9, zorder=4)
    # Base Oficina unconformity
    ax.plot(x, z_base_ofic[0, :], color="#004d40", lw=1.8, zorder=4)
    # Freites top
    ax.plot(x, z_freites_top[0, :], color="#37474f", lw=1.2, ls=":", zorder=4)

# --- PLOT 1: Full Facies Model (0–650 m) + Zoomed Oficina Reservoir (240–520 m) + Seismic ---
fig, axs = plt.subplots(1, 2, figsize=(17, 7.2), constrained_layout=True)

im0 = axs[0].imshow(
    facies, aspect="auto", extent=[x_min, x_max, z_max, z_min],
    cmap=cmap_geo, norm=norm_geo, interpolation="nearest"
)
overlay_horizons(axs[0])
overlay_wells_depth(axs[0], show_perfs=True)

# Right-hand secondary axis in feet for direct comparison with Martinius et al. (2012)
ax0_ft = axs[0].twinx()
ax0_ft.set_ylim(z_max / FT_TO_M, z_min / FT_TO_M)
ax0_ft.set_ylabel("Depth (ft)")

# Stratigraphic labels
axs[0].text(80, 95, "Mesa / Las Piedras\nOverburden", fontsize=8.5, fontweight="bold", color="#263238",
            bbox=dict(fc="white", alpha=0.75, ec="none", pad=2))
axs[0].text(80, 215, "Freites Seal", fontsize=8.5, fontweight="bold", color="#263238",
            bbox=dict(fc="white", alpha=0.75, ec="none", pad=2))
axs[0].text(4930, 325, "DELTAIC\n(500 ft)", ha="right", va="center", fontsize=8, fontweight="bold",
            color="#0d47a1", bbox=dict(fc="white", alpha=0.75, ec="#1565c0", lw=0.7, pad=2))
axs[0].text(4930, 448, "FLUVIAL\n(300 ft)", ha="right", va="center", fontsize=8, fontweight="bold",
            color="#b71c1c", bbox=dict(fc="white", alpha=0.75, ec="#c62828", lw=0.7, pad=2))
axs[0].text(3650, 595, "Cretaceous / Cambrian Basement", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white")

axs[0].set_title("1. Oficina Facies Model (0–650 m) with Overburden & 5 Wells (S → N)", fontsize=12, fontweight="bold")
axs[0].set_ylabel("Depth (m)")
axs[0].set_xlabel("Distance South → North (m)")

legend_handles = [Patch(facecolor=geo_colors[k], edgecolor="black", lw=0.5, label=FACIES_NAMES[k]) for k in range(7)]
legend_handles += [
    Line2D([0], [0], color="#1565c0", lw=1.6, label="MFS"),
    Line2D([0], [0], color="#c62828", lw=1.6, label="Unconformity"),
]
axs[0].legend(handles=legend_handles, loc="lower left", ncol=2, fontsize=7.5, framealpha=0.92)

im1 = axs[1].imshow(
    seismic, aspect="auto", extent=[x_min, x_max, t_max_ms, 0],
    cmap="seismic", vmin=-0.15, vmax=0.15
)
overlay_wells_time(axs[1])
axs[1].set_title("2. Synthetic Post-Stack Seismic (42 Hz Ricker, 0–700 ms TWT)", fontsize=12, fontweight="bold")
axs[1].set_ylabel("TWT (ms)")
axs[1].set_xlabel("Distance South → North (m)")
fig.colorbar(im1, ax=axs[1], label="Amplitude", shrink=0.88)

fig.savefig(os.path.join(PLOTS_DIR, "01_facies_and_seismic.png"), dpi=180)
plt.close(fig)

# --- PLOT 2: Facies (Zoomed Oficina Window) vs Martinius Zone Architecture ---
fig, ax = plt.subplots(figsize=(14, 6.2), constrained_layout=True)
ax.imshow(
    facies, aspect="auto", extent=[x_min, x_max, z_max, z_min],
    cmap=cmap_geo, norm=norm_geo, interpolation="nearest"
)
overlay_horizons(ax)
overlay_wells_depth(ax, show_perfs=True, y_label=230)

zone_labels = [
    (855, "A1 / B2"), (938, "B1"), (998, "B2"), (1080, "C1"),
    (1215, "C2"), (1350, "D1D2"), (1432, "D3"), (1502, "E1"), (1570, "E2")
]
for zft, ztxt in zone_labels:
    ax.text(80, zft * FT_TO_M + 10, ztxt, fontsize=8.5, fontweight="bold", color="#111111",
            va="center", bbox=dict(fc="white", alpha=0.78, ec="gray", lw=0.5, pad=1.5))

ax.set_ylim(560, 225)
ax_ft = ax.twinx()
ax_ft.set_ylim(560 / FT_TO_M, 225 / FT_TO_M)
ax_ft.set_ylabel("Depth (ft)")
ax.set_title("Oficina Formation Reservoir Architecture (Zoomed 225–545 m) — Perforations Marked", fontsize=12, fontweight="bold")
ax.set_ylabel("Depth (m)")
ax.set_xlabel("Distance South → North (m)")
ax.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=7.5, framealpha=0.92)
fig.savefig(os.path.join(PLOTS_DIR, "02_oficina_zoom_architecture.png"), dpi=180)
plt.close(fig)

# --- PLOT 3: 3-Panel Stack (Facies, Seismic, RGB Spectral Decomposition + Triangle Legend) ---
fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.5), constrained_layout=True)

im0 = axes[0].imshow(
    facies, aspect="auto", extent=[x_min, x_max, z_max, z_min],
    cmap=cmap_geo, norm=norm_geo, interpolation="nearest"
)
overlay_horizons(axes[0])
overlay_wells_depth(axes[0], show_perfs=False)
axes[0].set_title("1. Geological Facies Model (Overburden + Oficina Martinius 2012 + Basement)", fontweight="bold")
axes[0].set_ylabel("Depth (m)")
cbar0 = fig.colorbar(im0, ax=axes[0], ticks=np.arange(7))
cbar0.ax.set_yticklabels(["Mudstone", "Crevasse", "Point Bar", "Channel", "Mouth Bar", "Coal", "Basement"], fontsize=8)

im1 = axes[1].imshow(
    seismic, aspect="auto", extent=[x_min, x_max, t_max_ms, 0],
    cmap="seismic", vmin=-0.15, vmax=0.15
)
overlay_wells_time(axes[1])
axes[1].set_title("2. Synthetic Post-Stack Seismic (Note Strong Coal & Basement Reflections)", fontweight="bold")
axes[1].set_ylabel("TWT (ms)")
fig.colorbar(im1, ax=axes[1], label="Amplitude")

axes[2].imshow(rgb_imageAmC, aspect="auto", extent=[x_min, x_max, t_max_ms, 0])
overlay_wells_time(axes[2])
axes[2].set_title(
    f"3. Spectral Decomposition RGB Blend of AVO A − C (R: {int(freqs[0])} Hz | G: {int(freqs[1])} Hz | B: {int(freqs[2])} Hz)",
    fontweight="bold"
)
axes[2].set_xlabel("Lateral Distance South → North (m)")
axes[2].set_ylabel("TWT (ms)")

# Triangular RGB Legend
ax_inset = inset_axes(axes[2], width="16%", height="38%", loc="lower right", borderpad=1.1)
res = 200
gx, gy = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res))
h_tri = np.sqrt(3) / 2.0
w_b = gy / h_tri
w_g = gx - 0.5 * w_b
w_r = 1.0 - w_g - w_b
inside = (w_r >= -1e-3) & (w_g >= -1e-3) & (w_b >= -1e-3)
tri_rgb = np.zeros((res, res, 4))
max_w = np.maximum(np.maximum(w_r, w_g), np.maximum(w_b, 1e-6))
tri_rgb[inside, 0] = np.clip(w_r[inside] / max_w[inside], 0, 1)
tri_rgb[inside, 1] = np.clip(w_g[inside] / max_w[inside], 0, 1)
tri_rgb[inside, 2] = np.clip(w_b[inside] / max_w[inside], 0, 1)
tri_rgb[inside, 3] = 1.0
ax_inset.imshow(tri_rgb, origin="lower", extent=[0, 1, 0, 1])
ax_inset.plot([0, 1, 0.5, 0], [0, 0, h_tri, 0], color="white", lw=1.2)
ax_inset.text(0.5, h_tri + 0.04, f"{int(freqs[2])} Hz", color="white", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax_inset.text(-0.02, -0.04, f"{int(freqs[0])} Hz", color="#ff6666", ha="left", va="top", fontsize=7.5, fontweight="bold")
ax_inset.text(1.02, -0.04, f"{int(freqs[1])} Hz", color="#66ff66", ha="right", va="top", fontsize=7.5, fontweight="bold")
ax_inset.set_xlim(-0.15, 1.15)
ax_inset.set_ylim(-0.22, h_tri + 0.25)
ax_inset.axis("off")

fig.savefig(os.path.join(PLOTS_DIR, "03_facies_seismic_rgb.png"), dpi=180)
plt.close(fig)

# --- PLOT 4: Shuey 3-Term AVO (A, B, C, A+B, A-C) & Dominant Frequency ---
fig, axs = plt.subplots(2, 3, figsize=(17.5, 8.8), constrained_layout=True)

imA = axs[0, 0].imshow(avo_A, aspect="auto", extent=[x_min, x_max, t_max_ms, 0], cmap="seismic", vmin=-0.12, vmax=0.12)
overlay_wells_time(axs[0, 0], y_label=190)
axs[0, 0].set_title("AVO Intercept (A)")
axs[0, 0].set_ylabel("TWT (ms)")
fig.colorbar(imA, ax=axs[0, 0])

imB = axs[0, 1].imshow(avo_B, aspect="auto", extent=[x_min, x_max, t_max_ms, 0], cmap="seismic", vmin=-0.20, vmax=0.20)
overlay_wells_time(axs[0, 1], y_label=190)
axs[0, 1].set_title("AVO Gradient (B)")
fig.colorbar(imB, ax=axs[0, 1])

imC = axs[0, 2].imshow(avo_C, aspect="auto", extent=[x_min, x_max, t_max_ms, 0], cmap="seismic", vmin=-0.12, vmax=0.12)
overlay_wells_time(axs[0, 2], y_label=190)
axs[0, 2].set_title("AVO Curvature (C = ½ ΔVp/Vp)")
fig.colorbar(imC, ax=axs[0, 2])

imAB = axs[1, 0].imshow(AplusB, aspect="auto", extent=[x_min, x_max, t_max_ms, 0], cmap="seismic", vmin=-0.25, vmax=0.25)
overlay_wells_time(axs[1, 0], y_label=190)
axs[1, 0].set_title("AVO Attribute (A + B)")
axs[1, 0].set_xlabel("Distance (m)")
axs[1, 0].set_ylabel("TWT (ms)")
fig.colorbar(imAB, ax=axs[1, 0])

imAC = axs[1, 1].imshow(AminusC, aspect="auto", extent=[x_min, x_max, t_max_ms, 0], cmap="seismic", vmin=-0.10, vmax=0.10)
overlay_wells_time(axs[1, 1], y_label=190)
axs[1, 1].set_title("AVO Attribute (A − C ≈ ½ Δρ/ρ)")
axs[1, 1].set_xlabel("Distance (m)")
fig.colorbar(imAC, ax=axs[1, 1])

imDF = axs[1, 2].imshow(dom_freq_masked, aspect="auto", extent=[x_min, x_max, t_max_ms, 0],
                        cmap="turbo_r", vmin=freqs[0], vmax=freqs[-1])
axs[1, 2].set_facecolor("black")
overlay_wells_time(axs[1, 2], y_label=190)
axs[1, 2].set_title("Dominant Tuning Frequency (Hz)")
axs[1, 2].set_xlabel("Distance (m)")
fig.colorbar(imDF, ax=axs[1, 2], label="Hz")

for ax_ in axs.ravel():
    ax_.set_ylim(580, 180)

fig.savefig(os.path.join(PLOTS_DIR, "04_avo_and_dominant_freq.png"), dpi=180)
plt.close(fig)

# --- PLOT 5: Angle vs Offset Gathers QC (GOOD Well G2 vs BAD Well B2) ---
fig, axs = plt.subplots(2, 3, figsize=(15, 9), sharey=True, constrained_layout=True)
vlim = 0.15
compare_wells = [
    (wells[2], "GOOD Well G2 (2500 m) — Thick Stacked Channels & Mouth Bar"),
    (wells[3], "BAD Well B2 (3300 m) — Mudstone, Coals & Clay Plugs"),
]
for row, (w, subtitle) in enumerate(compare_wells):
    ix_w = w["ix"]
    axs[row, 0].imshow(
        angle_gathers[:, :, ix_w], aspect="auto",
        extent=[angles_deg[0], angles_deg[-1], t_max_ms, 0],
        cmap="seismic", vmin=-vlim, vmax=vlim
    )
    axs[row, 0].set_title(f"{subtitle}\nAngle Gather")
    axs[row, 0].set_ylabel("TWT (ms)")

    axs[row, 1].imshow(
        offset_gathers[:, :, ix_w], aspect="auto",
        extent=[offsets_m[0], offsets_m[-1], t_max_ms, 0],
        cmap="seismic", vmin=-vlim, vmax=vlim
    )
    axs[row, 1].set_title("Offset Gather (NMO-Corrected)")

    axs[row, 2].imshow(
        offset_gathers_nmo[:, :, ix_w], aspect="auto",
        extent=[offsets_m[0], offsets_m[-1], t_max_ms, 0],
        cmap="seismic", vmin=-vlim, vmax=vlim
    )
    axs[row, 2].set_title("Offset Gather (With NMO Moveout)")

for c in range(3):
    axs[1, c].set_xlabel(["Incidence Angle (deg)", "Offset (m)", "Offset (m)"][c])
axs[0, 0].set_ylim(540, 220)
fig.savefig(os.path.join(PLOTS_DIR, "05_prestack_gathers_qc.png"), dpi=180)
plt.close(fig)

# --- PLOT 6: 5-Well Log Correlation Panel (GR, Facies, Resistivity, RHOB/NPHI, Perfs) ---
fig, axes = plt.subplots(1, 5, figsize=(17, 8.2), sharey=True, constrained_layout=True)

for idx_w, w in enumerate(wells):
    ax = axes[idx_w]
    ix = w["ix"]
    wl = well_logs[w["name"]]
    row_s = df_wells.iloc[idx_w]

    # Left half: Facies track background (subtle)
    ax.imshow(
        wl["fac"][:, None], aspect="auto",
        extent=[0, 1, z_max, z_min], cmap=cmap_geo, norm=norm_geo,
        interpolation="nearest", alpha=0.88
    )

    # Overlay GR curve normalized to [0..1]
    gr_norm = (wl["gr"] - 0.0) / 150.0
    ax.plot(gr_norm, z, color="#1b5e20", lw=1.0, label="GR (0–150 API)")

    # Overlay RHOB (normalized 1.3–2.8 -> 0..1)
    rt_log = np.clip((np.log10(rt[:, ix]) - 0.0) / 3.2, 0, 1)
    ax.plot(rt_log, z, color="#b71c1c", lw=0.95, alpha=0.9, label="log10(Rt)")

    # Perforation ticks on right edge
    perf_z = z[wl["perf"] == 1]
    if len(perf_z) > 0:
        ax.scatter(np.full(len(perf_z[::2]), 0.96), perf_z[::2], s=14, marker="_",
                   color="black", lw=1.8, zorder=6, label="Perforations")

    # Top/Base Oficina horizontal markers
    ax.axhline(z_oficina_top[0, ix], color="#1565c0", lw=1.3, ls="-")
    ax.axhline(z_base_ofic[0, ix], color="#004d40", lw=1.5, ls="-")

    title_col = "#00894c" if w["type"] == "GOOD" else "#c62828"
    ax.set_title(
        f"{w['label']} — {w['type']}\nX={int(w['wx'])} m | Pay={row_s['Net_Pay_m']:.0f} m\nNTG={row_s['NTG_pct']:.1f}% | Sw={row_s['Avg_Sw']:.2f}",
        fontsize=9.5, fontweight="bold", color=title_col
    )
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1.0"], fontsize=7.5)
    ax.set_xlabel("GR (green) / log Rt (red)")
    if idx_w == 0:
        ax.set_ylabel("Depth (m)")
        ax.set_ylim(540, 200)

fig.suptitle("5 Perforated Oficina Wells — 3 GOOD (G1, G2, G3) vs 2 BAD (B1, B2) | Facies + GR + Resistivity + Perfs",
             fontsize=12.5, fontweight="bold")
fig.savefig(os.path.join(PLOTS_DIR, "06_five_wells_logs.png"), dpi=180)
plt.close(fig)

# --- PLOT 7: Rock Physics Properties (Vp, Vs, Rho, Sw) ---
fig, axs = plt.subplots(2, 2, figsize=(14.5, 8.2), constrained_layout=True)

p_vp = axs[0, 0].imshow(vp, aspect="auto", extent=[x_min, x_max, z_max, z_min], cmap="viridis", vmin=1600, vmax=5400)
axs[0, 0].set_title("P-Wave Velocity Vp (m/s)")
axs[0, 0].set_ylabel("Depth (m)")
fig.colorbar(p_vp, ax=axs[0, 0])

p_vs = axs[0, 1].imshow(vs, aspect="auto", extent=[x_min, x_max, z_max, z_min], cmap="plasma", vmin=500, vmax=3200)
axs[0, 1].set_title("S-Wave Velocity Vs (m/s) — Castagna / Greenberg-Castagna")
fig.colorbar(p_vs, ax=axs[0, 1])

p_rho = axs[1, 0].imshow(rho, aspect="auto", extent=[x_min, x_max, z_max, z_min], cmap="magma", vmin=1.35, vmax=2.70)
axs[1, 0].set_title("Bulk Density RHOB (g/cc)")
axs[1, 0].set_xlabel("Distance (m)")
axs[1, 0].set_ylabel("Depth (m)")
fig.colorbar(p_rho, ax=axs[1, 0])

p_sw = axs[1, 1].imshow(sw, aspect="auto", extent=[x_min, x_max, z_max, z_min], cmap="RdYlBu", vmin=0.0, vmax=1.0)
axs[1, 1].set_title("Water Saturation Sw (v/v)")
axs[1, 1].set_xlabel("Distance (m)")
fig.colorbar(p_sw, ax=axs[1, 1])

for ax_ in axs.ravel():
    overlay_wells_depth(ax_, show_perfs=False)

fig.savefig(os.path.join(PLOTS_DIR, "07_rock_physics.png"), dpi=180)
plt.close(fig)

print(f"\nALL DONE! Outputs saved to: {OUT_DIR}")
print(f"Plots saved to: {PLOTS_DIR}")
print(f"SEG-Y files saved to: {SEGY_DIR}")
print(f"LAS 2.0 files saved to: {LAS_DIR}")
