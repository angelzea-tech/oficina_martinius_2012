# -*- coding: utf-8 -*-
"""
Interactive Streamlit & Plotly Viewer for the Oficina Formation (Martinius et al., 2012)
2D Facies, Rock Physics, Synthetic Seismic, AVO, Spectral Decomposition & 5-Well Model.

Local run:
    pip install -r requirements.txt
    streamlit run app.py

Streamlit Community Cloud:
    Push this repo to GitHub and deploy with main file path: app.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import segyio
import streamlit as st
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DIR = Path(__file__).resolve().parent
SEGY_DIR = BASE_DIR / "segy"
LAS_DIR = BASE_DIR / "wells_las"
PLOTS_DIR = BASE_DIR / "plots"
SUMMARY_CSV = BASE_DIR / "oficina_5wells_summary.csv"

st.set_page_config(
    page_title="Oficina Formation (Martinius 2012) — 2D Seismic & AVO Model",
    page_icon="🛢️",
    layout="wide",
)

st.title("Oficina Formation — 2D Synthetic Seismic, AVO")
st.markdown(
    "Interactive 2D synthetic section based on **A.W. Martinius et al. (2012)** "
    "extended upward with **Mesa / Las Piedras / Freites overburden (0 to ~244 m)** "
    "and downward into **Cretaceous/Cambrian basement (650 m TD)**, with "
    "**5 perforated wells (3 GOOD: G1, G2, G3 | 2 BAD: B1, B2)**."
)

# ==========================================
# DATA LOADERS (CACHED)
# ==========================================
@st.cache_data
def load_well_summary() -> pd.DataFrame:
    return pd.read_csv(SUMMARY_CSV)


@st.cache_data
def load_segy(file_path: str):
    with segyio.open(file_path, "r", ignore_geometry=True) as f:
        data = segyio.tools.collect(f.trace[:]).T  # Shape: (nt, nx)
        twt_ms = np.asarray(f.samples, dtype=float)
        x_m = np.array([f.header[i][segyio.TraceField.CDP_X] for i in range(f.tracecount)], dtype=float)
    return data, twt_ms, x_m


@st.cache_data
def load_rgb(file_path: str):
    rgb = np.load(file_path)  # Shape: (nt, nx, 3), range [0, 1]
    return np.clip(rgb, 0.0, 1.0)


@st.cache_data
def load_las_file(file_path: str) -> pd.DataFrame:
    cols = []
    ascii_start = None
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    in_curves = False
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.upper().startswith("~C"):
            in_curves = True
            continue
        if s.upper().startswith("~P") or s.upper().startswith("~O"):
            in_curves = False
            continue
        if s.upper().startswith("~A"):
            ascii_start = idx + 1
            break
        if in_curves and s and not s.startswith("#"):
            mnemonic = s.split(".")[0].strip()
            cols.append(mnemonic)
    if ascii_start is None:
        raise ValueError(f"Could not find ~Ascii section in {file_path}")
    return pd.read_csv(
        file_path,
        skiprows=ascii_start,
        sep=r"\s+",
        names=cols,
        engine="python",
    )


# ==========================================
# SIDEBAR CONTROLS
# ==========================================
DATASETS = {
    "Full-Stack Synthetic Seismic (42 Hz)": ("oficina_0_to_TD_seismic.sgy", "RdBu_r", "Amplitude", "sym"),
    "AVO Intercept (A) — Normal Reflectivity": ("oficina_AVO_Intercept_A.sgy", "RdBu_r", "Intercept (A)", "sym"),
    "AVO Gradient (B) — Fluid & Shear Contrast": ("oficina_AVO_Gradient_B.sgy", "RdBu_r", "Gradient (B)", "sym"),
    "AVO Curvature (C) — ½ ΔVp/Vp": ("oficina_AVO_Curvature_C.sgy", "RdBu_r", "Curvature (C)", "sym"),
    "AVO Attribute (A + B)": ("oficina_AVO_AplusB.sgy", "RdBu_r", "A + B", "sym"),
    "AVO Attribute (A − C) — Density Reflectivity": ("oficina_AVO_AminusC.sgy", "RdBu_r", "A − C", "sym"),
    "Spectral Decomp RGB Blend — AVO A − C (10 / 22 / 70 Hz)": ("oficina_rgb_image_AmC.npy", None, "RGB", "rgb"),
    "Spectral Decomp (A − C) — 10 Hz (Thick Channels)": ("oficina_SpecDecon_10Hz.sgy", "Viridis", "Amp (10 Hz)", "seq"),
    "Spectral Decomp (A − C) — 22 Hz (Medium Channels)": ("oficina_SpecDecon_22Hz.sgy", "Viridis", "Amp (22 Hz)", "seq"),
    "Spectral Decomp (A − C) — 70 Hz (Thin Beds / Coals)": ("oficina_SpecDecon_70Hz.sgy", "Viridis", "Amp (70 Hz)", "seq"),
    "Dominant Tuning Frequency — AVO A − C (Hz)": ("oficina_dominant_freq.sgy", "Turbo_r", "Frequency (Hz)", "freq"),
    "LFM P-Wave Velocity (Vp0, m/s)": ("oficina_LFM_velocity.sgy", "Viridis", "Vp0 (m/s)", "seq"),
    "LFM S-Wave Velocity (Vs0, m/s)": ("oficina_LFM_vsvelocity.sgy", "Plasma", "Vs0 (m/s)", "seq"),
    "LFM Bulk Density (Rho0, g/cc)": ("oficina_LFM_density.sgy", "Magma", "Rho0 (g/cc)", "seq"),
    "PCA1 of AVO Attributes": ("global_pc1.sgy", "RdBu_r" , " PCA1", "sym"),
    "PCA2 of AVO Attributes": ("global_pc2.sgy", "RdBu_r" , " PCA2", "sym"),
    "PCA3 of AVO Attributes": ("global_pc3.sgy", "RdBu_r" , " PCA3", "sym"),
    }

st.sidebar.header("Display Controls")
choice = st.sidebar.selectbox("Select 2D Volume:", list(DATASETS.keys()))
gain = st.sidebar.slider("Color Gain (Clip Percentile):", 85, 100, 98)
twt_range = st.sidebar.slider("TWT Window (ms):", 0, 700, (0, 700), step=10)
show_wells = st.sidebar.checkbox("Overlay 5 Perforated Wells (G1–G3, B1–B2)", value=True)

df_wells = load_well_summary()
filename, cmap, colorbar_label, mode = DATASETS[choice]
data_path = SEGY_DIR / filename

# ==========================================
# MAIN TABS
# ==========================================
tab_seis, tab_wells, tab_plots, tab_pcas = st.tabs([
    "2D Seismic & Attributes",
    "5 Wells & Logs",
    "Geological & QC and Papers",
    "GEOAVO",
])

# --- TAB 1: INTERACTIVE 2D SECTION ---
with tab_seis:
    if not data_path.exists():
        st.error(f"Missing data file: `{data_path}`. Run `python build_oficina_model.py` to regenerate it.")
    else:
        if mode == "rgb":
            # Borrow TWT & X axes from post-stack seismic SEG-Y
            _, twt_ms, x_m = load_segy(str(SEGY_DIR / "oficina_0_to_TD_seismic.sgy"))
            rgb = load_rgb(str(data_path))
            mask_t = (twt_ms >= twt_range[0]) & (twt_ms <= twt_range[1])
            t_sub = twt_ms[mask_t]
            rgb_u8 = (rgb[mask_t, :, :] * 255).astype(np.uint8)
            pil_img = Image.fromarray(rgb_u8, mode="RGB")

            x0, x1 = float(x_m[0]), float(x_m[-1])
            t0, t1 = float(t_sub[0]), float(t_sub[-1])

            # Transparent dummy trace sets exact X/Y axes & hover without go.Image's 1:1 lock
            fig = go.Figure(
                go.Heatmap(
                    z=np.zeros((2, 2)),
                    x=[x0, x1],
                    y=[t0, t1],
                    opacity=0.0,
                    showscale=False,
                    hovertemplate="Distance X: %{x:.0f} m<br>TWT: %{y:.0f} ms<extra></extra>",
                )
            )
            fig.add_layout_image(
                dict(
                    source=pil_img,
                    xref="x",
                    yref="y",
                    x=x0,
                    y=t0,
                    xanchor="left",
                    yanchor="top",
                    sizex=x1 - x0,
                    sizey=t1 - t0,
                    sizing="stretch",
                    layer="below",
                )
            )
            fig.update_xaxes(range=[x0, x1], title="Lateral Distance South → North (m)")
            fig.update_yaxes(range=[t1, t0], title="Two-Way Traveltime (ms)")
        else:
            data, twt_ms, x_m = load_segy(str(data_path))
            mask_t = (twt_ms >= twt_range[0]) & (twt_ms <= twt_range[1])
            d_sub = data[mask_t, :]
            t_sub = twt_ms[mask_t]

            if mode == "sym":
                vmax = float(np.percentile(np.abs(d_sub), gain))
                zmin, zmax = -vmax, vmax
            elif mode == "freq":
                zmin, zmax = 10.0, 70.0
            else:
                zmin = float(np.percentile(d_sub, 100 - gain))
                zmax = float(np.percentile(d_sub, gain))

            fig = go.Figure(
                go.Heatmap(
                    z=d_sub,
                    x=x_m,
                    y=t_sub,
                    colorscale=cmap,
                    zmin=zmin,
                    zmax=zmax,
                    colorbar=dict(title=colorbar_label),
                    hovertemplate="Distance X: %{x:.0f} m<br>TWT: %{y:.0f} ms<br>Value: %{z:.4f}<extra></extra>",
                )
            )
            fig.update_yaxes(autorange="reversed", title="Two-Way Traveltime (ms)")
            fig.update_xaxes(title="Lateral Distance South → North (m)")

        if show_wells:
            for _, row in df_wells.iterrows():
                is_good = row["Class"] == "GOOD"
                fig.add_vline(
                    x=float(row["X_m"]),
                    line_dash="solid" if is_good else "dash",
                    line_color="#00e676" if is_good else "#ff5252",
                    line_width=2,
                    annotation_text=f"{row['Label']} ({row['Class']})",
                    annotation_position="top",
                    annotation_font=dict(
                        color="white",
                        size=11,
                    ),
                    annotation_bgcolor="#00894c" if is_good else "#c62828",
                )

        fig.update_layout(
            title=choice,
            height=620,
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(fig, width="stretch")

        # Download buttons
        st.subheader("Download Raw Model Files (OpendTect / Petrel Ready)")
        dl_cols = st.columns(3)
        with dl_cols[0]:
            with open(data_path, "rb") as f:
                st.download_button(f"Download {filename}", f, file_name=filename, width="stretch")
        with dl_cols[1]:
            with open(SUMMARY_CSV, "rb") as f:
                st.download_button("Download oficina_5wells_summary.csv", f, file_name=SUMMARY_CSV.name, width="stretch")
        with dl_cols[2]:
            st.caption("Pre-stack gathers (`angle`/`offset`) can be regenerated locally ")

# --- TAB 2: 5 PERFORATED WELLS & INTERACTIVE LOGS ---
with tab_wells:
    st.subheader("5 Perforated Oficina Wells — Reservoir Summary")
    st.dataframe(
        df_wells.style.apply(
            lambda r: [
                "background-color: rgba(0, 230, 118, 0.14)" if r["Class"] == "GOOD"
                else "background-color: rgba(255, 82, 82, 0.14)"
                for _ in r
            ],
            axis=1,
        ),
        width="stretch",
        hide_index=True,
    )

    well_options = {
        f"{r['Label']} — {r['Well']} ({r['Class']}, X={int(r['X_m'])} m, Pay={r['Net_Pay_m']:.0f} m)": r
        for _, r in df_wells.iterrows()
    }
    sel_label = st.selectbox("Inspect Interactive Well Log:", list(well_options.keys()))
    sel_row = well_options[sel_label]
    las_path = LAS_DIR / f"{sel_row['Well']}.las"

    if las_path.exists():
        df_log = load_las_file(str(las_path))
        top_o = float(sel_row["Top_Oficina_m"])
        bot_o = float(sel_row["Base_Oficina_m"])

        wfig = make_subplots(
            rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.03,
            subplot_titles=("GR (API)", "RHOB (g/cc) / NPHI", "Resistivity (Ω·m)", "Vp / Vs (m/s)", "Sw & Perfs"),
        )

        # Track 1: GR
        wfig.add_trace(go.Scatter(x=df_log["GR"], y=df_log["DEPT"], name="GR", line=dict(color="#1b5e20", width=1.4)), row=1, col=1)
        wfig.update_xaxes(range=[0, 150], row=1, col=1)

        # Track 2: RHOB & NPHI (overlaid top axis)
        wfig.add_trace(go.Scatter(x=df_log["RHOB"], y=df_log["DEPT"], name="RHOB", line=dict(color="#c62828", width=1.4)), row=1, col=2)
        wfig.add_trace(go.Scatter(x=df_log["NPHI"], y=df_log["DEPT"], name="NPHI", line=dict(color="#1565c0", width=1.2, dash="dot")), row=1, col=2)
        wfig.data[-1].update(xaxis="x6")
        wfig.update_xaxes(range=[1.3, 2.8], row=1, col=2)

        # Track 3: RT (log)
        wfig.add_trace(go.Scatter(x=df_log["RT"], y=df_log["DEPT"], name="RT", line=dict(color="#6a1b9a", width=1.4)), row=1, col=3)
        wfig.update_xaxes(type="log", range=[0, 3.2], row=1, col=3)

        # Track 4: Vp / Vs
        wfig.add_trace(go.Scatter(x=df_log["VP"], y=df_log["DEPT"], name="Vp", line=dict(color="#ef6c00", width=1.4)), row=1, col=4)
        wfig.add_trace(go.Scatter(x=df_log["VS"], y=df_log["DEPT"], name="Vs", line=dict(color="#00838f", width=1.3)), row=1, col=4)

        # Track 5: Sw & Perforations
        wfig.add_trace(go.Scatter(x=df_log["SW"], y=df_log["DEPT"], name="Sw", line=dict(color="#0277bd", width=1.4)), row=1, col=5)
        perf_df = df_log[df_log["PERF"] == 1]
        if not perf_df.empty:
            wfig.add_trace(
                go.Scatter(
                    x=np.full(len(perf_df), 0.05),
                    y=perf_df["DEPT"],
                    mode="markers",
                    name="Perforated",
                    marker=dict(symbol="line-ew", size=12, color="black", line=dict(width=2, color="black")),
                ),
                row=1, col=5,
            )
        wfig.update_xaxes(range=[0, 1.05], row=1, col=5)

        # Top / Base Oficina lines
        for c in range(1, 6):
            wfig.add_hline(y=top_o, line_color="#1565c0", line_dash="dash", line_width=1.2, row=1, col=c)
            wfig.add_hline(y=bot_o, line_color="#004d40", line_dash="solid", line_width=1.4, row=1, col=c)

        wfig.update_yaxes(autorange=False, range=[545, 200], title="Depth (m)", row=1, col=1)
        wfig.update_layout(
            height=640,
            margin=dict(l=20, r=20, t=55, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
            xaxis6=dict(overlaying="x2", side="top", range=[0.6, 0.0], showgrid=False, title="NPHI"),
        )
        st.plotly_chart(wfig, width="stretch")

    st.subheader("Download LAS 2.0 Well Logs")
    l_cols = st.columns(5)
    for idx_c, (_, row) in enumerate(df_wells.iterrows()):
        lp = LAS_DIR / f"{row['Well']}.las"
        if lp.exists():
            with l_cols[idx_c]:
                with open(lp, "rb") as f:
                    st.download_button(
                        f"{row['Label']} ({row['Class']})\n{row['Well']}.las",
                        f,
                        file_name=lp.name,
                        width="stretch",
                    )

# --- TAB 3: STATIC GEOLOGICAL & QC PLOTS ---
with tab_plots:
    plot_items = [
        ("01_facies_and_seismic.png", "1. Full Facies Model (0–650 m) & Synthetic Post-Stack Seismic"),
        ("02_oficina_zoom_architecture.png", "2. Zoomed Oficina Formation Architecture (Martinius et al., 2012)"),
        ("03_facies_seismic_rgb.png", "3. Facies, Seismic & RGB Spectral Decomposition of AVO A − C (10 / 22 / 70 Hz)"),
        ("04_avo_and_dominant_freq.png", "4. Shuey 3-Term AVO (A, B, C, A+B, A−C) & Dominant Tuning Frequency"),
        ("05_prestack_gathers_qc.png", "5. Aki-Richards Pre-Stack Angle & Offset Gathers (G2 vs B2)"),
        ("06_five_wells_logs.png", "6. 5-Well Log Correlation Panel (GR, Resistivity, Facies, Perfs)"),
        ("07_rock_physics.png", "7. Rock Physics Cross-Sections (Vp, Vs, RHOB, Sw)"),
        ("08_orino_2DMod.png", "8. Original Facies Model from Martinius et al., 2012"),
        ("09_phase_decomp_validation_qc.png","9. Phase decomposition_QC from B. Russell, Q. Li, D. Hampson"),
        ("10_phase_decomp_2D_sections.png", "10. Phase decomposition_QC from R. Meza et all"),
        ("11_phase_thinning_and_well_gathers.png", "11. Time, Frequency, Phase Gather Chopra et all"),
        ]
    for fname, caption in plot_items:
        p = PLOTS_DIR / fname
        if p.exists():
            st.subheader(caption)
            st.image(str(p), width="stretch")

# --- TAB 4: GEOAVO ---

st.set_page_config(
    page_title="GeoAVO - Quantitative Interpretation",
    layout="wide"
)

# ==========================================
# STREAMLIT SESSION STATE INITIALIZATION
# ==========================================

if "reference_model" not in st.session_state:
    st.session_state["reference_model"] = None

st.title("GeoAVO – Quantitative Interpretation")
st.subheader("AVO Modeling: Shuey versus Exact Zoeppritz")

# --------------------------------------------------
# 1. INPUT ELASTIC PARAMETERS
# --------------------------------------------------

st.sidebar.header("Upper Layer")

vp1 = st.sidebar.number_input(
    "Vp1 (m/s)", 2000, 5000, 3000
)

vs1 = st.sidebar.number_input(
    "Vs1 (m/s)", 500, 3000, 1500
)

rho1 = st.sidebar.number_input(
    "Density1 (g/cc)", 1.8, 3.0, 2.3
)

st.sidebar.header("Lower Layer")

vp2 = st.sidebar.number_input(
    "Vp2 (m/s)", 2000, 5000, 3500
)

vs2 = st.sidebar.number_input(
    "Vs2 (m/s)", 500, 3000, 1800
)

rho2 = st.sidebar.number_input(
    "Density2 (g/cc)", 1.8, 3.0, 2.4
)

max_angle = st.sidebar.slider(
    "Maximum incidence angle",
    10, 60, 40
)

# --------------------------------------------------
# 2. SHUEY COEFFICIENTS
# --------------------------------------------------

vp_avg = (vp1 + vp2) / 2
vs_avg = (vs1 + vs2) / 2
rho_avg = (rho1 + rho2) / 2

dvp = (vp2 - vp1) / vp_avg
dvs = (vs2 - vs1) / vs_avg
drho = (rho2 - rho1) / rho_avg

A = 0.5 * (dvp + drho)

B = (
    0.5 * dvp
    - 2 * (vs_avg / vp_avg)**2
    * (2 * dvs + drho)
)

C = 0.5 * dvp

# --------------------------------------------------
# 3. EXACT ZOEPPRITZ PP REFLECTION
# --------------------------------------------------

def zoeppritz_pp(theta_deg, vp1, vs1, rho1,
                 vp2, vs2, rho2):

    theta = np.radians(theta_deg)

    # Ray parameter
    p = np.sin(theta) / vp1

    # Vertical slownesses
    q1p = np.sqrt((1 / vp1**2 - p**2) + 0j)
    q1s = np.sqrt((1 / vs1**2 - p**2) + 0j)

    q2p = np.sqrt((1 / vp2**2 - p**2) + 0j)
    q2s = np.sqrt((1 / vs2**2 - p**2) + 0j)

    def wave_column(vp, vs, rho, q, wave, direction):

        mu = rho * vs**2
        lam = rho * vp**2 - 2 * mu

        if wave == "P":

            ux = p
            uz = direction * q

            sxz = -2 * mu * p * direction * q

            szz = -lam / vp**2 - 2 * mu * q**2

        else:

            ux = -direction * q
            uz = p

            sxz = mu * (q**2 - p**2)

            szz = -2 * mu * direction * p * q

        return np.array([
            ux,
            uz,
            sxz,
            szz
        ], dtype=complex)

    # Incident P wave
    incident = wave_column(
        vp1, vs1, rho1, q1p, "P", 1
    )

    # Reflected waves
    reflected_p = wave_column(
        vp1, vs1, rho1, q1p, "P", -1
    )

    reflected_sv = wave_column(
        vp1, vs1, rho1, q1s, "SV", -1
    )

    # Transmitted waves
    transmitted_p = wave_column(
        vp2, vs2, rho2, q2p, "P", 1
    )

    transmitted_sv = wave_column(
        vp2, vs2, rho2, q2s, "SV", 1
    )

    # Boundary conditions:
    # Continuity of displacement and stress

    matrix = np.column_stack([
        reflected_p,
        reflected_sv,
        -transmitted_p,
        -transmitted_sv
    ])

    solution = np.linalg.solve(matrix, -incident)

    # First coefficient is reflected PP amplitude
    return solution[0]


# --------------------------------------------------
# 4. CALCULATE REFLECTION COEFFICIENTS
# --------------------------------------------------

angles = np.linspace(0, max_angle, 150)

theta = np.radians(angles)

# Shuey 2-Term
R2 = A + B * np.sin(theta)**2

# Shuey 3-Term
R3 = (
    A
    + B * np.sin(theta)**2
    + C * (np.tan(theta)**2 - np.sin(theta)**2)
)

# Exact Zoeppritz
R_zoeppritz = np.array([
    zoeppritz_pp(
        angle,
        vp1, vs1, rho1,
        vp2, vs2, rho2
    )
    for angle in angles
])

# Keep the full complex Zoeppritz result for physics/diagnostics,
# but use its real component in the reflectivity-amplitude plot.
R_zoeppritz_real = np.asarray(R_zoeppritz).real.astype(float)
R_zoeppritz_imag = np.asarray(R_zoeppritz).imag.astype(float)

# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

st.markdown("### Shuey Coefficients")

col1, col2, col3 = st.columns(3)

col1.metric("Intercept (A)", f"{A:.4f}")
col2.metric("Gradient (B)", f"{B:.4f}")
col3.metric("Curvature (C)", f"{C:.4f}")

# --------------------------------------------------
# 6. COMPARE THREE FORMULATIONS
# --------------------------------------------------
# Initialize reference curves
if "reference_curves" not in st.session_state:
    st.session_state["reference_curves"] = None

# Save current curves as reference
if st.button("Save Current Curves as Reference"):

    st.session_state["reference_curves"] = {
        "R2": R2.copy(),
        "R3": R3.copy(),
        "Rzoep": R_zoeppritz_real.copy(),
        "angles": angles.copy()
    }

    st.success("Reference curves saved!")
st.markdown("### PP Reflection Coefficient Comparison")

# ==========================================
# REFLECTIVITY VS ANGLE
# ==========================================

fig = go.Figure()

# Reference curves
if st.session_state["reference_curves"] is not None:

    ref = st.session_state["reference_curves"]

    fig.add_trace(go.Scatter(
        x=ref["angles"],
        y=np.asarray(ref["R2"]).real.astype(float),
        mode="lines",
        name="Reference - Shuey 2-term",
        line=dict(dash="dash")
    ))

    fig.add_trace(go.Scatter(
        x=ref["angles"],
        y=np.asarray(ref["R3"]).real.astype(float),
        mode="lines",
        name="Reference - Shuey 3-term",
        line=dict(dash="dash")
    ))

    fig.add_trace(go.Scatter(
        x=ref["angles"],
        y=np.asarray(ref["Rzoep"]).real.astype(float),
        mode="lines",
        name="Reference - Zoeppritz",
        line=dict(dash="dash")
    ))

# Current curves
fig.add_trace(go.Scatter(
    x=angles,
    y=R2,
    mode="lines",
    name="Current - Shuey 2-term"
))

fig.add_trace(go.Scatter(
    x=angles,
    y=R3,
    mode="lines",
    name="Current - Shuey 3-term"
))

fig.add_trace(go.Scatter(
    x=angles,
    y=R_zoeppritz_real,
    mode="lines",
    name="Current - Zoeppritz"
))

fig.update_layout(
    title="Reflectivity versus Angle",
    xaxis_title="Incident Angle (degrees)",
    yaxis_title="Reflection Coefficient (Rpp)",
    template="plotly_white",
    height=550,
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)


#------------------------------------------------
# 7. ZOEPPRITZ IMAGINARY COMPONENT
# --------------------------------------------------

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=angles,
    y=R_zoeppritz_imag,
    mode="lines",
    name="Zoeppritz Imaginary Component"
))

fig2.update_layout(
    title="Zoeppritz PP Imaginary Component",
    xaxis_title="Incidence Angle (degrees)",
    yaxis_title="Imaginary Reflectivity",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

# --------------------------------------------------
# 8. AVO CROSSPLOT - EXPLICIT ZERO AXES
# -------------------------------------------------

st.markdown("### AVO Intercept versus Gradient")

fig3 = go.Figure()

# Reference model
if st.session_state["reference_model"] is not None:

    ref = st.session_state["reference_model"]

    fig3.add_trace(go.Scatter(
        x=[ref["A"]],
        y=[ref["B"]],
        mode="markers+text",
        name="Reference Model",
        text=["Reference"],
        textposition="top center",
        marker=dict(size=14, symbol="diamond")
    ))

# Current model
fig3.add_trace(go.Scatter(
    x=[A],
    y=[B],
    mode="markers+text",
    name="Current Model",
    text=["Current"],
    textposition="top center",
    marker=dict(size=14)
))

# Symmetrical limits around zero
all_A = [A]
all_B = [B]

if st.session_state["reference_model"] is not None:
    all_A.append(ref["A"])
    all_B.append(ref["B"])

xmax = max(0.02, max(abs(v) for v in all_A) * 1.3)
ymax = max(0.02, max(abs(v) for v in all_B) * 1.3)

# Explicit horizontal and vertical axes
fig3.add_shape(
    type="line",
    x0=-xmax,
    x1=xmax,
    y0=0,
    y1=0,
    line=dict(color="black", width=3),
    layer="above"
)

fig3.add_shape(
    type="line",
    x0=0,
    x1=0,
    y0=-ymax,
    y1=ymax,
    line=dict(color="black", width=3),
    layer="above"
)

# Origin marker
fig3.add_trace(go.Scatter(
    x=[0],
    y=[0],
    mode="markers+text",
    name="Origin (0,0)",
    text=["(0,0)"],
    textposition="bottom right",
    marker=dict(
        size=10,
        symbol="circle-open",
        line=dict(color="black", width=2)
    )
))

fig3.update_layout(
    title="AVO Intercept versus Gradient",

    xaxis=dict(
        title="Intercept (A)",
        range=[-xmax, xmax],
        showgrid=True,
        zeroline=False,
        showline=True
    ),

    yaxis=dict(
        title="Gradient (B)",
        range=[-ymax, ymax],
        showgrid=True,
        zeroline=False,
        showline=True
    ),

    template="plotly_white",
    height=600,
    hovermode="closest"
)

st.plotly_chart(fig3, use_container_width=True)


st.markdown("### AVO Intercept versus Gradient")


# --------------------------------------------------
# 9. COEFFICIENT DIFFERENCES
# --------------------------------------------------

if st.session_state["reference_model"] is not None:

    ref = st.session_state["reference_model"]

    st.markdown("### Coefficient Differences")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Delta Intercept",
        f"{A-ref['A']:.4f}"
    )

    col2.metric(
        "Delta Gradient",
        f"{B-ref['B']:.4f}"
    )

    col3.metric(
        "Delta Curvature",
        f"{C-ref['C']:.4f}"
    )


# --------------------------------------------------
# 10. 2D AVO ATTRIBUTE PCA FROM THREE SEG-Y FILES
# --------------------------------------------------

st.markdown("---")
st.header("2D AVO Attribute PCA")
st.write(
    "Load matching Intercept (A), Gradient (B), and Curvature (C) "
    "SEG-Y sections to calculate Global or Windowed PCA."
)

with st.expander("PCA input requirements and method", expanded=False):
    st.markdown(
        """
        **Inputs:** three 2D SEG-Y files containing A, B and C respectively.

        The files must have matching trace counts, sample coordinates, sample
        interval, and trace ordering. This version checks trace count and sample
        coordinates. It also compares selected trace-header identifiers where
        available.

        PCA is fitted to standardized attributes (z-scores). Each valid
        trace/sample location is one observation and A, B and C are the three
        features. Windowed PCA is fitted only inside the selected time interval;
        its component sections are shown over that interval, with samples
        outside the interval left blank.
        """
    )

pca_col1, pca_col2, pca_col3 = st.columns(3)
with pca_col1:
    file_A = st.file_uploader(
        "Intercept A SEG-Y",
        type=["sgy", "segy"],
        key="pca_file_a"
    )
with pca_col2:
    file_B = st.file_uploader(
        "Gradient B SEG-Y",
        type=["sgy", "segy"],
        key="pca_file_b"
    )
with pca_col3:
    file_C = st.file_uploader(
        "Curvature C SEG-Y",
        type=["sgy", "segy"],
        key="pca_file_c"
    )

pca_mode = st.radio(
    "PCA analysis mode",
    ["Global PCA", "Windowed PCA", "Compare both"],
    horizontal=True,
    key="pca_mode"
)

def _read_pca_segy(uploaded_file):
    """Read a 2D SEG-Y file and retain headers needed for output."""
    import os
    import tempfile
    import segyio

    suffix = os.path.splitext(uploaded_file.name)[1] or ".sgy"
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        temp.write(uploaded_file.getvalue())
        temp.close()

        with segyio.open(temp.name, "r", ignore_geometry=True) as src:
            src.mmap()
            data = np.asarray(src.trace.raw[:], dtype=np.float64)
            sample_values = np.asarray(src.samples, dtype=np.float64)
            interval_us = int(src.bin[segyio.BinField.Interval])
            sequence_numbers = [
                int(src.header[i][segyio.TraceField.TRACE_SEQUENCE_LINE])
                for i in range(src.tracecount)
            ]
            textual_header = src.text[0]
            segy_format = src.format
            tracecount = src.tracecount

        return {
            "data": data,
            "samples": sample_values,
            "interval_us": interval_us,
            "sequence_numbers": sequence_numbers,
            "textual_header": textual_header,
            "format": segy_format,
            "tracecount": tracecount,
            "temp_path": temp.name
        }
    except Exception:
        try:
            os.unlink(temp.name)
        except OSError:
            pass
        raise


def _validate_pca_inputs(a_info, b_info, c_info):
    """Reject files that cannot be sampled together without resampling."""
    labels = ["A/Intercept", "B/Gradient", "C/Curvature"]
    infos = [a_info, b_info, c_info]
    base = infos[0]

    for label, info in zip(labels[1:], infos[1:]):
        if info["data"].shape != base["data"].shape:
            raise ValueError(
                f"{label} dimensions {info['data'].shape} do not match "
                f"A/Intercept dimensions {base['data'].shape}."
            )
        if not np.array_equal(info["samples"], base["samples"]):
            raise ValueError(
                f"{label} sample coordinates do not match A/Intercept."
            )
        if info["interval_us"] != base["interval_us"]:
            raise ValueError(
                f"{label} SEG-Y binary sample interval does not match A."
            )

        # Compare trace ordering using the trace sequence line header.
        # If the files use another geometry convention, add checks for CDP,
        # inline/crossline, or coordinate header words as appropriate.
        for i in range(base["tracecount"]):
            a_value = base["sequence_numbers"][i]
            other_value = info["sequence_numbers"][i]
            if a_value != other_value:
                raise ValueError(
                    f"{label} trace sequence headers differ at trace {i + 1}. "
                    "Confirm trace ordering and geometry."
                )

    return base


def _fit_avo_pca(a_data, b_data, c_data, sample_times_ms, mode,
                 start_ms=None, end_ms=None):
    """Fit PCA and return full-size component arrays plus diagnostics."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    if not (a_data.shape == b_data.shape == c_data.shape):
        raise ValueError("A, B and C must have identical array dimensions.")

    if mode == "Global":
        time_mask = np.ones(a_data.shape[1], dtype=bool)
    else:
        time_mask = (
            (sample_times_ms >= start_ms) &
            (sample_times_ms <= end_ms)
        )
        if not np.any(time_mask):
            raise ValueError("The selected time window contains no samples.")

    # Shape: traces x selected samples x attributes
    cube = np.stack(
        [a_data[:, time_mask], b_data[:, time_mask], c_data[:, time_mask]],
        axis=-1
    )
    selected_shape = cube.shape
    matrix = cube.reshape(-1, 3)

    # Ignore non-finite samples. Zero amplitudes are retained because zero
    # can be a meaningful value in an AVO attribute volume.
    valid = np.isfinite(matrix).all(axis=1)
    if valid.sum() < 3:
        raise ValueError("Fewer than three valid A/B/C samples are available.")

    scaler = StandardScaler()
    standardized = scaler.fit_transform(matrix[valid])

    if np.any(np.std(matrix[valid], axis=0) == 0):
        raise ValueError(
            "At least one attribute is constant in the selected data window; "
            "PCA with three components cannot be calculated."
        )

    pca = PCA(n_components=3)
    scores = pca.fit_transform(standardized)

    score_cube = np.full((matrix.shape[0], 3), np.nan, dtype=np.float64)
    score_cube[valid] = scores
    score_cube = score_cube.reshape(
        selected_shape[0], selected_shape[1], 3
    )

    # Return full-size arrays so SEG-Y export retains the original sample grid.
    full_components = []
    for component_index in range(3):
        full = np.full(a_data.shape, np.nan, dtype=np.float32)
        full[:, time_mask] = score_cube[:, :, component_index]
        full_components.append(full)

    return {
        "PC1": full_components[0],
        "PC2": full_components[1],
        "PC3": full_components[2],
        "variance": pca.explained_variance_ratio_,
        "loadings": pca.components_.T,
        "means": scaler.mean_,
        "scales": scaler.scale_,
        "time_mask": time_mask,
        "valid_samples": int(valid.sum()),
        "mode": mode
    }


def _write_pca_segy(template_path, output_path, component):
    """Write a PCA section using the template SEG-Y trace/binary headers."""
    import segyio

    with segyio.open(template_path, "r", ignore_geometry=True) as src:
        spec = segyio.spec()
        spec.format = src.format
        spec.samples = src.samples
        spec.tracecount = src.tracecount

        with segyio.create(output_path, spec) as dst:
            dst.text[0] = src.text[0]
            dst.bin = src.bin

            for trace_index in range(src.tracecount):
                dst.header[trace_index] = src.header[trace_index]
                trace = np.asarray(component[trace_index], dtype=np.float32)
                # SEG-Y traces cannot store NaN consistently across all
                # software. Samples outside a window are written as zero.
                dst.trace[trace_index] = np.nan_to_num(
                    trace, nan=0.0, posinf=0.0, neginf=0.0
                )

            dst.flush()


def _show_pca_results(results, sample_times_ms, title_prefix):
    st.subheader(f"{title_prefix}: PCA seismic sections")

    plot_cols = st.columns(3)
    for col, component_name in zip(plot_cols, ["PC1", "PC2", "PC3"]):
        with col:
            values = results[component_name]
            fig_pc = go.Figure(
                go.Heatmap(
                    z=values.T,
                    x=np.arange(values.shape[0]),
                    y=sample_times_ms,
                    colorscale="RdBu",
                    zmid=0,
                    colorbar=dict(title=component_name)
                )
            )
            fig_pc.update_layout(
                title=component_name,
                xaxis_title="Trace",
                yaxis_title="Time (ms)",
                yaxis=dict(autorange="reversed"),
                height=480,
                margin=dict(l=20, r=20, t=45, b=35)
            )
            st.plotly_chart(fig_pc, use_container_width=True)

    variance_percent = results["variance"] * 100.0
    variance_fig = go.Figure(
        go.Bar(
            x=["PC1", "PC2", "PC3"],
            y=variance_percent,
            text=[f"{v:.1f}%" for v in variance_percent],
            textposition="outside"
        )
    )
    variance_fig.update_layout(
        title=f"{title_prefix}: explained variance",
        yaxis_title="Explained variance (%)",
        yaxis=dict(range=[0, 110]),
        height=350
    )
    st.plotly_chart(variance_fig, use_container_width=True)

    loading_fig = go.Figure()
    for component_name, row in zip(
        ["PC1", "PC2", "PC3"], results["loadings"].T
    ):
        loading_fig.add_trace(
            go.Bar(name=component_name, x=["A / Intercept",
                                           "B / Gradient",
                                           "C / Curvature"], y=row)
        )
    loading_fig.update_layout(
        title=f"{title_prefix}: PCA loadings",
        barmode="group",
        yaxis_title="Loading",
        height=400
    )
    st.plotly_chart(loading_fig, use_container_width=True)

    st.caption(
        f"Valid samples used for fitting: {results['valid_samples']:,}. "
        f"Explained variance total: {variance_percent.sum():.2f}%."
    )


if file_A and file_B and file_C:
    st.markdown("#### Time window")
    sample_time_preview = None

    try:
        # Read all three uploaded files into temporary SEG-Y files.
        a_info = _read_pca_segy(file_A)
        b_info = _read_pca_segy(file_B)
        c_info = _read_pca_segy(file_C)

        template_info = _validate_pca_inputs(a_info, b_info, c_info)
        sample_times_ms = template_info["samples"]

        # SEG-Y sample coordinates are commonly milliseconds for time data.
        # The sample axis stored in SEG-Y may be in ms or another unit,
        # depending on the dataset's processing conventions.
        min_time = float(np.min(sample_times_ms))
        max_time = float(np.max(sample_times_ms))

        if pca_mode in ["Windowed PCA", "Compare both"]:
            default_start = min_time
            default_end = max_time
            window_col1, window_col2 = st.columns(2)
            with window_col1:
                start_ms = st.number_input(
                    "Window start (SEG-Y sample coordinate)",
                    min_value=min_time,
                    max_value=max_time,
                    value=default_start,
                    key="pca_start"
                )
            with window_col2:
                end_ms = st.number_input(
                    "Window end (SEG-Y sample coordinate)",
                    min_value=min_time,
                    max_value=max_time,
                    value=default_end,
                    key="pca_end"
                )
        else:
            start_ms = min_time
            end_ms = max_time

        if st.button("Calculate AVO PCA", type="primary"):
            if start_ms >= end_ms and pca_mode != "Global PCA":
                st.error("Window start must be earlier than window end.")
            else:
                try:
                    with st.spinner("Calculating PCA from AVO attributes..."):
                        global_results = None
                        window_results = None

                        if pca_mode in ["Global PCA", "Compare both"]:
                            global_results = _fit_avo_pca(
                                a_info["data"], b_info["data"], c_info["data"],
                                sample_times_ms, "Global"
                            )

                        if pca_mode in ["Windowed PCA", "Compare both"]:
                            window_results = _fit_avo_pca(
                                a_info["data"], b_info["data"], c_info["data"],
                                sample_times_ms, "Windowed",
                                start_ms, end_ms
                            )

                    if global_results is not None:
                        _show_pca_results(
                            global_results, sample_times_ms, "Global PCA"
                        )

                    if window_results is not None:
                        _show_pca_results(
                            window_results, sample_times_ms, "Windowed PCA"
                        )

                    if global_results is not None and window_results is not None:
                        st.subheader("Global vs. Windowed PCA comparison")
                        comparison = go.Figure()
                        for label, result in [
                            ("Global", global_results),
                            ("Windowed", window_results)
                        ]:
                            comparison.add_trace(
                                go.Bar(
                                    name=label,
                                    x=["PC1", "PC2", "PC3"],
                                    y=result["variance"] * 100
                                )
                            )
                        comparison.update_layout(
                            barmode="group",
                            yaxis_title="Explained variance (%)",
                            height=380
                        )
                        st.plotly_chart(comparison, use_container_width=True)

                        load_compare = go.Figure()
                        for label, result in [
                            ("Global", global_results),
                            ("Windowed", window_results)
                        ]:
                            for index, component_name in enumerate(
                                ["PC1", "PC2", "PC3"]
                            ):
                                load_compare.add_trace(
                                    go.Bar(
                                        name=f"{label} {component_name}",
                                        x=["A", "B", "C"],
                                        y=result["loadings"][:, index]
                                    )
                                )
                        load_compare.update_layout(
                            title="Loading comparison",
                            barmode="group",
                            yaxis_title="Loading",
                            height=420
                        )
                        st.plotly_chart(
                            load_compare, use_container_width=True
                        )

                    st.session_state["pca_results"] = {
                        "global": global_results,
                        "windowed": window_results,
                        "sample_times": sample_times_ms.copy(),
                        "template_path": a_info["temp_path"]
                    }
                    st.success(
                        "PCA completed. Review the sections and diagnostics above."
                    )

                except Exception as pca_error:
                    st.error(f"PCA calculation failed: {pca_error}")

        # Export is enabled after PCA results are stored in session state.
        stored = st.session_state.get("pca_results")
        if stored is not None:
            st.markdown("#### Export PCA sections")
            export_mode_options = []
            if stored.get("global") is not None:
                export_mode_options.append("Global")
            if stored.get("windowed") is not None:
                export_mode_options.append("Windowed")

            selected_export_mode = st.selectbox(
                "Select PCA result to export",
                export_mode_options,
                key="pca_export_mode"
            )
            selected_results = stored[selected_export_mode.lower()]

            export_cols = st.columns(3)
            for col, component_name in zip(
                export_cols, ["PC1", "PC2", "PC3"]
            ):
                with col:
                    import tempfile
                    import os
                    output_handle = tempfile.NamedTemporaryFile(
                        delete=False, suffix=f"_{component_name}.sgy"
                    )
                    output_handle.close()
                    try:
                        _write_pca_segy(
                            stored["template_path"],
                            output_handle.name,
                            selected_results[component_name]
                        )
                        with open(output_handle.name, "rb") as export_file:
                            st.download_button(
                                f"Download {selected_export_mode} {component_name}.sgy",
                                data=export_file.read(),
                                file_name=(
                                    f"{selected_export_mode.lower()}_"
                                    f"{component_name.lower()}.sgy"
                                ),
                                mime="application/octet-stream",
                                key=f"download_{selected_export_mode}_{component_name}"
                            )
                    except Exception as export_error:
                        st.error(
                            f"Could not prepare {component_name} SEG-Y: "
                            f"{export_error}"
                        )
                    finally:
                        try:
                            os.unlink(output_handle.name)
                        except OSError:
                            pass

    except ImportError as import_error:
        st.error(
            "PCA requires segyio and scikit-learn. Install them with: "
            "python -m pip install segyio scikit-learn"
        )
    except Exception as input_error:
        st.error(f"Could not read or validate the SEG-Y inputs: {input_error}")

elif file_A or file_B or file_C:
    st.info("Please upload all three matching A, B and C SEG-Y files.")
else:
    st.caption("Upload A.sgy, B.sgy and C.sgy to begin PCA analysis.")

st.markdown("---")

st.markdown(
    """
    <div style="text-align: center;">
        <p>GeoAVO – AVO Analysis and PCA</p>
        <a href="https://thegeodelta.wordpress.com/" target="_blank">
            Visit my website
        </a>
        <p>Developed for Quantitative Seismic Interpretation</p>
    </div>
    """,
    unsafe_allow_html=True
)
