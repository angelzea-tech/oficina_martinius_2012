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
tab_seis, tab_wells, tab_plots = st.tabs([
    "2D Seismic & Attributes",
    "5 Wells & Logs",
    "Geological & QC Config",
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
