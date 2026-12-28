# -*- coding: utf-8 -*-
"""
Complex Matching Pursuit Phase Decomposition & "Seismic Thinning" Workflow
Implemented for the 2D Oficina Formation Model (Martinius et al., 2012).

References:
  1. Russell, B., Li, Q., & Hampson, D. (GeoConvention 2026):
     "Phase decomposition using matching pursuit"
  2. Meza, R., Haughey, G., Castagna, J., Barbato, U., & Portniaguine, O.:
     "Phase Decomposition as a Hydrocarbon Indicator: A Case Study"
  3. Chopra, S., Sharma, R. K., Castagna, J., Portniaguine, O., Gil, G., & Bredesen, K. (2022):
     "Phase Decomposition and Its Applications", AAPG Explorer, Feb 2022.

Outputs:
  - 8 compact 2D SEG-Y volumes in segy/ (original 42 Hz + 25 Hz low-pass "thinned")
  - 3 publication-grade QC figures in plots/:
      09_phase_decomp_validation_qc.png
      10_phase_decomp_2D_sections.png
      11_phase_thinning_and_well_gathers.png
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.signal import hilbert, butter, sosfiltfilt
import segyio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BASE_DIR = Path(__file__).resolve().parent
SEGY_DIR = BASE_DIR / "segy"
PLOTS_DIR = BASE_DIR / "plots"
SUMMARY_CSV = BASE_DIR / "oficina_5wells_summary.csv"

SEGY_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)


# ==========================================
# 1. WAVELET DICTIONARY & COMPLEX MATCHING PURSUIT
# ==========================================
def ricker_real(f0, dt, half_len_samples=64):
    """Zero-phase real Ricker wavelet centered at sample index half_len_samples."""
    t = np.arange(-half_len_samples, half_len_samples + 1) * dt
    arg = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


def build_complex_ricker_dictionary(freqs_hz, dt, half_len_samples=64):
    """
    Builds unit-energy analytic (complex) Ricker atoms:
        psi_m(t) = w_m(t) + i * H{w_m(t)},  ||psi_m||_2 = 1
    Note: for any real scalar c and phase rotation theta,
        Re{ c * exp(i * theta) * psi_m(t) }
    is a Ricker wavelet of frequency f_m, amplitude c, and phase theta!
    Because cos(theta)*w - sin(theta)*H{w} rotates the zero-phase wavelet
    continuously across (-180 deg, +180 deg].
    """
    n_wav = 2 * half_len_samples + 1
    atoms = []
    for f0 in freqs_hz:
        w = ricker_real(f0, dt, half_len_samples)
        w_analytic = hilbert(w)
        norm = np.linalg.norm(w_analytic) + 1e-12
        atoms.append(w_analytic / norm)
    return np.array(atoms, dtype=np.complex128), n_wav  # (n_freqs, n_wav)


def matching_pursuit_trace(trace, atoms, half_len_samples,
                           phases_deg=(-90.0, 0.0, 90.0, 180.0),
                           max_iter=80, energy_tol=0.015,
                           freq_weights=None):
    """
    Complex Matching Pursuit Phase Decomposition (Russell, Li & Hampson, 2026)
    on a single 1D seismic trace S(t).

    Steps:
      1. Form the analytic (complex) trace Z(t) = S(t) + i * H{S(t)}.
      2. At each iteration k:
         - Correlate the current complex residual R(t) with every complex
           Ricker atom psi_m(t) using FFT-free exact valid/same correlation.
         - Pick the (frequency m*, time t*) maximizing |<R, psi_{m,t}>|.
         - Extract complex projection coefficient alpha = <R, psi_{m*,t*}>
           so its exact phase is theta = angle(alpha) in (-180, +180] deg.
         - Subtract alpha * psi_{m*,t*} from the complex residual R(t).
         - Snap theta to the nearest discrete phase bin in `phases_deg`
           (accounting for circular wrap-around at -180/+180 deg) and add
           the rotated real wavelet Re{alpha * exp(0)} to that phase panel!
      3. Stop when residual energy <= energy_tol * initial_energy or max_iter.

    Wait — polarity subtlety!
    Let z_atom = psi_m(t - t*) and alpha = sum(R * conj(z_atom)).
    Then Re{alpha * z_atom} = |alpha| * (cos(theta)*w(t-t*) - sin(theta)*H{w(t-t*)}).
    Check against standard seismic convention:
      - theta =   0 deg -> +w(t)  (positive zero-phase Ricker peak)
      - theta = 180 deg -> -w(t)  (negative zero-phase Ricker trough)
      - theta = +90 deg -> -H{w(t)} (peak-over-trough? Wait: check sign of Hilbert!)
    In scipy.signal.hilbert: for cos(w0*t), H{cos(w0*t)} = +sin(w0*t).
    Then Re{ exp(-i*90 deg) * (cos + i*sin) } = +sin(w0*t) (positive -> negative?),
    and Re{ exp(+i*90 deg) * (cos + i*sin) } = -sin(w0*t) = cos(w0*t + 90 deg).
    That matches the exact standard phase-rotation formula:
        w_theta(t) = cos(theta)*w(t) - sin(theta)*H{w(t)}
    where:
      - theta = -90 deg: +H{w(t)} -> trough above peak (thin LOW-impedance bed: top neg, base pos!)
      - theta = +90 deg: -H{w(t)} -> peak above trough (thin HIGH-impedance bed: top pos, base neg!)
    Let's verify that sign in our validation test!
    """
    nt = len(trace)
    n_freqs, n_wav = atoms.shape
    n_phases = len(phases_deg)
    phases_rad = np.deg2rad(np.asarray(phases_deg, dtype=float))

    # Build analytic complex trace
    z_res = hilbert(trace).astype(np.complex128)
    init_energy = float(np.sum(np.abs(z_res) ** 2)) + 1e-18

    # Pre-allocate phase gather (n_phases, nt)
    phase_gather = np.zeros((n_phases, nt), dtype=np.float64)

    # Precompute conjugate reversed atoms for fast np.correlate-equivalent dot product
    atoms_conj = np.conj(atoms)
    # Normalization inside edges: energy of shifted atom truncated to [0, nt)
    atom_energies = np.ones((n_freqs, nt), dtype=np.float64)
    for m in range(n_freqs):
        a2 = np.abs(atoms[m]) ** 2
        csum = np.concatenate(([0.0], np.cumsum(a2)))
        # For center t0, valid slice of atom is [max(0, half-t0) : min(n_wav, half+nt-t0)]
        t_idx = np.arange(nt)
        lo = np.maximum(0, half_len_samples - t_idx)
        hi = np.minimum(n_wav, half_len_samples + nt - t_idx)
        atom_energies[m] = csum[hi] - csum[lo] + 1e-12

    if freq_weights is None:
        freq_weights = np.ones(n_freqs)

    # Precompute initial cross-correlation matrix (n_freqs, nt)
    corr = np.zeros((n_freqs, nt), dtype=np.complex128)
    for m in range(n_freqs):
        # <z_res, atom_shifted> = sum_k z_res[t0 + k - half] * conj(atom[k])
        corr[m] = np.correlate(z_res, atoms[m], mode="same")

    # Precompute atom-to-atom cross-correlations for fast incremental residual update!
    # Updating `corr` directly avoids re-correlating the whole trace at every iteration.
    n_lag = 2 * n_wav - 1
    atom_xcorr = np.zeros((n_freqs, n_freqs, n_lag), dtype=np.complex128)
    for m in range(n_freqs):
        for m2 in range(n_freqs):
            atom_xcorr[m, m2] = np.correlate(atoms[m2], atoms[m], mode="full")

    # Circular phase distance helper
    def nearest_phase_idx(theta_rad):
        diff = np.angle(np.exp(1j * (phases_rad - theta_rad)))
        return int(np.argmin(np.abs(diff)))

    n_iters_used = 0
    for it in range(max_iter):
        # Score = |<R, atom>|^2 / ||atom||^2
        score = (np.abs(corr) ** 2) / atom_energies * freq_weights[:, None]
        flat_idx = int(np.argmax(score))
        m_best, t_best = divmod(flat_idx, nt)

        alpha = corr[m_best, t_best] / atom_energies[m_best, t_best]
        if np.abs(alpha) < 1e-12:
            break

        # Reconstruct selected complex wavelet on trace grid
        s_lo = max(0, t_best - half_len_samples)
        s_hi = min(nt, t_best + half_len_samples + 1)
        a_lo = s_lo - (t_best - half_len_samples)
        a_hi = a_lo + (s_hi - s_lo)

        selected_complex = alpha * atoms[m_best, a_lo:a_hi]
        z_res[s_lo:s_hi] -= selected_complex

        # Assign real part to nearest discrete phase bin
        theta = np.angle(alpha)
        p_idx = nearest_phase_idx(theta)
        phase_gather[p_idx, s_lo:s_hi] += np.real(selected_complex)

        # Incremental update of correlation matrix inside the atom's support
        c_lo = max(0, t_best - (n_wav - 1))
        c_hi = min(nt, t_best + n_wav)
        x_lo = (c_lo - t_best) + (n_wav - 1)
        x_hi = (c_hi - t_best) + (n_wav - 1)
        corr[:, c_lo:c_hi] -= alpha * atom_xcorr[:, m_best, x_lo:x_hi]

        n_iters_used = it + 1
        res_energy = float(np.sum(np.abs(z_res) ** 2))
        if res_energy <= energy_tol * init_energy:
            break

    # Edge-safe exact check: compute R^2 / correlation between input and sum of phases
    recon = np.sum(phase_gather, axis=0)
    r2 = 1.0 - np.sum((trace - recon) ** 2) / (np.sum(trace ** 2) + 1e-18)
    return phase_gather, recon, r2, n_iters_used


def matching_pursuit_2d(seismic_2d, freqs_hz, dt,
                        phases_deg=(-90.0, 0.0, 90.0, 180.0),
                        half_len_samples=64, max_iter=85, energy_tol=0.015):
    """Runs complex Matching Pursuit across every trace of a 2D seismic array (nt, nx)."""
    nt, nx = seismic_2d.shape
    n_phases = len(phases_deg)
    atoms, _ = build_complex_ricker_dictionary(freqs_hz, dt, half_len_samples)

    phase_cube = np.zeros((n_phases, nt, nx), dtype=np.float32)
    recon_2d = np.zeros((nt, nx), dtype=np.float32)
    r2_arr = np.zeros(nx, dtype=np.float32)
    iters_arr = np.zeros(nx, dtype=int)

    for i in range(nx):
        pg, rec, r2, nit = matching_pursuit_trace(
            seismic_2d[:, i], atoms, half_len_samples,
            phases_deg=phases_deg, max_iter=max_iter, energy_tol=energy_tol
        )
        phase_cube[:, :, i] = pg
        recon_2d[:, i] = rec
        r2_arr[i] = r2
        iters_arr[i] = nit

    return phase_cube, recon_2d, r2_arr, iters_arr


def apply_lowpass_thinning(seismic_2d, dt, f_highcut=25.0, order=4):
    """
    Zero-phase Butterworth low-pass filter for 'seismic thinning' (Meza et al.):
    lowering dominant frequency increases lambda/4 so thicker sands behave as thin beds,
    shifting their hydrocarbon/lithology anomaly into the Odd (-90/+90 deg) component.
    """
    fs = 1.0 / dt
    sos = butter(order, f_highcut / (0.5 * fs), btype="lowpass", output="sos")
    return sosfiltfilt(sos, seismic_2d, axis=0).astype(np.float32)


def cwt_complex_morlet(trace, dt, freqs_hz, w=4.5):
    """
    Complex analytic Morlet CWT so we can compute frequency gathers AND decompose
    each frequency band into Even (real part) and Odd (imaginary part) / phase gathers
    (matching Chopra et al., 2022 Fig. 6 & Meza et al. Fig. 1).
    """
    n = len(trace)
    fs = 1.0 / dt
    n_fft = 1 << (2 * n - 1).bit_length()
    tr_fft = np.fft.fft(trace, n=n_fft)
    freq_bins = np.fft.fftfreq(n_fft, d=1.0 / fs)
    out = np.zeros((len(freqs_hz), n), dtype=np.complex128)
    for idx, f0 in enumerate(freqs_hz):
        sigma_f = f0 / w
        wf = np.exp(-0.5 * ((freq_bins - f0) / sigma_f) ** 2)
        wf[freq_bins <= 0] = 0.0
        wf *= 2.0  # analytic scaling (matches real signal on real axis)
        out[idx] = np.fft.ifft(tr_fft * wf)[:n]
    return out


# ==========================================
# 2. SEG-Y READ / WRITE HELPERS
# ==========================================
def read_2d_segy(filepath):
    with segyio.open(str(filepath), "r", ignore_geometry=True) as f:
        data = segyio.tools.collect(f.trace[:]).T.astype(np.float64)
        twt_ms = np.asarray(f.samples, dtype=float)
        x_m = np.array([f.header[i][segyio.TraceField.CDP_X] for i in range(f.tracecount)], dtype=float)
    dt_sec = float((twt_ms[1] - twt_ms[0]) / 1000.0)
    return data, twt_ms, x_m, dt_sec


def write_matching_segy(src_path, dst_path, data_2d, title_tag):
    """Writes a 2D array (nt, nx) copying exact geometry headers from src_path."""
    nt, nx = data_2d.shape
    with segyio.open(str(src_path), "r", ignore_geometry=True) as src:
        spec = segyio.spec()
        spec.format = 1
        spec.samples = src.samples
        spec.tracecount = nx
        with segyio.create(str(dst_path), spec) as dst:
            dst.text[0] = segyio.tools.create_text_header({
                1: f"OFICINA FORMATION (MARTINIUS 2012) - {title_tag}",
                2: "METHOD: COMPLEX MATCHING PURSUIT PHASE DECOMPOSITION (RUSSELL ET AL. 2026)",
                3: "DIRECT METERS | BYTES 181-184: CDP_X | BYTES 185-188: CDP_Y",
            })
            dst.bin = src.bin
            for i in range(nx):
                dst.trace[i] = data_2d[:, i].astype(np.float32)
                dst.header[i] = src.header[i]
    print(f"Exported: {dst_path.name}")

#_______________________________________________________________________________________________________________
# ==========================================
# 3. MAIN WORKFLOW
# ==========================================
#__________________________________________________________________________________________________________________
def main():
    t_start = time.time()
    #print("src_segy =", repr(src_segy))
    #print("Type:", type(src_segy))
    src_segy = SEGY_DIR / "oficina_AVO_AminusC.sgy"
    #src_segy = SEGY_DIR / "oficina_0_to_TD_seismic.sgy"
    seismic, twt_ms, x_m, dt = read_2d_segy(src_segy)
    nt, nx = seismic.shape
    df_wells = pd.read_csv(SUMMARY_CSV)
    print(f"Loaded {src_segy.name}: shape=({nt}, {nx}), dt={dt*1000:.2f} ms")

    # ------------------------------------------
    # STEP A: 5-WAVELET SYNTHETIC VALIDATION (Russell et al. 2026 Fig. 1 / Chopra 2022 Fig. 3)
    # ------------------------------------------
    n_syn = 300
    t_syn_ms = np.arange(n_syn) * dt * 1000.0
    w0 = ricker_real(40.0, dt, half_len_samples=64)
    w0_an = hilbert(w0)
    syn_trace = np.zeros(n_syn)
    spec_events = [
        (50,  180.0),
        (100, -90.0),
        (150,   0.0),
        (200,  90.0),
        (250, 180.0),
    ]
    for t_c, ph_deg in spec_events:
        w_rot = np.real(w0_an * np.exp(1j * np.deg2rad(ph_deg)))
        s_lo = max(0, t_c - 64)
        s_hi = min(n_syn, t_c + 65)
        a_lo = s_lo - (t_c - 64)
        a_hi = a_lo + (s_hi - s_lo)
        syn_trace[s_lo:s_hi] += w_rot[a_lo:a_hi]

    syn_atoms, _ = build_complex_ricker_dictionary([40.0], dt, half_len_samples=64)
    syn_pg, syn_rec, syn_r2, syn_it = matching_pursuit_trace(
        syn_trace, syn_atoms, half_len_samples=64,
        phases_deg=(-180.0, -90.0, 0.0, 90.0),
        max_iter=20, energy_tol=1e-4
    )
    print(f"Step A (5-wavelet validation): R^2 = {syn_r2:.5f} in {syn_it} iterations")

    # ------------------------------------------
    # STEP B: 2D COMPLEX MATCHING PURSUIT — ORIGINAL 42 Hz SEISMIC
    # ------------------------------------------
    mp_freqs = np.array([15.0, 25.0, 35.0, 42.0, 55.0, 70.0])
    phases_4 = (-90.0, 0.0, 90.0, 180.0)
    print(f"\nStep B: Running 2D Matching Pursuit on original seismic ({len(mp_freqs)} freqs, {nx} traces)...")
    t0 = time.time()
    pc_orig, rec_orig, r2_orig, it_orig = matching_pursuit_2d(
        seismic, mp_freqs, dt, phases_deg=phases_4, max_iter=90, energy_tol=0.015
    )
    ph_m90, ph_0, ph_p90, ph_180 = pc_orig[0], pc_orig[1], pc_orig[2], pc_orig[3]
    even_orig = ph_0 + ph_180
    odd_orig  = ph_m90 + ph_p90
    res_orig  = seismic - rec_orig
    print(f"  Done in {time.time()-t0:.1f}s | Median R^2 = {np.median(r2_orig):.4f} "
          f"(min={r2_orig.min():.3f}, max={r2_orig.max():.4f}) | Avg iters = {it_orig.mean():.1f}")

    # ------------------------------------------
    # STEP C: "SEISMIC THINNING" (Meza et al.) — 25 Hz LOW-PASS FILTER + MP
    # ------------------------------------------
    f_thin = 25.0
    print(f"\nStep C: Applying {f_thin:.0f} Hz low-pass 'seismic thinning' + 2D Matching Pursuit...")
    t0 = time.time()
    seis_thin = apply_lowpass_thinning(seismic, dt, f_highcut=f_thin, order=4)
    thin_freqs = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    pc_thin, rec_thin, r2_thin, it_thin = matching_pursuit_2d(
        seis_thin, thin_freqs, dt, phases_deg=phases_4, max_iter=80, energy_tol=0.015
    )
    even_thin = pc_thin[1] + pc_thin[3]
    odd_thin  = pc_thin[0] + pc_thin[2]
    print(f"  Done in {time.time()-t0:.1f}s | Median R^2 = {np.median(r2_thin):.4f} | Avg iters = {it_thin.mean():.1f}")

    # ------------------------------------------
    # STEP D: FINE-BIN PHASE GATHER & CWT EVEN/ODD FREQUENCY GATHER AT GOOD WELL G2 & BAD WELL B2
    # ------------------------------------------
    ix_g2 = int(round(2500.0 / 10.0))
    ix_b2 = int(round(3300.0 / 10.0))
    fine_phases = np.arange(-180.0, 180.0, 15.0)  # 24 phase bins (-180 to +165 deg)
    atoms_orig, _ = build_complex_ricker_dictionary(mp_freqs, dt, half_len_samples=64)
    pg_g2_fine, _, _, _ = matching_pursuit_trace(
        seismic[:, ix_g2], atoms_orig, 64, phases_deg=fine_phases, max_iter=90, energy_tol=0.015
    )
    cwt_freqs = np.arange(10.0, 81.0, 2.0)
    cwt_g2 = cwt_complex_morlet(seismic[:, ix_g2], dt, cwt_freqs, w=4.5)
    cwt_amp_g2  = np.abs(cwt_g2)
    cwt_even_g2 = np.real(cwt_g2)   # 0 / 180 deg symmetry
    cwt_odd_g2  = np.imag(cwt_g2)   # -90 / +90 deg antisymmetry

    # ------------------------------------------
    # STEP E: EXPORT 8 COMPACT 2D SEG-Y VOLUMES
    # ------------------------------------------
    print("\nStep E: Exporting 8 phase-decomposition SEG-Y volumes...")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Phase_0.sgy",         ph_0,      "MP PHASE 0 DEG")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Phase_m90.sgy",       ph_m90,    "MP PHASE -90 DEG")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Phase_p90.sgy",       ph_p90,    "MP PHASE +90 DEG")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Phase_180.sgy",       ph_180,    "MP PHASE 180 DEG")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Even.sgy",            even_orig, "MP EVEN (0 + 180 DEG)")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Odd.sgy",             odd_orig,  "MP ODD (-90 + 90 DEG)")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Thinned_Even.sgy",    even_thin, "MP 25HZ THINNED EVEN")
    write_matching_segy(src_segy, SEGY_DIR / "oficina_MP_Thinned_Odd.sgy",     odd_thin,  "MP 25HZ THINNED ODD")

    # ------------------------------------------
    # STEP F: SAVE 3 PUBLICATION-GRADE QC PLOTS
    # ------------------------------------------
    def overlay_wells(ax, y_pos=195):
        for _, row in df_wells.iterrows():
            is_good = row["Class"] == "GOOD"
            ax.axvline(row["X_m"], color="#00c853" if is_good else "#ff1744",
                       ls="-" if is_good else "--", lw=1.2, alpha=0.85)
            ax.text(row["X_m"], y_pos, f"{row['Label']}",
                    ha="center", va="top", fontsize=7.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.14",
                              fc="#00894c" if is_good else "#c62828", ec="black", lw=0.5),
                    clip_on=True)

    # --- QC PLOT 09: Synthetic 5-Wavelet Validation + Well G2 Reconstruction QC ---
    fig, axs = plt.subplots(1, 4, figsize=(16.5, 6.8), constrained_layout=True)

    # (a) Synthetic 5-wavelet input + reconstructed overlay
    axs[0].plot(syn_trace, t_syn_ms, color="#1565c0", lw=2.0, label="Input (5 Ricker)")
    axs[0].plot(syn_rec, t_syn_ms, color="#e53935", lw=1.3, ls="--", label="MP Sum")
    axs[0].fill_betweenx(t_syn_ms, 0, syn_trace, where=(syn_trace > 0), color="#1565c0", alpha=0.25)
    for t_c, ph_deg in spec_events:
        lbl = "±180°" if abs(ph_deg) == 180 else f"{int(ph_deg):+d}°"
        axs[0].text(0.85, t_c, lbl, fontsize=8.5, fontweight="bold", va="center", color="#263238")
    axs[0].set_ylim(300, 0)
    axs[0].set_xlim(-1.2, 1.45)
    axs[0].set_title(f"(a) 5-Wavelet Synthetic\n(R² = {syn_r2:.4f})", fontweight="bold")
    axs[0].set_ylabel("Time (ms)")
    axs[0].set_xlabel("Amplitude")
    axs[0].legend(loc="lower right", fontsize=8)
    axs[0].grid(alpha=0.25)

    # (b) 4-Bin Matching Pursuit Phase Gather (matches Russell et al. Fig. 1b)
    syn_labels = ["-180°", "-90°", "0°", "+90°"]
    for j in range(4):
        x_off = j * 1.4
        tr = syn_pg[j] * 1.15
        axs[1].plot(x_off + tr, t_syn_ms, color="black", lw=1.1)
        axs[1].fill_betweenx(t_syn_ms, x_off, x_off + tr, where=(tr > 0), color="black", alpha=0.8)
    axs[1].set_xticks([j * 1.4 for j in range(4)])
    axs[1].set_xticklabels(syn_labels, fontweight="bold")
    axs[1].set_ylim(300, 0)
    axs[1].set_title("(b) MP Phase Gather\n(Russell et al., 2026 Fig. 1b)", fontweight="bold")
    axs[1].set_xlabel("Phase Bin")
    axs[1].grid(axis="y", alpha=0.25)

    # (c) Well G2 Single-Trace Reconstruction QC
    tr_g2 = seismic[:, ix_g2]
    rc_g2 = rec_orig[:, ix_g2]
    er_g2 = tr_g2 - rc_g2
    axs[2].plot(tr_g2, twt_ms, color="#1565c0", lw=1.6, label="Input Seismic")
    axs[2].plot(rc_g2, twt_ms, color="#e53935", lw=1.2, ls="--", label="Σ Phases (MP)")
    axs[2].plot(er_g2 + 0.35, twt_ms, color="#616161", lw=0.9, label="Residual (+0.35)")
    axs[2].set_ylim(580, 200)
    axs[2].set_xlim(-0.35, 0.58)
    axs[2].set_title(f"(c) Well G2 Reconstruction QC\n(R² = {r2_orig[ix_g2]:.4f}, {it_orig[ix_g2]} atoms)", fontweight="bold")
    axs[2].set_ylabel("TWT (ms)")
    axs[2].set_xlabel("Amplitude")
    axs[2].legend(loc="lower right", fontsize=7.5)
    axs[2].grid(alpha=0.25)

    # (d) R² Reconstruction Quality Across All 500 Traces
    axs[3].plot(x_m, r2_orig, color="#1565c0", lw=1.2, label="Original 42 Hz")
    axs[3].plot(x_m, r2_thin, color="#ef6c00", lw=1.2, alpha=0.85, label="Thinned 25 Hz")
    axs[3].axhline(0.95, color="#2e7d32", ls=":", lw=1.1, label="Target R² = 0.95")
    axs[3].set_ylim(0.88, 1.005)
    axs[3].set_title("(d) Lateral Reconstruction QC\n(All 500 Traces)", fontweight="bold")
    axs[3].set_xlabel("Distance South → North (m)")
    axs[3].set_ylabel("Variance Explained (R²)")
    axs[3].legend(loc="lower right", fontsize=8)
    axs[3].grid(alpha=0.25)
    ###################
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PLOTS_DIR / "09_phase_decomp_validation_qc.png"
    print("Saving to:", repr(str(out_file)), "| Dir exists:", PLOTS_DIR.exists())
    fig.savefig(str(out_file), dpi=180)
    #PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    #fig.savefig(PLOTS_DIR / "09_phase_decomp_validation_qc.png", dpi=180)
    fig.suptitle("Phase Decomposition QC 1 — Synthetic Validation & Matching Pursuit Reconstruction Accuracy",
                 fontsize=13, fontweight="bold")
    fig.savefig(PLOTS_DIR / "09_phase_decomp_validation_qc.png", dpi=180)
    plt.close(fig)

    # --- QC PLOT 10: Full 2D Oficina Phase Decomposition Sections (2x4 Grid) ---
    fig, axs = plt.subplots(2, 4, figsize=(19, 8.8), sharex=True, sharey=True, constrained_layout=True)
    vlim = float(np.percentile(np.abs(seismic), 98))
    panels = [
        (seismic,   "(a) Input Seismic (42 Hz)"),
        (ph_0,      "(b) 0° Phase Component"),
        (ph_m90,    "(c) −90° Phase (Thin Low-AI)"),
        (ph_p90,    "(d) +90° Phase (Thin High-AI)"),
        (ph_180,    "(e) 180° Phase Component"),
        (even_orig, "(f) Even (0° + 180°)"),
        (odd_orig,  "(g) Odd (−90° + +90°)"),
        (res_orig,  "(h) Residual (Input − Σ Phases)"),
    ]
    for ax, (arr, title) in zip(axs.ravel(), panels):
        im = ax.imshow(
            arr, aspect="auto",
            extent=[float(x_m[0]), float(x_m[-1]), float(twt_ms[-1]), float(twt_ms[0])],
            cmap="seismic", vmin=-vlim, vmax=vlim
        )
        overlay_wells(ax, y_pos=192)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(580, 180)
    for r in range(2):
        axs[r, 0].set_ylabel("TWT (ms)")
    for c in range(4):
        axs[1, c].set_xlabel("Distance S → N (m)")
    cbar = fig.colorbar(im, ax=axs, shrink=0.82, pad=0.012, label="Amplitude")
    fig.suptitle("Phase Decomposition QC 2 — 2D Complex Matching Pursuit Sections (Oficina Formation, 42 Hz)",
                 fontsize=13.5, fontweight="bold")
    fig.savefig(PLOTS_DIR / "10_phase_decomp_2D_sections.png", dpi=180)
    plt.close(fig)

    # --- QC PLOT 11: "Seismic Thinning" (Meza et al.) + Well G2 Phase/Freq Gathers (Chopra 2022 Fig. 6) ---
    fig = plt.figure(figsize=(18.5, 9.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.05])

    # Top row: Original vs 25 Hz Low-Pass Thinned Even & Odd (plus Input Thinned)
    vlim_thin = float(np.percentile(np.abs(seis_thin), 98))
    top_specs = [
        (even_orig, vlim,      "Original (42 Hz) — Even"),
        (odd_orig,  vlim,      "Original (42 Hz) — Odd"),
        (seis_thin, vlim_thin, "25 Hz Low-Pass Thinned Input"),
        (even_thin, vlim_thin, "Thinned (25 Hz) — Even"),
        (odd_thin,  vlim_thin, "Thinned (25 Hz) — Odd"),
    ]
    for c, (arr, vl, ttl) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(
            arr, aspect="auto",
            extent=[float(x_m[0]), float(x_m[-1]), float(twt_ms[-1]), float(twt_ms[0])],
            cmap="seismic", vmin=-vl, vmax=vl
        )
        overlay_wells(ax, y_pos=248)
        ax.set_ylim(560, 240)
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.set_xlabel("Distance (m)")
        if c == 0:
            ax.set_ylabel("TWT (ms)")

    # Bottom row: Chopra et al. (2022) Fig. 6 style at GOOD Well G2 (2500 m)
    ax_tr = fig.add_subplot(gs[1, 0])
    ax_tr.plot(seismic[:, ix_g2], twt_ms, color="black", lw=1.1)
    ax_tr.fill_betweenx(twt_ms, 0, seismic[:, ix_g2], where=(seismic[:, ix_g2] > 0), color="black", alpha=0.75)
    ax_tr.set_ylim(560, 240)
    ax_tr.set_title("Well G2 Input Trace\n(X = 2500 m, GOOD)", fontsize=10, fontweight="bold")
    ax_tr.set_ylabel("TWT (ms)")
    ax_tr.set_xlabel("Amplitude")
    ax_tr.grid(alpha=0.25)

    # Fine-bin MP Phase Gather (-180 to +165 deg)
    ax_pg = fig.add_subplot(gs[1, 1])
    pg_lim = float(np.percentile(np.abs(pg_g2_fine), 99)) + 1e-9
    ax_pg.imshow(
        pg_g2_fine.T, aspect="auto",
        extent=[float(fine_phases[0]), float(fine_phases[-1]), float(twt_ms[-1]), float(twt_ms[0])],
        cmap="seismic", vmin=-pg_lim, vmax=pg_lim
    )
    ax_pg.set_ylim(560, 240)
    ax_pg.set_xticks([-180, -90, 0, 90, 165])
    ax_pg.set_title("MP Phase Gather\n(−180° to +165°)", fontsize=10, fontweight="bold")
    ax_pg.set_xlabel("Phase (deg)")

    # CWT Amplitude Frequency Gather
    ax_cf = fig.add_subplot(gs[1, 2])
    ax_cf.imshow(
        cwt_amp_g2.T, aspect="auto",
        extent=[float(cwt_freqs[0]), float(cwt_freqs[-1]), float(twt_ms[-1]), float(twt_ms[0])],
        cmap="turbo"
    )
    ax_cf.set_ylim(560, 240)
    ax_cf.set_title("CWT Frequency Gather\n(Amplitude Spectrum)", fontsize=10, fontweight="bold")
    ax_cf.set_xlabel("Frequency (Hz)")

    # CWT Even (Real) Frequency Gather
    ax_ev = fig.add_subplot(gs[1, 3])
    c_lim = float(np.percentile(np.abs(cwt_even_g2), 98))
    ax_ev.imshow(
        cwt_even_g2.T, aspect="auto",
        extent=[float(cwt_freqs[0]), float(cwt_freqs[-1]), float(twt_ms[-1]), float(twt_ms[0])],
        cmap="seismic", vmin=-c_lim, vmax=c_lim
    )
    ax_ev.set_ylim(560, 240)
    ax_ev.set_title("Even Freq Gather\n(0° / 180° Symmetry)", fontsize=10, fontweight="bold")
    ax_ev.set_xlabel("Frequency (Hz)")

    # CWT Odd (Imaginary) Frequency Gather
    ax_od = fig.add_subplot(gs[1, 4])
    ax_od.imshow(
        cwt_odd_g2.T, aspect="auto",
        extent=[float(cwt_freqs[0]), float(cwt_freqs[-1]), float(twt_ms[-1]), float(twt_ms[0])],
        cmap="seismic", vmin=-c_lim, vmax=c_lim
    )
    ax_od.set_ylim(560, 240)
    ax_od.set_title("Odd Freq Gather\n(−90° / +90° Thin-Bed)", fontsize=10, fontweight="bold")
    ax_od.set_xlabel("Frequency (Hz)")

    fig.suptitle("Phase Decomposition QC 3 — 'Seismic Thinning' (Meza et al.) & Well G2 Time-Phase-Frequency Gathers (Chopra et al., 2022)",
                 fontsize=13, fontweight="bold")
    fig.savefig(PLOTS_DIR / "11_phase_thinning_and_well_gathers.png", dpi=180)
    plt.close(fig)

    print(f"\nALL DONE in {time.time() - t_start:.1f}s! Plots 09, 10, 11 saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
