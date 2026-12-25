# Oficina Formation Facies & Seismic Model (Martinius et al., 2012)

2D synthetic reservoir characterization workflow based on the Oficina Formation architecture from *A.W. Martinius et al., Marine and Petroleum Geology 35 (2012) 354–380*.

The model extends the diagram:
- **Upward to surface (0 m)** with Mesa / Las Piedras overburden (`0–180 m`) and Freites Formation regional marine shale seal (`180–244 m`).
- **Across the full Oficina Formation (−800 to −1,600 ft / ~244–488 m + dip)** including Deltaic zones (`A1/B2`, `B1`, `B2`, `C1`, `C2`) and Fluvial zones (`D1D2`, `D3`, `E1`, `E2`), plus blue MFS surfaces, wavy red unconformities, coal seams, point-bar IHS baffles, and localized abandonment clay plugs.
- **Downward to 650 m TD** into the Cretaceous/Cambrian basement.
- **With 5 perforated wells:** 3 commercial (**GOOD**: `G1`, `G2`, `G3`) and 2 non-commercial (**BAD**: `B1`, `B2`).

---

## Model & Seismic Preview

![Facies Model and Synthetic Seismic](plots/01_facies_and_seismic.png)

![Zoomed Oficina Formation Architecture](plots/02_oficina_zoom_architecture.png)

---

## 5 Perforated Wells Summary

| Label | Well Name | Class | X (m) | Gross (m) | Net Pay (m) | Perforated (m) | NTG (%) | Avg Phi | Avg Sw | Avg Rt (Ω·m) | Shale (m) | Coal (m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1** | `Well_G1_South_Channels` | **GOOD** | 1450 | 241 | 107 | 107 | 44.4% | 0.305 | 0.171 | 58.6 | 125 | 0 |
| **G2** | `Well_G2_Central_Complex` | **GOOD** | 2500 | 246 | 108 | 106 | 43.9% | 0.300 | 0.188 | 50.6 | 116 | 3 |
| **G3** | `Well_G3_North_MouthBar` | **GOOD** | 4050 | 241 | 125 | 123 | 51.9% | 0.297 | 0.196 | 48.0 | 113 | 2 |
| **B1** | `Well_B1_South_Shale` | **BAD** | 620 | 244 | 40 | 33 | 16.4% | 0.279 | 0.266 | 29.7 | 198 | 0 |
| **B2** | `Well_B2_Mud_Coal` | **BAD** | 3300 | 244 | 25 | 17 | 10.2% | 0.280 | 0.270 | 29.1 | 193 | 4 |

![5 Perforated Wells Log Correlation](plots/06_five_wells_logs.png)

---

## Geophysical Attributes & Pre-Stack Gathers

### Spectral Decomposition of AVO `A − C` (RGB Blend: 10 / 22 / 70 Hz)
![Facies, Seismic and Spectral Decomposition](plots/03_facies_seismic_rgb.png)

### Shuey 3-Term AVO (`A`, `B`, `C`, `A+B`, `A−C`) & Dominant Tuning Frequency
![AVO and Dominant Frequency](plots/04_avo_and_dominant_freq.png)

### Aki-Richards Pre-Stack Angle & Offset Gathers (`G2` vs `B2`)
![Pre-Stack Gathers QC](plots/05_prestack_gathers_qc.png)

### Rock Physics (`Vp`, `Vs`, `RHOB`, `Sw`)
![Rock Physics](plots/07_rock_physics.png)

---

## Repository Structure

```text
oficina_martinius_2012/
├── app.py                       # Interactive Streamlit + Plotly web app
├── requirements.txt             # Python dependencies for Streamlit Cloud
├── build_oficina_model.py       # Full end-to-end modeling & export script
├── oficina_5wells_summary.csv   # Quantitative summary for the 5 wells
├── plots/                       # 7 generated QC & presentation figures (PNG)
├── wells_las/                   # 5 LAS 2.0 well logs (G1, G2, G3, B1, B2)
└── segy/                        # 13 post-stack/attribute SEG-Ys + RGB .npy (3 large pre-stack gathers ignored)
```

---

## Interactive Web App (Streamlit)

Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or deploy directly to **Streamlit Community Cloud** from GitHub with main file path set to `app.py`.

---

## How to Run & Regenerate All SEG-Y Files

All 13 small 2D post-stack / LFM / AVO / spectral decomposition SEG-Y files (~1.45 MB each) and `oficina_rgb_image_AmC.npy` (4 MB) are included in `segy/`. The 3 large pre-stack gather files (`oficina_angle_gathers.sgy` 29 MB, `oficina_offset_gathers.sgy` 88 MB, `oficina_offset_gathers_nmo.sgy` 88 MB) are excluded via `.gitignore`. Running the script regenerates everything in under 1 minute:

```bash
pip install numpy scipy segyio pandas matplotlib
python build_oficina_model.py
```

This generates:
- **Post-stack & LFM SEG-Ys:** `oficina_0_to_TD_seismic.sgy`, `oficina_LFM_velocity.sgy`, `oficina_LFM_vsvelocity.sgy`, `oficina_LFM_density.sgy`
- **AVO SEG-Ys:** `oficina_AVO_Intercept_A.sgy`, `oficina_AVO_Gradient_B.sgy`, `oficina_AVO_Curvature_C.sgy`, `oficina_AVO_AplusB.sgy`, `oficina_AVO_AminusC.sgy`
- **Spectral Decomposition (AVO `A − C`):** `oficina_SpecDecon_{10,22,70}Hz.sgy`, `oficina_dominant_freq.sgy`, `oficina_rgb_image_AmC.npy`
- **Pre-stack HRS Gathers:** `oficina_angle_gathers.sgy`, `oficina_offset_gathers.sgy`, `oficina_offset_gathers_nmo.sgy`
- **LAS 2.0 Wells (`wells_las/`):** `GR`, `RHOB`, `NPHI`, `RT`, `DTC`, `DTS`, `VP`, `VS`, `AI`, `SW`, `FAC`, `PERF`

---

## Reference

Martinius, A.W., Hegner, J., Kaas, I., Mjøs, R., Bejarano, C., Mathieu, X. (2012). *Geological reservoir characterization and evaluation of heavy-oil reservoirs, Orinoco Heavy Oil Belt, Venezuela.* Marine and Petroleum Geology, 35(1), 354–380.
