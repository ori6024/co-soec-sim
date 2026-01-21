import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

try:
    import cantera as ct
except Exception:
    ct = None

F = 96485.33212  # C/mol e-
R = 8.314462618  # J/mol/K
SLM_TO_MOL_PER_S = 1.0 / 22.414 / 60.0  # (L/min at STP) -> mol/s, using 22.414 L/mol


st.set_page_config(page_title="SOEC 共電解 (H2O-CO2) シミュレータ", layout="wide")


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def normalize_comp(d):
    s = sum(max(v, 0.0) for v in d.values())
    if s <= 0:
        return {k: 0.0 for k in d}
    return {k: max(v, 0.0) / s for k, v in d.items()}


def slm_to_mol_s(slm):
    return slm * SLM_TO_MOL_PER_S


def safe_log_arg(x):
    return max(float(x), 1e-30)


def ct_required():
    if ct is None:
        st.error("Cantera が読み込めませんでした。requirements.txt に cantera を入れてください。")
        st.stop()


def mu0_species_at_1atm(gas, sp_name, T):
    """
    Standard chemical potential of pure species at T, 1 atm [J/mol].

    IMPORTANT:
    Cantera values are commonly returned in J/kmol.
    We convert to J/mol by dividing by 1000 to avoid ~1000x voltage error.
    """
    gas.TPX = T, ct.one_atm, {sp_name: 1.0}
    mu = float(gas.chemical_potentials[gas.species_index(sp_name)])
    return mu / 1000.0  # J/mol


def mu_at_partial_pressure(mu0, T, p_i, p0=ct.one_atm):
    """mu(T, p_i) = mu0(T, p0) + RT ln(p_i/p0)  [J/mol]"""
    return mu0 + R * T * math.log(safe_log_arg(p_i) / p0)


def nernst_potential_from_mu(mu_reactants, mu_products, n_e):
    """E = (mu_products - mu_reactants) / (n_e * F). Electrolysis direction. [V]"""
    return (mu_products - mu_reactants) / (n_e * F)


def h_mole_J_per_mol(gas, T_K, P, comp):
    """Mixture molar enthalpy at T,P,comp. Return [J/mol]."""
    gas.TPX = T_K, P, comp
    # Cantera commonly returns J/kmol; convert to J/mol
    return float(gas.enthalpy_mole) / 1000.0


def run_case(
    T_K,
    Tin_K,
    P_atm,
    slm_total,
    x_in,
    j_Acm2,
    area_cm2,
    n_cells,
    asr_ohmcm2,
    pO2_anode_frac=0.21,
):
    """
    Level-1 model:
      - Inlet mol/s from SLM @ STP.
      - Electrolysis extent from current (per second basis).
      - Current split between H2O and CO2 proportional to available (H2O+CO2).
      - Gas-phase equilibrium using Cantera at Tcell,P (RWGS etc.).
      - OCV from chemical potentials at Tcell.
      - Cell voltage: V_cell = OCV + j*ASR
      - Stack voltage (series): V_stack = V_cell * N_cells

    Heat balance (isothermal at Tcell, inlet at Tin):
      - Hdot_in(Tin) and Hdot_in(Tcell) computed for inlet composition.
      - Hdot_out(Tcell) computed for equilibrated outlet composition.
      - Electrical input Pelec.
      - Total external heat required to keep cell at Tcell given Tin:
            Q_req_total = (Hdot_out(Tcell) - Hdot_in(Tin)) - Pelec
        (+): heat must be supplied, (-): heat must be removed.
      - Also reported:
            Q_preheat = Hdot_in(Tcell) - Hdot_in(Tin)
            Q_cell_from_Tcell_inlet = (Hdot_out(Tcell) - Hdot_in(Tcell)) - Pelec
    """
    ct_required()

    gas = ct.Solution("gri30.yaml")
    species_allowed = ["H2", "H2O", "CO", "CO2", "N2", "O2"]
    for sp in species_allowed:
        if sp not in gas.species_names:
            raise RuntimeError(f"Species {sp} not in gri30.yaml")

    P = P_atm * ct.one_atm

    # Inlet molar flows
    n_tot_in = slm_to_mol_s(slm_total)  # mol/s
    n_in = {sp: n_tot_in * x_in.get(sp, 0.0) for sp in species_allowed}

    # Current and electrolysis extent (per cell)
    I_per_cell = j_Acm2 * area_cm2  # A
    xi_total = I_per_cell / (2.0 * F)  # mol/s of 2e- reactions total (per cell)

    # Split current proportional to available reducible species (H2O + CO2)
    n_red = max(n_in["H2O"], 0.0) + max(n_in["CO2"], 0.0)
    if n_red <= 0:
        frac_h2o = 0.0
        frac_co2 = 0.0
    else:
        frac_h2o = max(n_in["H2O"], 0.0) / n_red
        frac_co2 = max(n_in["CO2"], 0.0) / n_red

    cons_h2o_req = xi_total * frac_h2o
    cons_co2_req = xi_total * frac_co2

    # Limit by availability, re-allocate leftover if one runs out
    cons_h2o = min(cons_h2o_req, max(n_in["H2O"], 0.0))
    cons_co2 = min(cons_co2_req, max(n_in["CO2"], 0.0))

    leftover = xi_total - (cons_h2o + cons_co2)
    if leftover > 0:
        avail_h2o = max(n_in["H2O"] - cons_h2o, 0.0)
        avail_co2 = max(n_in["CO2"] - cons_co2, 0.0)
        if avail_h2o + avail_co2 > 0:
            add_h2o = leftover * (avail_h2o / (avail_h2o + avail_co2))
            add_co2 = leftover * (avail_co2 / (avail_h2o + avail_co2))
            cons_h2o += min(add_h2o, avail_h2o)
            cons_co2 += min(add_co2, avail_co2)

    xi_eff = cons_h2o + cons_co2
    if xi_eff > 0:
        frac_h2o_eff = cons_h2o / xi_eff
        frac_co2_eff = cons_co2 / xi_eff
    else:
        frac_h2o_eff = 0.0
        frac_co2_eff = 0.0

    # Post-electrolysis composition before equilibrium
    n_pre = n_in.copy()
    n_pre["H2O"] = max(n_pre["H2O"] - cons_h2o, 0.0)
    n_pre["H2"] = max(n_pre["H2"] + cons_h2o, 0.0)
    n_pre["CO2"] = max(n_pre["CO2"] - cons_co2, 0.0)
    n_pre["CO"] = max(n_pre["CO"] + cons_co2, 0.0)
    for sp in species_allowed:
        n_pre[sp] = max(n_pre[sp], 0.0)

    # Equilibrate cathode gas at Tcell
    comp_pre = normalize_comp({sp: n_pre[sp] for sp in species_allowed})
    gas.TPX = T_K, P, comp_pre
    gas.equilibrate("TP")
    x_eq = {sp: float(gas.X[gas.species_index(sp)]) for sp in species_allowed}

    # Wet & dry compositions
    wet = normalize_comp({sp: x_eq[sp] for sp in ["H2", "CO", "CO2", "H2O", "N2"]})
    dry = normalize_comp({sp: x_eq[sp] for sp in ["H2", "CO", "CO2", "N2"]})

    # Partial pressures at cathode
    p_cath = {sp: P * x_eq[sp] for sp in species_allowed}

    # Standard chemical potentials at 1 atm [J/mol]
    mu0 = {sp: mu0_species_at_1atm(gas, sp, T_K) for sp in ["H2", "H2O", "CO", "CO2", "O2"]}

    # Cathode chemical potentials [J/mol]
    mu_H2 = mu_at_partial_pressure(mu0["H2"], T_K, p_cath["H2"])
    mu_H2O = mu_at_partial_pressure(mu0["H2O"], T_K, p_cath["H2O"])
    mu_CO = mu_at_partial_pressure(mu0["CO"], T_K, p_cath["CO"])
    mu_CO2 = mu_at_partial_pressure(mu0["CO2"], T_K, p_cath["CO2"])

    # Anode oxygen chemical potential at specified pO2
    pO2_anode = P * clamp(pO2_anode_frac, 1e-6, 1.0)
    mu_O2_anode = mu_at_partial_pressure(mu0["O2"], T_K, pO2_anode)

    # OCV for electrolysis direction (per cell)
    E_h2o = nernst_potential_from_mu(mu_reactants=mu_H2O, mu_products=mu_H2 + 0.5 * mu_O2_anode, n_e=2)
    E_co2 = nernst_potential_from_mu(mu_reactants=mu_CO2, mu_products=mu_CO + 0.5 * mu_O2_anode, n_e=2)
    E_ocv = frac_h2o_eff * E_h2o + frac_co2_eff * E_co2

    # Cell & stack voltages
    V_cell = E_ocv + j_Acm2 * asr_ohmcm2
    V_stack = V_cell * n_cells

    # Power
    Pdens_Wcm2 = V_cell * j_Acm2
    I_stack = I_per_cell  # series stack current equals per-cell current
    P_elec_cell = V_cell * I_per_cell
    P_elec_stack = V_stack * I_stack

    # Syngas ratio (dry)
    H2_CO = dry.get("H2", 0.0) / max(dry.get("CO", 0.0), 1e-30)

    # Utilizations (based on electrolysis consumption vs inlet)
    U_h2o = cons_h2o / max(n_in["H2O"], 1e-30) if n_in["H2O"] > 0 else 0.0
    U_co2 = cons_co2 / max(n_in["CO2"], 1e-30) if n_in["CO2"] > 0 else 0.0

    # --- Heat balance
    comp_in = normalize_comp({sp: x_in.get(sp, 0.0) for sp in species_allowed})
    h_in_Tin = h_mole_J_per_mol(gas, Tin_K, P, comp_in)   # J/mol
    h_in_Tcell = h_mole_J_per_mol(gas, T_K, P, comp_in)   # J/mol (same comp, cell T)

    comp_out = normalize_comp({sp: x_eq[sp] for sp in species_allowed})
    h_out_Tcell = h_mole_J_per_mol(gas, T_K, P, comp_out)  # J/mol

    Hdot_in_Tin = n_tot_in * h_in_Tin
    Hdot_in_Tcell = n_tot_in * h_in_Tcell
    Hdot_out_Tcell = n_tot_in * h_out_Tcell

    Q_preheat_cell = Hdot_in_Tcell - Hdot_in_Tin  # sensible heat to raise inlet from Tin to Tcell
    dHdot_total_cell = Hdot_out_Tcell - Hdot_in_Tin
    Q_req_total_cell = dHdot_total_cell - P_elec_cell

    # If inlet were already at Tcell, cell heat requirement would be:
    dHdot_cell_from_Tcell_inlet = Hdot_out_Tcell - Hdot_in_Tcell
    Q_req_cell_from_Tcell_inlet = dHdot_cell_from_Tcell_inlet - P_elec_cell

    # Stack totals (cells assumed identical)
    Q_preheat_stack = Q_preheat_cell * n_cells
    Q_req_total_stack = Q_req_total_cell * n_cells
    Q_req_stack_from_Tcell_inlet = Q_req_cell_from_Tcell_inlet * n_cells

    results = {
        "T_C": T_K - 273.15,
        "Tin_C": Tin_K - 273.15,
        "P_atm": P_atm,
        "slm_total": slm_total,
        "j_Acm2": j_Acm2,
        "area_cm2": area_cm2,
        "n_cells": n_cells,
        "ASR_ohmcm2": asr_ohmcm2,
        "pO2_anode_frac": pO2_anode_frac,
        "I_A_per_cell": I_per_cell,
        "xi_total_mol_s": xi_total,
        "cons_H2O_mol_s": cons_h2o,
        "cons_CO2_mol_s": cons_co2,
        "U_H2O": U_h2o,
        "U_CO2": U_co2,
        "frac_current_H2O": frac_h2o_eff,
        "frac_current_CO2": frac_co2_eff,
        "E_h2o_V": E_h2o,
        "E_co2_V": E_co2,
        "OCV_eff_V": E_ocv,
        "V_cell_V": V_cell,
        "V_stack_V": V_stack,
        "PowerDensity_Wcm2": Pdens_Wcm2,
        "P_elec_W_per_cell": P_elec_cell,
        "P_elec_W_stack": P_elec_stack,
        "H2_CO_dry": H2_CO,
        # Heat terms
        "Hdot_in_Tin_W_per_cell": Hdot_in_Tin,
        "Hdot_in_Tcell_W_per_cell": Hdot_in_Tcell,
        "Hdot_out_Tcell_W_per_cell": Hdot_out_Tcell,
        "Q_preheat_W_per_cell": Q_preheat_cell,
        "dHdot_total_W_per_cell": dHdot_total_cell,
        "Q_req_total_W_per_cell": Q_req_total_cell,
        "Q_req_if_Tin_eq_Tcell_W_per_cell": Q_req_cell_from_Tcell_inlet,
        "Q_preheat_W_stack": Q_preheat_stack,
        "Q_req_total_W_stack": Q_req_total_stack,
        "Q_req_if_Tin_eq_Tcell_W_stack": Q_req_stack_from_Tcell_inlet,
        # Compositions for plotting
        "wet": wet,
        "dry": dry,
        "x_eq_full": x_eq,
    }
    return results


st.title("SOEC 共電解（H₂O–CO₂）シミュレータ：A（電流密度）＋一定ASR（レベル1）")
st.caption("電解で組成を更新 → Cantera平衡（RWGS等） → OCV → V=OCV+j·ASR。熱収支：入口Tin→セル温度Tの等温維持に必要な外部熱を計算。")

if ct is None:
    st.warning("Cantera が未インストール/未読込です。requirements.txt に cantera を入れてください。")

with st.sidebar:
    st.header("入力")

    col1, col2 = st.columns(2)
    with col1:
        T_min = st.number_input("セル温度 下限 [℃]", value=650.0, step=10.0)
        P_atm = st.number_input("圧力 [atm]", value=1.0, step=0.1, min_value=0.2)
        slm_total = st.number_input("燃料極 総流量 [SLM@0℃1atm]", value=5.0, step=0.5, min_value=0.1)
    with col2:
        T_max = st.number_input("セル温度 上限 [℃]", value=850.0, step=10.0)
        n_points = st.slider("温度点数", 5, 41, 21, 2)
        pO2_anode = st.slider("空気極 pO2（分率）", 0.05, 1.0, 0.21, 0.01)

    st.divider()
    st.subheader("入口温度（燃料極）")
    Tin_C = st.number_input("Tin [℃]", value=120.0, step=10.0)

    st.divider()
    st.subheader("セル条件")
    col3, col4 = st.columns(2)
    with col3:
        j = st.number_input("電流密度 j [A/cm²]", value=0.5, step=0.05, min_value=0.0)
        asr = st.number_input("一定ASR [Ω·cm²]", value=0.5, step=0.05, min_value=0.0)
    with col4:
        area = st.number_input("有効面積 A [cm²/セル]", value=100.0, step=10.0, min_value=1.0)
        n_cells = st.number_input("セル数 N（直列）", value=40, step=1, min_value=1)

    st.divider()
    st.subheader("燃料極入口組成（モル分率）")
    x_h2o = st.slider("H2O", 0.0, 1.0, 0.50, 0.01)
    x_co2 = st.slider("CO2", 0.0, 1.0, 0.50, 0.01)
    x_h2 = st.slider("H2（任意）", 0.0, 1.0, 0.0, 0.01)
    x_co = st.slider("CO（任意）", 0.0, 1.0, 0.0, 0.01)
    x_n2 = st.slider("N2（希釈）", 0.0, 1.0, 0.0, 0.01)

    x_in_raw = {"H2O": x_h2o, "CO2": x_co2, "H2": x_h2, "CO": x_co, "N2": x_n2, "O2": 0.0}
    x_in = normalize_comp(x_in_raw)
    st.caption("※ 合計が1になるよう内部で正規化します。")


# Run sweep
T_list_C = np.linspace(T_min, T_max, int(n_points))
rows, wet_rows, dry_rows = [], [], []
error = None

for T_C in T_list_C:
    try:
        res = run_case(
            T_K=T_C + 273.15,
            Tin_K=Tin_C + 273.15,
            P_atm=P_atm,
            slm_total=slm_total,
            x_in=x_in,
            j_Acm2=j,
            area_cm2=area,
            n_cells=int(n_cells),
            asr_ohmcm2=asr,
            pO2_anode_frac=pO2_anode,
        )
        rows.append({k: v for k, v in res.items() if k not in ["wet", "dry", "x_eq_full"]})

        wet = res["wet"].copy()
        wet["T_C"] = res["T_C"]
        wet_rows.append(wet)

        dry = res["dry"].copy()
        dry["T_C"] = res["T_C"]
        dry_rows.append(dry)

    except Exception as e:
        error = e
        break

if error is not None:
    st.error(f"計算でエラー: {error}")
    st.stop()

df = pd.DataFrame(rows)
df_wet = pd.DataFrame(wet_rows).sort_values("T_C")
df_dry = pd.DataFrame(dry_rows).sort_values("T_C")

left, right = st.columns([1.05, 1.0])

with left:
    st.subheader("主要結果（温度スイープ）")
    mid_idx = len(df) // 2
    mid = df.iloc[mid_idx]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("OCV（セル, 加重）[V]", f"{mid['OCV_eff_V']:.3f}")
    c2.metric("セル電圧 V_cell [V]", f"{mid['V_cell_V']:.3f}")
    c3.metric("スタック電圧 V_stack [V]", f"{mid['V_stack_V']:.1f}")
    c4.metric("H2/CO（dry）[-]", f"{mid['H2_CO_dry']:.2f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("電力密度 [W/cm²]", f"{mid['PowerDensity_Wcm2']:.3f}")
    c6.metric("電気入力（スタック）[W]", f"{mid['P_elec_W_stack']:.1f}")
    c7.metric("U_H2O [-]", f"{mid['U_H2O']:.3f}")
    c8.metric("U_CO2 [-]", f"{mid['U_CO2']:.3f}")

    st.divider()
    st.subheader("熱収支（等温：Tin→Tcell）")
    c9, c10, c11, c12 = st.columns(4)
    c9.metric("予熱負荷 Q_preheat（スタック）[W]", f"{mid['Q_preheat_W_stack']:.1f}")
    c10.metric("外部熱 Q_req_total（スタック）[W]", f"{mid['Q_req_total_W_stack']:.1f}")
    c11.metric("外部熱（Tin=Tcell仮定）[W]", f"{mid['Q_req_if_Tin_eq_Tcell_W_stack']:.1f}")
    c12.metric("Tin [°C]", f"{mid['Tin_C']:.0f}")

    st.caption("Q_req_total > 0: 外部から熱を入れる必要（吸熱） / Q_req_total < 0: 冷却が必要（発熱）")

    st.divider()
    st.subheader("性能")
    fig_v = px.line(
        df, x="T_C", y=["OCV_eff_V", "V_cell_V"],
        labels={"value": "Voltage [V]", "T_C": "Cell Temperature [°C]"},
    )
    st.plotly_chart(fig_v, use_container_width=True)

    fig_vs = px.line(
        df, x="T_C", y=["V_stack_V"],
        labels={"value": "Stack Voltage [V]", "T_C": "Cell Temperature [°C]"},
    )
    st.plotly_chart(fig_vs, use_container_width=True)

    fig_p = px.line(
        df, x="T_C", y=["PowerDensity_Wcm2"],
        labels={"value": "Power Density [W/cm²]", "T_C": "Cell Temperature [°C]"},
    )
    st.plotly_chart(fig_p, use_container_width=True)

    st.divider()
    st.subheader("熱の温度依存（スタック）")
    fig_q = px.line(
        df, x="T_C", y=["Q_preheat_W_stack", "Q_req_total_W_stack", "P_elec_W_stack"],
        labels={"value": "Power / Heat [W]", "T_C": "Cell Temperature [°C]"},
    )
    st.plotly_chart(fig_q, use_container_width=True)

with right:
    st.subheader("ガス組成（dry / wet）")

    st.markdown("**dry（H2O除外・合計100%）**")
    fig_dry = px.line(
        df_dry,
        x="T_C",
        y=["H2", "CO", "CO2", "N2"],
        labels={"value": "Mole fraction (dry)", "T_C": "Cell Temperature [°C]"},
    )
    st.plotly_chart(fig_dry, use_container_width=True)

    st.markdown("**wet（H2O込み・合計100%）**")
    fig_wet = px.line(
        df_wet,
        x="T_C",
        y=["H2", "CO", "CO2", "H2O", "N2"],
        labels={"value": "Mole fraction (wet)", "T_C": "Cell Temperature [°C]"},
    )
    st.plotly_chart(fig_wet, use_container_width=True)

    st.divider()
    st.subheader("表（CSVダウンロード用）")
    show_cols = [
        "T_C", "Tin_C", "P_atm", "slm_total",
        "j_Acm2", "area_cm2", "n_cells", "ASR_ohmcm2", "pO2_anode_frac",
        "I_A_per_cell",
        "cons_H2O_mol_s", "cons_CO2_mol_s", "U_H2O", "U_CO2",
        "frac_current_H2O", "frac_current_CO2",
        "E_h2o_V", "E_co2_V", "OCV_eff_V", "V_cell_V", "V_stack_V",
        "PowerDensity_Wcm2",
        "P_elec_W_stack",
        "Q_preheat_W_stack", "Q_req_total_W_stack", "Q_req_if_Tin_eq_Tcell_W_stack",
        "H2_CO_dry",
    ]
    st.dataframe(df[show_cols].round(6), use_container_width=True)

    csv = df[show_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "結果CSVをダウンロード",
        data=csv,
        file_name="soec_coelectrolysis_with_heatbalance.csv",
        mime="text/csv",
    )

st.divider()
with st.expander("モデルの前提（レベル1）"):
    st.markdown(
        """
- 電解：H2O→H2、CO2→CO は Faraday 則（2e-/mol）で決定。電流割当は入口 (H2O+CO2) 比例（簡易）。
- 燃料極ガスは Cantera 平衡（TP）で RWGS 等が進む前提。
- OCV は化学ポテンシャルから計算（J/kmol→J/mol の単位補正済み）。
- セル電圧：V_cell = OCV + j·ASR（一定ASRのみ、過電圧モデルは未実装）。
- 熱収支：
  - 入口温度 Tin（既定 120℃）→セル温度 T への sensible heat を Q_preheat として計算。
  - 等温維持に必要な外部熱（スタック）：
      Q_req_total = (H_out(T) - H_in(Tin)) - P_elec
    (+) 外部から入熱が必要（吸熱）、(-) 冷却が必要（発熱）。
        """
    )
