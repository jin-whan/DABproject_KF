"""
Phase 1: Offline Model Verification, Dead-Time Ablation & Parameter Sweep Suite
================================================================================
Executes all SPEC.md Phase 1 experiments using our switching-level DAB simulator
AND real Altair PSIM SPS data (dab_tps_dataset_clean.csv):

  Exp 1 — Dead-Time Ablation & Load Regime Comparison:
          (a) Ideal switching (t_d = 0 ns)
          (b) t_d = 150 ns, No Dead-Time Comp vs Dead-Time Comp
          (c) t_d = 300 ns (current hrtim.c), No Dead-Time Comp vs Dead-Time Comp
          Across R_load = 12 Ohm (33~65 W) and R_load = 18 Ohm (22~44 W, dead-time active!)

  Exp 2 — Full Comparison Matrix over Parameter Variations (SPEC.md Phase 1):
          Models:
            1) FHA Linear Admittance KF (No Dead-Time Comp)
            2) FHA Linear Admittance KF (With Dead-Time Comp)
            3) Multi-Harmonic EKF m={1,3,5} (With Dead-Time Comp)
            4) Multi-Harmonic EKF m={1,3,5,7,9} (With Dead-Time Comp)
          Scenarios:
            - Lk in {5.0, 6.165, 7.5} uH (at Rs = 0.30 Ohm)
            - Rs in {0.10, 0.30, 0.60} Ohm (at Lk = 6.165 uH)

  Exp 3 — Wrong Initial-Guess Self-Calibration Convergence (SPEC.md Phase 4 preview):
          4 extreme corners: (4.0 uH, 0.05 Ohm), (9.0 uH, 1.0 Ohm),
                             (4.0 uH, 1.0 Ohm),  (9.0 uH, 0.05 Ohm)
          plus full dynamic closed-loop voltage-sweep time series with Settling Gate & ADC noise!

  Exp 4 — Direct Validation on Real Altair PSIM SPS Dataset (dab_tps_dataset_clean.csv)

Saves quantitative CSV tables to results/ and publication-grade PNG figures to figures/.
"""

import os
import math
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dab_switching_sim import DABPlantParams, simulate_steady_state_sps, solve_d0_for_target_v2
from deadtime_comp import DeadTimeConfig, compute_effective_phase, MODE_NAMES
from kalman_estimators import AdmittanceKF, MultiHarmonicEKF, SettlingGate

ROOT = r"c:\Users\jinhw\Desktop\Antigravity\DAB_KF_Project"
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 160,
})


def generate_selfcal_sequence(
    plant: DABPlantParams,
    v2_steps: tuple[float, ...] = (20.0, 24.0, 28.0),
    n_repeats: int = 2,
    ticks_per_step: int = 60,
    transition_ticks: int = 12,
    dt_tick: float = 0.01,  # 100 Hz slow KF task (10 ms)
    v2_noise_std: float = 0.008,
    i2_noise_std: float = 0.006,
    seed: int = 42,
) -> dict:
    """
    Generate a realistic closed-loop Self-Calibration time-series (100 Hz slow task)
    by solving exact switching-level steady states at each V2_ref step and adding
    realistic first-order RC/PI voltage-step transients, 12-bit ADC quantization
    (with 16x oversampling effective resolution), and sensor noise.
    """
    rng = np.random.default_rng(seed)
    ss_map = {}
    for v2_ref in set(v2_steps):
        ss_map[v2_ref] = solve_d0_for_target_v2(plant, v2_ref, plant.R_load)

    # Build time sequence with realistic transients between V2_ref steps
    seq = list(v2_steps) * n_repeats
    t_list, v2_ref_list, v2_list, i2_list, d0_list, deff_true_list = [], [], [], [], [], []
    v2_curr = seq[0]
    i2_curr = ss_map[seq[0]]["I2_avg"]
    d0_curr = ss_map[seq[0]]["D0_half"]
    deff_curr = ss_map[seq[0]]["D_eff_meas"]

    k = 0
    for step_idx, v2_ref in enumerate(seq):
        ss = ss_map[v2_ref]
        v2_tgt = v2_ref
        i2_tgt = ss["I2_avg"]
        d0_tgt = ss["D0_half"]
        deff_tgt = ss["D_eff_meas"]

        for j in range(ticks_per_step):
            # First-order closed-loop voltage settling (tau ~ 25 ms = 2.5 ticks)
            alpha_tr = 0.35 if step_idx > 0 else 0.5
            v2_prev = v2_curr
            v2_curr = v2_curr + alpha_tr * (v2_tgt - v2_curr)
            dv_dt = (v2_curr - v2_prev) / dt_tick
            # During voltage transient, I_dab = I_load + C_o * dV2/dt (capacitor charging!)
            # Output current sensor TMCS1100 measures load current I2 = V2 / R_load, while
            # D0 temporarily rises to supply I_dab = I2 + Co * dV2/dt -> breaks quasi-SS!
            i_cap = plant.Co * dv_dt
            i2_curr = v2_curr / plant.R_load
            # Approximate transient D0 overshoot needed for capacitor charging current
            d0_transient = d0_tgt * max(0.3, (i2_curr + i_cap) / max(i2_tgt, 0.1))
            d0_curr = d0_curr + 0.55 * (d0_transient - d0_curr)
            if j >= transition_ticks:
                # Exact settled switching-level values
                v2_curr = v2_tgt
                i2_curr = i2_tgt
                d0_curr = d0_tgt
                deff_curr = deff_tgt

            # Sensor noise + 12-bit/16x oversampled quantization
            v2_meas = v2_curr + rng.normal(0.0, v2_noise_std)
            i2_meas = i2_curr + rng.normal(0.0, i2_noise_std)
            # Quantize to effective 14-bit equivalent (12-bit + 16x OS + EMA)
            v2_meas = round(v2_meas / 0.002) * 0.002
            i2_meas = round(i2_meas / 0.001) * 0.001

            t_list.append(k * dt_tick)
            v2_ref_list.append(v2_ref)
            v2_list.append(v2_meas)
            i2_list.append(i2_meas)
            d0_list.append(d0_curr)
            deff_true_list.append(deff_curr)
            k += 1

    return {
        "t": np.array(t_list),
        "V2_ref": np.array(v2_ref_list),
        "V2": np.array(v2_list),
        "I2": np.array(i2_list),
        "D0": np.array(d0_list),
        "D_eff_true": np.array(deff_true_list),
        "ss_map": ss_map,
    }


def run_estimators_on_sequence(
    seq_data: dict,
    plant: DABPlantParams,
    Lk0_uH: float = 4.5,
    Rs0_ohm: float = 0.80,
    Q_ekf: tuple[float, float] = (1e-3, 1e-3),
    Q_kf: tuple[float, float] = (1e-6, 1e-6),
    R_meas: float = 4e-3,
    d0_min: float = 0.03,
) -> dict:
    """Run all 5 estimators on the exact same measurement sequence with identical Settling Gate."""
    dt_cfg = DeadTimeConfig(
        f_sw=plant.f_sw, n=plant.n, t_dead=plant.t_dead,
        C_oss=plant.C_oss, enable_coss=(plant.C_oss > 0.0)
    )

    models = {
        "FHA_KF_NoComp": AdmittanceKF(
            Lk0_uH=Lk0_uH, Rs0_ohm=Rs0_ohm, f_sw=plant.f_sw, n=plant.n,
            use_dt_comp=False, dt_cfg=dt_cfg, Q_diag=Q_kf, R_meas=R_meas, P0_diag=(5e-2, 5e-2)
        ),
        "FHA_KF_DTComp": AdmittanceKF(
            Lk0_uH=Lk0_uH, Rs0_ohm=Rs0_ohm, f_sw=plant.f_sw, n=plant.n,
            use_dt_comp=True, dt_cfg=dt_cfg, Q_diag=Q_kf, R_meas=R_meas, P0_diag=(5e-2, 5e-2)
        ),
        "MH_EKF_135_NoComp": MultiHarmonicEKF(
            Lk0_uH=Lk0_uH, Rs0_ohm=Rs0_ohm, f_sw=plant.f_sw, n=plant.n,
            harmonics=(1, 3, 5), use_dt_comp=False, dt_cfg=dt_cfg,
            Q_diag=Q_ekf, R_meas=R_meas, P0_diag=(4.0, 0.50)
        ),
        "MH_EKF_135_DTComp": MultiHarmonicEKF(
            Lk0_uH=Lk0_uH, Rs0_ohm=Rs0_ohm, f_sw=plant.f_sw, n=plant.n,
            harmonics=(1, 3, 5), use_dt_comp=True, dt_cfg=dt_cfg,
            Q_diag=Q_ekf, R_meas=R_meas, P0_diag=(4.0, 0.50)
        ),
        "MH_EKF_13579_DTComp": MultiHarmonicEKF(
            Lk0_uH=Lk0_uH, Rs0_ohm=Rs0_ohm, f_sw=plant.f_sw, n=plant.n,
            harmonics=(1, 3, 5, 7, 9), use_dt_comp=True, dt_cfg=dt_cfg,
            Q_diag=Q_ekf, R_meas=R_meas, P0_diag=(4.0, 0.50)
        ),
    }

    gate = SettlingGate(v_thresh=0.05, settle_ticks_req=5, i2_min=0.8, d0_min=d0_min)
    N = len(seq_data["t"])
    histories = {name: {"Lk": np.zeros(N), "Rs": np.zeros(N), "Deff": np.zeros(N), "innov": np.zeros(N)} for name in models}
    gate_flags = np.zeros(N, dtype=bool)

    for i in range(N):
        V2 = float(seq_data["V2"][i])
        I2 = float(seq_data["I2"][i])
        D0 = float(seq_data["D0"][i])
        ok = gate.check(V2, I2, D0)
        gate_flags[i] = ok
        for name, mdl in models.items():
            out = mdl.update(plant.V1, V2, I2, D0, gate_ok=ok)
            histories[name]["Lk"][i] = out["Lk_uH"]
            histories[name]["Rs"][i] = out["Rs_ohm"]
            histories[name]["Deff"][i] = out["D_eff"]
            histories[name]["innov"][i] = out["innov"]

    # Summarize final steady-state estimates (mean over last 30 ticks)
    Lk_true_uH = plant.Lk * 1e6
    Rs_true = plant.R_total_cond
    summary = {}
    for name, h in histories.items():
        lk_fin = float(np.mean(h["Lk"][-30:]))
        rs_fin = float(np.mean(h["Rs"][-30:]))
        lk_err_pct = 100.0 * (lk_fin - Lk_true_uH) / Lk_true_uH
        rs_err_pct = 100.0 * (rs_fin - Rs_true) / Rs_true
        rs_err_mOhm = 1000.0 * (rs_fin - Rs_true)
        summary[name] = {
            "Lk_est_uH": lk_fin,
            "Lk_err_pct": lk_err_pct,
            "Rs_est_ohm": rs_fin,
            "Rs_err_pct": rs_err_pct,
            "Rs_err_mOhm": rs_err_mOhm,
        }

    return {"histories": histories, "gate": gate_flags, "summary": summary}


def run_exp1_deadtime_ablation():
    print("\n" + "=" * 92)
    print("EXP 1: DEAD-TIME ABLATION STUDY (t_d = 0 ns vs 150 ns vs 300 ns, R_load = 12 & 18 Ohm)")
    print("=" * 92)
    rows = []
    saved_runs = {}

    for R_load in [12.0, 18.0]:
        for td_ns in [0.0, 150.0, 300.0]:
            plant = DABPlantParams(
                V1=24.0, n=1.0, f_sw=100e3,
                Lk=6.165e-6, Rs=0.30, t_dead=td_ns * 1e-9,
                C_oss=190e-12 if td_ns > 0 else 0.0,
                Co=470e-6, R_load=R_load,
            )
            seq = generate_selfcal_sequence(plant, v2_steps=(20.0, 24.0, 28.0), n_repeats=2, ticks_per_step=60, seed=42)
            # For R_load=18 Ohm at 20V with td=150ns, D0_cmd can be ~0.045, so allow d0_min=0.035
            res = run_estimators_on_sequence(seq, plant, Lk0_uH=4.5, Rs0_ohm=0.80, d0_min=0.020)
            saved_runs[(R_load, td_ns)] = (plant, seq, res)

            # Print operating points
            op_str = " | ".join(
                f"V2={v:.0f}V: D0={seq['ss_map'][v]['D0_half']:.4f}, Deff={seq['ss_map'][v]['D_eff_meas']:.4f}, I2={seq['ss_map'][v]['I2_avg']:.2f}A"
                for v in (20.0, 24.0, 28.0)
            )
            print(f"\n[R_load={R_load:.0f} Ohm, t_d={td_ns:.0f} ns]  {op_str}")
            for mname, st in res["summary"].items():
                print(f"  {mname:<22s} -> Lk={st['Lk_est_uH']:6.3f} uH ({st['Lk_err_pct']:+6.2f}%) | "
                      f"Rs={st['Rs_est_ohm']:6.3f} Ohm ({st['Rs_err_pct']:+7.2f}%, {st['Rs_err_mOhm']:+6.1f} mOhm)")
                rows.append({
                    "R_load_ohm": R_load, "t_dead_ns": td_ns, "Lk_true_uH": 6.165, "Rs_true_ohm": 0.30,
                    "Model": mname, **st
                })

    df_exp1 = pd.DataFrame(rows)
    df_exp1.to_csv(os.path.join(RES_DIR, "exp1_deadtime_ablation.csv"), index=False)
    return df_exp1, saved_runs


def run_exp2_parameter_sweep():
    print("\n" + "=" * 92)
    print("EXP 2: PARAMETER VARIATION MATRIX (Lk in {5.0, 6.165, 7.5} uH, Rs in {0.10, 0.30, 0.60} Ohm)")
    print("       t_d = 150 ns, R_load = 14 Ohm (28.6 W @ 20V -> 41.1 W @ 24V -> 56.0 W @ 28V)")
    print("=" * 92)
    scenarios = [
        ("Lk_5.0_Rs_0.30",   5.000, 0.30, 14.0),
        ("Lk_6.165_Rs_0.30", 6.165, 0.30, 14.0),
        ("Lk_7.5_Rs_0.30",   7.500, 0.30, 14.0),
        ("Lk_6.165_Rs_0.10", 6.165, 0.10, 14.0),
        ("Lk_6.165_Rs_0.60", 6.165, 0.60, 14.0),
        # Also light-medium load R_load=18 Ohm where dead-time distortion is severe!
        ("Lk_6.165_Rs_0.30_18ohm", 6.165, 0.30, 18.0),
        # Also include realistic MOSFET R_ds_on=12.6 mOhm (4*12.6=50.4 mOhm) + winding 250 mOhm = 300.4 mOhm
        ("Lk_6.165_MOSFET_12.6m",  6.165, 0.25, 14.0),
    ]
    rows = []
    for label, lk_uH, rs, r_load in scenarios:
        r_mos = 0.0126 if "MOSFET" in label else 0.0
        v_d = 0.70 if "MOSFET" in label else 0.0
        plant = DABPlantParams(
            V1=24.0, n=1.0, f_sw=100e3,
            Lk=lk_uH * 1e-6, Rs=rs, t_dead=150e-9,
            R_ds_on=r_mos, V_diode=v_d, R_diode=0.01 if r_mos > 0 else 0.0,
            C_oss=190e-12, Co=470e-6, R_load=r_load,
        )
        seq = generate_selfcal_sequence(plant, v2_steps=(20.0, 24.0, 28.0), n_repeats=3, ticks_per_step=60, seed=100)
        res = run_estimators_on_sequence(seq, plant, Lk0_uH=4.5, Rs0_ohm=0.80, d0_min=0.020)
        print(f"\n[{label}] True Lk={lk_uH:.3f} uH, True R_total={plant.R_total_cond:.4f} Ohm, R_load={r_load:.0f} Ohm")
        for mname in ["FHA_KF_NoComp", "FHA_KF_DTComp", "MH_EKF_135_NoComp", "MH_EKF_135_DTComp", "MH_EKF_13579_DTComp"]:
            st = res["summary"][mname]
            print(f"  {mname:<22s} -> Lk={st['Lk_est_uH']:6.3f} uH ({st['Lk_err_pct']:+6.2f}%) | "
                  f"Rs={st['Rs_est_ohm']:6.3f} Ohm ({st['Rs_err_pct']:+7.2f}%, {st['Rs_err_mOhm']:+6.1f} mOhm)")
            rows.append({
                "Scenario": label, "Lk_true_uH": lk_uH, "Rs_true_ohm": plant.R_total_cond,
                "R_load_ohm": r_load, "Model": mname, **st
            })

    df_exp2 = pd.DataFrame(rows)
    df_exp2.to_csv(os.path.join(RES_DIR, "exp2_parameter_sweep.csv"), index=False)
    return df_exp2


def run_exp3_initial_guess_convergence():
    print("\n" + "=" * 92)
    print("EXP 3: EXTREME WRONG INITIAL-GUESS CONVERGENCE (SPEC.md Phase 4 Simulation Preview)")
    print("=" * 92)
    plant = DABPlantParams(
        V1=24.0, n=1.0, f_sw=100e3,
        Lk=6.165e-6, Rs=0.30, t_dead=150e-9,
        C_oss=190e-12, Co=470e-6, R_load=14.0,
    )
    seq = generate_selfcal_sequence(plant, v2_steps=(20.0, 24.0, 28.0), n_repeats=3, ticks_per_step=60, seed=7)
    init_cases = [
        ("Low_Lk_Low_Rs (4.0 uH, 0.05 Ohm)",   4.0, 0.05),
        ("High_Lk_High_Rs (9.0 uH, 1.00 Ohm)", 9.0, 1.00),
        ("Low_Lk_High_Rs (4.0 uH, 1.00 Ohm)",  4.0, 1.00),
        ("High_Lk_Low_Rs (9.0 uH, 0.05 Ohm)",  9.0, 0.05),
    ]
    results = {}
    for label, lk0, rs0 in init_cases:
        res = run_estimators_on_sequence(seq, plant, Lk0_uH=lk0, Rs0_ohm=rs0, d0_min=0.04)
        results[label] = res
        st = res["summary"]["MH_EKF_135_DTComp"]
        st9 = res["summary"]["MH_EKF_13579_DTComp"]
        print(f"  Init {label:<36s} -> "
              f"MH135: Lk={st['Lk_est_uH']:.3f} ({st['Lk_err_pct']:+.2f}%), Rs={st['Rs_est_ohm']:.3f} ({st['Rs_err_pct']:+.2f}%) | "
              f"MH13579: Lk={st9['Lk_est_uH']:.3f} ({st9['Lk_err_pct']:+.2f}%), Rs={st9['Rs_est_ohm']:.3f} ({st9['Rs_err_pct']:+.2f}%)")
    return plant, seq, results


def run_exp4_real_psim_dataset():
    print("\n" + "=" * 92)
    print("EXP 4: DIRECT VALIDATION ON REAL ALTAIR PSIM SPS DATASET (dab_tps_dataset_clean.csv)")
    print("       True PSIM Circuit: Ls = 6.75 uH, R_Ls = 0.85 Ohm + 4*Ron(18mOhm) = 0.922 Ohm, Tdead = 300 ns")
    print("=" * 92)
    df = pd.read_csv(r"c:\Users\jinhw\Desktop\Antigravity\DABproject\dab_tps_dataset_clean.csv")
    sps = df[(df["D1"] == 0) & (df["D2"] == 0) & (df["is_valid_ctrl"] == 1)].copy()
    sps["D0_half"] = 2.0 * sps["D0_cmd"]
    # Sort across diverse V_sec (buck range 8.5V ~ 17.5V) and exclude deep plateau points near D0 < 0.04
    sps_sub = sps[(sps["D0_half"] >= 0.04) & (sps["D0_half"] <= 0.35)].sort_values("V_sec").reset_index(drop=True)
    # Interleave low/mid/high V_sec to emulate voltage sweeping for observability
    idx_order = []
    n_pts = len(sps_sub)
    thirds = [np.arange(0, n_pts // 3), np.arange(n_pts // 3, 2 * n_pts // 3), np.arange(2 * n_pts // 3, n_pts)]
    for k in range(min(len(t) for t in thirds)):
        idx_order.extend([thirds[0][k], thirds[1][k], thirds[2][k]])
    sps_sweep = sps_sub.iloc[idx_order[:240]].reset_index(drop=True)

    dt_cfg = DeadTimeConfig(f_sw=100e3, n=1.0, t_dead=300e-9, C_oss=300e-12, enable_coss=True)
    models = {
        "FHA_KF_NoComp": AdmittanceKF(Lk0_uH=4.5, Rs0_ohm=0.20, use_dt_comp=False, dt_cfg=dt_cfg, Q_diag=(1e-9, 1e-9), R_meas=5e-3),
        "FHA_KF_DTComp": AdmittanceKF(Lk0_uH=4.5, Rs0_ohm=0.20, use_dt_comp=True, dt_cfg=dt_cfg, Q_diag=(1e-9, 1e-9), R_meas=5e-3),
        "MH_EKF_135_NoComp": MultiHarmonicEKF(Lk0_uH=4.5, Rs0_ohm=0.20, harmonics=(1, 3, 5), use_dt_comp=False, dt_cfg=dt_cfg, Q_diag=(1e-6, 1e-6), R_meas=5e-3),
        "MH_EKF_135_DTComp": MultiHarmonicEKF(Lk0_uH=4.5, Rs0_ohm=0.20, harmonics=(1, 3, 5), use_dt_comp=True, dt_cfg=dt_cfg, Q_diag=(1e-6, 1e-6), R_meas=5e-3),
        "MH_EKF_13579_DTComp": MultiHarmonicEKF(Lk0_uH=4.5, Rs0_ohm=0.20, harmonics=(1, 3, 5, 7, 9), use_dt_comp=True, dt_cfg=dt_cfg, Q_diag=(1e-6, 1e-6), R_meas=5e-3),
    }

    hist = {m: {"Lk": [], "Rs": []} for m in models}
    for _, row in sps_sweep.iterrows():
        V2, I2, D0 = float(row["V_sec"]), float(row["I_out"]), float(row["D0_half"])
        for mname, mdl in models.items():
            out = mdl.update(24.0, V2, I2, D0, gate_ok=True)
            hist[mname]["Lk"].append(out["Lk_uH"])
            hist[mname]["Rs"].append(out["Rs_ohm"])

    Lk_psim = 6.75
    Rs_psim = 0.85 + 4 * 0.018  # 0.922 Ohm conduction (+ minor diode loss during 300ns deadtime)
    psim_rows = []
    for mname, h in hist.items():
        lk_f = float(np.mean(h["Lk"][-30:]))
        rs_f = float(np.mean(h["Rs"][-30:]))
        print(f"  {mname:<22s} -> Lk={lk_f:6.3f} uH ({100*(lk_f-Lk_psim)/Lk_psim:+6.2f}%) | "
              f"Rs={rs_f:6.3f} Ohm ({100*(rs_f-Rs_psim)/Rs_psim:+6.2f}%)")
        psim_rows.append({
            "Model": mname, "Lk_true_uH": Lk_psim, "Rs_true_cond_ohm": Rs_psim,
            "Lk_est_uH": lk_f, "Lk_err_pct": 100 * (lk_f - Lk_psim) / Lk_psim,
            "Rs_est_ohm": rs_f, "Rs_err_pct": 100 * (rs_f - Rs_psim) / Rs_psim,
        })
    pd.DataFrame(psim_rows).to_csv(os.path.join(RES_DIR, "exp4_real_psim_dataset.csv"), index=False)
    return sps_sweep, hist


def generate_figures(saved_exp1, df_exp1, df_exp2, exp3_bundle, psim_bundle):
    # ---- Figure 1: Dead-Time Phase Distortion Physics & Analytical Model Verification ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    d0_grid = np.linspace(0.03, 0.25, 45)
    plant_150 = DABPlantParams(V1=24.0, Lk=6.165e-6, Rs=0.30, t_dead=150e-9, C_oss=190e-12)
    dt_cfg_150 = DeadTimeConfig(f_sw=100e3, n=1.0, t_dead=150e-9, C_oss=190e-12, enable_coss=True)

    for ax, V2, title in zip(axes, [20.0, 24.0, 28.0],
                             ["Buck ($V_2=20$ V, $M=0.833$)", "Matched ($V_2=24$ V, $M=1.000$)", "Boost ($V_2=28$ V, $M=1.167$)"]):
        deff_sim = [simulate_steady_state_sps(plant_150, V2, float(d), n_steps_half=600, n_half_cycles=60)["D_eff_meas"] for d in d0_grid]
        deff_mod = [compute_effective_phase(24.0, V2, float(d), 6.165e-6, 0.30, dt_cfg_150).D_eff for d in d0_grid]
        ax.plot(d0_grid, d0_grid, "k--", lw=1.2, label="Ideal ($D_{\\rm eff} = D_0$)")
        ax.plot(d0_grid, deff_sim, "o", ms=3.5, color="#1f77b4", alpha=0.85, label="Switching Sim ($t_d=150$ ns)")
        ax.plot(d0_grid, deff_mod, "-", lw=2.0, color="#d62728", label="Analytical DT Comp Model")
        ax.set_title(title)
        ax.set_xlabel("Commanded Phase Ratio $D_0$ (half-period)")
        ax.set_ylabel("Effective Phase Ratio $D_{\\rm eff}$")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Dead-Time Phase Distortion ($t_d = 150$ ns, $D_{dt} = 0.03$) vs Analytical Compensation Model", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_deadtime_phase_distortion.png"))
    plt.close(fig)

    # ---- Figure 2: Time-Series Estimator Comparison at R_load=18 Ohm (Dead-Time Severe) & 12 Ohm ----
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 9.5), sharex="col")
    colors = {
        "FHA_KF_NoComp": "#7f7f7f",
        "FHA_KF_DTComp": "#ff7f0e",
        "MH_EKF_135_NoComp": "#9467bd",
        "MH_EKF_135_DTComp": "#1f77b4",
        "MH_EKF_13579_DTComp": "#2ca02c",
    }
    labels = {
        "FHA_KF_NoComp": "FHA KF (No DT Comp)",
        "FHA_KF_DTComp": "FHA KF (DT Comp)",
        "MH_EKF_135_NoComp": "MH-EKF 1,3,5 (No DT Comp)",
        "MH_EKF_135_DTComp": "MH-EKF 1,3,5 (DT Comp)",
        "MH_EKF_13579_DTComp": "MH-EKF 1..9 (DT Comp)",
    }
    for col, R_load in enumerate([12.0, 18.0]):
        plant, seq, res = saved_exp1[(R_load, 150.0)]
        t = seq["t"]
        # Row 0: V2 & Settling Gate
        ax = axes[0, col]
        ax.plot(t, seq["V2_ref"], "k--", lw=1.2, label="$V_{2,\\rm ref}$")
        ax.plot(t, seq["V2"], color="#1f77b4", lw=1.5, label="$V_{2,\\rm meas}$")
        ax.fill_between(t, 18, 30, where=res["gate"], color="#2ca02c", alpha=0.12, label="Settling Gate ON")
        ax.set_ylim(18.5, 29.5)
        ax.set_ylabel("Output Voltage $V_2$ [V]")
        ax.set_title(f"Self-Calibration Sweep ($R_{{\\rm load}}={R_load:.0f}\\,\\Omega$, $t_d=150$ ns)")
        ax.legend(fontsize=8, loc="upper left")

        # Row 1: Lk estimation
        ax = axes[1, col]
        ax.axhline(6.165, color="k", ls=":", lw=1.6, label="True $L_k = 6.165\\,\\mu$H")
        for m in ["FHA_KF_NoComp", "FHA_KF_DTComp", "MH_EKF_135_NoComp", "MH_EKF_135_DTComp", "MH_EKF_13579_DTComp"]:
            ax.plot(t, res["histories"][m]["Lk"], color=colors[m], lw=1.8 if "DTComp" in m else 1.2,
                    ls="-" if "DTComp" in m else "--", label=labels[m])
        ax.set_ylabel("Estimated $\\hat{L}_k$ [$\\mu$H]")
        ax.set_ylim(4.0, 8.2)
        ax.legend(fontsize=7.5, loc="lower right", ncol=2)

        # Row 2: Rs estimation
        ax = axes[2, col]
        ax.axhline(0.30, color="k", ls=":", lw=1.6, label="True $R_s = 0.30\\,\\Omega$")
        for m in ["FHA_KF_NoComp", "FHA_KF_DTComp", "MH_EKF_135_NoComp", "MH_EKF_135_DTComp", "MH_EKF_13579_DTComp"]:
            ax.plot(t, res["histories"][m]["Rs"], color=colors[m], lw=1.8 if "DTComp" in m else 1.2,
                    ls="-" if "DTComp" in m else "--", label=labels[m])
        ax.set_ylabel("Estimated $\\hat{R}_s$ [$\\Omega$]")
        ax.set_xlabel("Time [s]")
        ax.set_ylim(0.0, 1.05)

    fig.suptitle("Phase 1 Comparison: FHA KF vs Multi-Harmonic EKF & Dead-Time Compensation", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_kf_vs_ekf_comparison.png"))
    plt.close(fig)

    # ---- Figure 3: Parameter Variation Error Bar Chart (Exp 2) ----
    core_scens = ["Lk_5.0_Rs_0.30", "Lk_6.165_Rs_0.30", "Lk_7.5_Rs_0.30", "Lk_6.165_Rs_0.10", "Lk_6.165_Rs_0.60", "Lk_6.165_Rs_0.30_18ohm"]
    scen_labels = ["$L_k$=5.0\n$R_s$=0.30", "$L_k$=6.165\n$R_s$=0.30", "$L_k$=7.5\n$R_s$=0.30",
                   "$L_k$=6.165\n$R_s$=0.10", "$L_k$=6.165\n$R_s$=0.60", "$L_k$=6.165\n18$\\Omega$ Light"]
    sub = df_exp2[df_exp2["Scenario"].isin(core_scens)]
    bar_models = ["FHA_KF_NoComp", "FHA_KF_DTComp", "MH_EKF_135_DTComp", "MH_EKF_13579_DTComp"]
    bar_names = ["FHA KF (No DT)", "FHA KF (DT Comp)", "MH-EKF 1,3,5 (DT Comp)", "MH-EKF 1..9 (DT Comp)"]
    bar_cols = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    x = np.arange(len(core_scens))
    w = 0.20
    for idx, (bm, bn, bc) in enumerate(zip(bar_models, bar_names, bar_cols)):
        lk_errs = [abs(float(sub[(sub["Scenario"] == s) & (sub["Model"] == bm)]["Lk_err_pct"].iloc[0])) for s in core_scens]
        rs_errs = [abs(float(sub[(sub["Scenario"] == s) & (sub["Model"] == bm)]["Rs_err_pct"].iloc[0])) for s in core_scens]
        ax1.bar(x + (idx - 1.5) * w, lk_errs, width=w, color=bc, label=bn)
        ax2.bar(x + (idx - 1.5) * w, rs_errs, width=w, color=bc, label=bn)

    ax1.set_xticks(x); ax1.set_xticklabels(scen_labels, fontsize=8.5)
    ax1.set_ylabel("|Estimation Error in $\\hat{L}_k$| [%]")
    ax1.set_title("Inductance $\\hat{L}_k$ Absolute Percentage Error")
    ax1.legend(fontsize=8)

    ax2.set_xticks(x); ax2.set_xticklabels(scen_labels, fontsize=8.5)
    ax2.set_ylabel("|Estimation Error in $\\hat{R}_s$| [%]")
    ax2.set_title("Equivalent Resistance $\\hat{R}_s$ Absolute Percentage Error")
    ax2.set_ylim(0, min(140, ax2.get_ylim()[1]))
    ax2.legend(fontsize=8)

    fig.suptitle("Steady-State Estimation Accuracy Across $L_k$ and $R_s$ Parameter Variations ($t_d = 150$ ns)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_parameter_sweep_errors.png"))
    plt.close(fig)

    # ---- Figure 4: Wrong Initial-Guess Convergence (Exp 3) + Real PSIM Dataset (Exp 4) ----
    plant3, seq3, res3 = exp3_bundle
    sps_sweep, psim_hist = psim_bundle
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6))
    t3 = seq3["t"]
    for label, r in res3.items():
        axes[0, 0].plot(t3, r["histories"]["MH_EKF_135_DTComp"]["Lk"], lw=1.8, label=label)
        axes[1, 0].plot(t3, r["histories"]["MH_EKF_135_DTComp"]["Rs"], lw=1.8, label=label)
    axes[0, 0].axhline(6.165, color="k", ls=":", lw=1.6, label="True $L_k = 6.165\\,\\mu$H")
    axes[1, 0].axhline(0.30, color="k", ls=":", lw=1.6, label="True $R_s = 0.30\\,\\Omega$")
    axes[0, 0].set_title("Initial-Guess Convergence — $\\hat{L}_k$ (MH-EKF $m=1,3,5$ + DT Comp)")
    axes[0, 0].set_ylabel("$\\hat{L}_k$ [$\\mu$H]"); axes[0, 0].legend(fontsize=7.5)
    axes[1, 0].set_title("Initial-Guess Convergence — $\\hat{R}_s$ (MH-EKF $m=1,3,5$ + DT Comp)")
    axes[1, 0].set_ylabel("$\\hat{R}_s$ [$\\Omega$]"); axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].legend(fontsize=7.5)

    # Right column: Real Altair PSIM SPS Dataset Validation
    k_psim = np.arange(len(sps_sweep))
    axes[0, 1].axhline(6.75, color="k", ls=":", lw=1.6, label="PSIM True $L_s = 6.75\\,\\mu$H")
    axes[1, 1].axhline(0.922, color="k", ls=":", lw=1.6, label="PSIM $R_{Ls}+4R_{DS(\\rm on)} = 0.922\\,\\Omega$")
    for m in ["FHA_KF_NoComp", "FHA_KF_DTComp", "MH_EKF_135_NoComp", "MH_EKF_135_DTComp"]:
        axes[0, 1].plot(k_psim, psim_hist[m]["Lk"], color=colors[m], lw=1.7 if "DTComp" in m else 1.2,
                        ls="-" if "DTComp" in m else "--", label=labels[m])
        axes[1, 1].plot(k_psim, psim_hist[m]["Rs"], color=colors[m], lw=1.7 if "DTComp" in m else 1.2,
                        ls="-" if "DTComp" in m else "--", label=labels[m])
    axes[0, 1].set_title("Real Altair PSIM SPS Dataset ($t_d = 300$ ns) — $\\hat{L}_k$")
    axes[0, 1].set_ylabel("$\\hat{L}_k$ [$\\mu$H]"); axes[0, 1].legend(fontsize=7.5)
    axes[1, 1].set_title("Real Altair PSIM SPS Dataset ($t_d = 300$ ns) — $\\hat{R}_s$")
    axes[1, 1].set_ylabel("$\\hat{R}_s$ [$\\Omega$]"); axes[1, 1].set_xlabel("PSIM Sample Index")
    axes[1, 1].legend(fontsize=7.5)

    fig.suptitle("Robustness: Wrong Initial-Guess Convergence & Real Altair PSIM Data Validation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_init_convergence_and_psim.png"))
    plt.close(fig)
    print(f"\n[OK] Saved 4 publication-grade figures to {FIG_DIR}")


if __name__ == "__main__":
    df1, saved1 = run_exp1_deadtime_ablation()
    df2 = run_exp2_parameter_sweep()
    exp3 = run_exp3_initial_guess_convergence()
    psim = run_exp4_real_psim_dataset()
    generate_figures(saved1, df1, df2, exp3, psim)
