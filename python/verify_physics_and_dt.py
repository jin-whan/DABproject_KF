"""
Diagnostic verification of:
  1. Analytical Dead-Time Compensation model vs Switching-Level Simulator
     across Buck (20V), Matched (24V), Boost (28V) at t_d = 150 ns & 300 ns
  2. Multi-Harmonic EKF analytical Jacobian vs finite-difference Jacobian
  3. Forward I2 accuracy: FHA(no-comp) vs FHA(dt-comp) vs MH-135(dt-comp) vs MH-13579(dt-comp)
"""
import math
import numpy as np
from dab_switching_sim import DABPlantParams, simulate_steady_state_sps
from deadtime_comp import DeadTimeConfig, compute_effective_phase, MODE_NAMES
from kalman_estimators import forward_current_multiharmonic, multiharmonic_h_and_jacobian_uH


def check_jacobian():
    print("=== 1. Analytical Jacobian Verification (vs Central Finite Differences) ===")
    eps = 1e-6
    for V2 in [20.0, 24.0, 28.0]:
        for D0 in [0.08, 0.16, 0.28]:
            phi = math.pi * D0
            h0, jL, jR = multiharmonic_h_and_jacobian_uH(24.0, V2, phi, 6.165, 0.30, harmonics=(1, 3, 5))
            hLp, _, _ = multiharmonic_h_and_jacobian_uH(24.0, V2, phi, 6.165 + eps, 0.30, harmonics=(1, 3, 5))
            hLm, _, _ = multiharmonic_h_and_jacobian_uH(24.0, V2, phi, 6.165 - eps, 0.30, harmonics=(1, 3, 5))
            hRp, _, _ = multiharmonic_h_and_jacobian_uH(24.0, V2, phi, 6.165, 0.30 + eps, harmonics=(1, 3, 5))
            hRm, _, _ = multiharmonic_h_and_jacobian_uH(24.0, V2, phi, 6.165, 0.30 - eps, harmonics=(1, 3, 5))
            fdL = (hLp - hLm) / (2.0 * eps)
            fdR = (hRp - hRm) / (2.0 * eps)
            assert abs(jL - fdL) < 1e-7 and abs(jR - fdR) < 1e-7, f"Mismatch: {jL} vs {fdL}, {jR} vs {fdR}"
    print("  [PASS] Analytical Jacobian matches central FD to < 1e-7 across all test points!\n")


def check_deadtime_and_forward_model(t_dead_ns: float = 150.0, Rs: float = 0.30, Lk_uH: float = 6.165):
    print(f"=== 2. Dead-Time Model & Forward I2 Check (Lk={Lk_uH} uH, Rs={Rs} Ohm, t_d={t_dead_ns} ns) ===")
    plant = DABPlantParams(
        V1=24.0, n=1.0, f_sw=100e3,
        Lk=Lk_uH * 1e-6, Rs=Rs, t_dead=t_dead_ns * 1e-9,
        R_ds_on=0.0, V_diode=0.0, R_diode=0.0, C_oss=190e-12, Lm=0.0
    )
    dt_cfg = DeadTimeConfig(f_sw=100e3, n=1.0, t_dead=t_dead_ns * 1e-9, C_oss=190e-12, enable_coss=True)

    print(f"{'V2':>4} {'D0':>6} | {'Deff_sim':>8} {'Deff_mod':>8} {'err_D':>7} | {'I2_sim':>7} | "
          f"{'FHA_no%':>8} {'FHA_dt%':>8} {'MH135%':>8} {'MH13579%':>8} | Mode")

    for V2 in [20.0, 24.0, 28.0]:
        for D0 in [0.05, 0.07, 0.09, 0.12, 0.16, 0.22]:
            sim = simulate_steady_state_sps(plant, V2, D0, n_steps_half=1000, n_half_cycles=80)
            dt_res = compute_effective_phase(24.0, V2, D0, Lk_uH * 1e-6, Rs, dt_cfg)
            i2_sim = sim["I2_avg"]
            if i2_sim < 0.2:
                continue

            i_fha_no = forward_current_multiharmonic(24.0, V2, math.pi * D0, Lk_uH * 1e-6, Rs, harmonics=(1,))
            i_fha_dt = forward_current_multiharmonic(24.0, V2, dt_res.phi_eff, Lk_uH * 1e-6, Rs, harmonics=(1,))
            i_mh135 = forward_current_multiharmonic(24.0, V2, dt_res.phi_eff, Lk_uH * 1e-6, Rs, harmonics=(1, 3, 5))
            i_mh13579 = forward_current_multiharmonic(24.0, V2, dt_res.phi_eff, Lk_uH * 1e-6, Rs, harmonics=(1, 3, 5, 7, 9))

            e_fha_no = 100.0 * (i_fha_no - i2_sim) / i2_sim
            e_fha_dt = 100.0 * (i_fha_dt - i2_sim) / i2_sim
            e_mh135 = 100.0 * (i_mh135 - i2_sim) / i2_sim
            e_mh13579 = 100.0 * (i_mh13579 - i2_sim) / i2_sim
            print(f"{V2:4.0f} {D0:6.3f} | {sim['D_eff_meas']:8.4f} {dt_res.D_eff:8.4f} {dt_res.D_eff-sim['D_eff_meas']:+7.4f} | "
                  f"{i2_sim:7.3f} | {e_fha_no:+7.2f}% {e_fha_dt:+7.2f}% {e_mh135:+7.2f}% {e_mh13579:+7.2f}% | {MODE_NAMES[dt_res.mode]}")
    print()


if __name__ == "__main__":
    check_jacobian()
    check_deadtime_and_forward_model(t_dead_ns=150.0, Rs=0.30, Lk_uH=6.165)
    check_deadtime_and_forward_model(t_dead_ns=300.0, Rs=0.30, Lk_uH=6.165)
