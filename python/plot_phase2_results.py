"""
Generates Publication-Grade Phase 2 Figure (fig5_phase2_c99_realtime_sim.png)
from the Pure C99 (float32, TCC) 100 kHz Switching-Level Closed-Loop Simulation CSVs.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"c:\Users\jinhw\Desktop\Antigravity\DAB_KF_Project"
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160})


def main():
    df_18_no  = pd.read_csv(os.path.join(RES_DIR, "phase2_rt_fha_nocomp_18ohm.csv"))
    df_18_ekf = pd.read_csv(os.path.join(RES_DIR, "phase2_rt_ekf135_dtcomp_18ohm.csv"))
    df_12_lo  = pd.read_csv(os.path.join(RES_DIR, "phase2_rt_ekf135_dtcomp_12ohm.csv"))
    df_12_hi  = pd.read_csv(os.path.join(RES_DIR, "phase2_rt_init_high_12ohm.csv"))

    fig, axes = plt.subplots(4, 2, figsize=(14, 10.5), sharex="col")

    # Left column: 18 Ohm Light-Medium Load (Severe Dead-Time Distortion: FHA No-DT vs MH-EKF DT-Comp)
    t_l = df_18_ekf["t_ms"] * 1e-3
    axes[0, 0].plot(t_l, df_18_ekf["V2_ref"], "k--", lw=1.2, label="$V_{2,\\rm ref}$")
    axes[0, 0].plot(t_l, df_18_ekf["V2"], color="#1f77b4", lw=1.5, label="$V_2$ (12-bit+16xOS+EMA)")
    axes[0, 0].fill_between(t_l, 18.5, 29.5, where=(df_18_ekf["settled"] > 0), color="#2ca02c", alpha=0.14, label="Settling Gate ON")
    axes[0, 0].set_ylim(18.5, 29.5); axes[0, 0].set_ylabel("$V_2$ [V]")
    axes[0, 0].set_title("Phase 2 Pure C99 (`float32`): $R_{\\rm load}=18\\,\\Omega$ ($t_d=150$ ns, Dead-Time Severe)")
    axes[0, 0].legend(fontsize=8, loc="upper left", ncol=2)

    axes[1, 0].plot(t_l, df_18_ekf["D0"], "k--", lw=1.3, label="Commanded $D_0$")
    axes[1, 0].plot(t_l, df_18_ekf["D_eff"], color="#d62728", lw=1.6, label="DT-Compensated $D_{\\rm eff}$")
    axes[1, 0].set_ylabel("Phase Ratio [p.u.]"); axes[1, 0].legend(fontsize=8, loc="upper left")

    axes[2, 0].axhline(6.165, color="k", ls=":", lw=1.5, label="True $L_k = 6.165\\,\\mu$H")
    axes[2, 0].plot(t_l, df_18_no["Lk_uH"], color="#7f7f7f", ls="--", lw=1.4, label="FHA KF (No DT Comp)")
    axes[2, 0].plot(t_l, df_18_ekf["Lk_uH"], color="#1f77b4", lw=2.0, label="MH-EKF $m=1,3,5$ (DT Comp)")
    axes[2, 0].set_ylabel("$\\hat{L}_k$ [$\\mu$H]"); axes[2, 0].set_ylim(3.0, 7.2); axes[2, 0].legend(fontsize=8)

    axes[3, 0].axhline(0.3004, color="k", ls=":", lw=1.5, label="True $R_{s,\\rm eff} = 0.3004\\,\\Omega$")
    axes[3, 0].plot(t_l, df_18_no["Rs_ohm"], color="#7f7f7f", ls="--", lw=1.4, label="FHA KF (No DT Comp)")
    axes[3, 0].plot(t_l, df_18_ekf["Rs_ohm"], color="#ff7f0e", lw=2.0, label="MH-EKF $m=1,3,5$ (DT Comp)")
    axes[3, 0].set_ylabel("$\\hat{R}_s$ [$\\Omega$]"); axes[3, 0].set_xlabel("Time [s]")
    axes[3, 0].set_ylim(0.0, 1.45); axes[3, 0].legend(fontsize=8)

    # Right column: 12 Ohm Medium Load — Bidirectional Wrong Initial-Guess Convergence (Low vs High)
    t_r = df_12_lo["t_ms"] * 1e-3
    axes[0, 1].plot(t_r, df_12_lo["V2_ref"], "k--", lw=1.2, label="$V_{2,\\rm ref}$")
    axes[0, 1].plot(t_r, df_12_lo["V2"], color="#1f77b4", lw=1.5, label="$V_2$ (12-bit+16xOS+EMA)")
    axes[0, 1].fill_between(t_r, 18.5, 29.5, where=(df_12_lo["settled"] > 0), color="#2ca02c", alpha=0.14, label="Settling Gate ON")
    axes[0, 1].set_ylim(18.5, 29.5); axes[0, 1].set_ylabel("$V_2$ [V]")
    axes[0, 1].set_title("Phase 2 Pure C99 (`float32`): $R_{\\rm load}=12\\,\\Omega$ (Init Low vs High Convergence)")
    axes[0, 1].legend(fontsize=8, loc="upper left", ncol=2)

    axes[1, 1].plot(t_r, df_12_lo["D0"], "k--", lw=1.3, label="Commanded $D_0$")
    axes[1, 1].plot(t_r, df_12_lo["D_eff"], color="#d62728", lw=1.6, label="DT-Compensated $D_{\\rm eff}$")
    axes[1, 1].set_ylabel("Phase Ratio [p.u.]"); axes[1, 1].legend(fontsize=8, loc="upper left")

    axes[2, 1].axhline(6.165, color="k", ls=":", lw=1.5, label="True $L_k = 6.165\\,\\mu$H")
    axes[2, 1].plot(t_r, df_12_lo["Lk_uH"], color="#1f77b4", lw=2.0, label="Init Low (4.0 $\\mu$H, 0.05 $\\Omega$)")
    axes[2, 1].plot(t_r, df_12_hi["Lk_uH"], color="#2ca02c", lw=2.0, ls="-.", label="Init High (9.0 $\\mu$H, 1.00 $\\Omega$)")
    axes[2, 1].set_ylabel("$\\hat{L}_k$ [$\\mu$H]"); axes[2, 1].set_ylim(3.5, 9.5); axes[2, 1].legend(fontsize=8)

    axes[3, 1].axhline(0.3004, color="k", ls=":", lw=1.5, label="True $R_{s,\\rm eff} = 0.3004\\,\\Omega$")
    axes[3, 1].plot(t_r, df_12_lo["Rs_ohm"], color="#1f77b4", lw=2.0, label="Init Low (4.0 $\\mu$H, 0.05 $\\Omega$)")
    axes[3, 1].plot(t_r, df_12_hi["Rs_ohm"], color="#2ca02c", lw=2.0, ls="-.", label="Init High (9.0 $\\mu$H, 1.00 $\\Omega$)")
    axes[3, 1].set_ylabel("$\\hat{R}_s$ [$\\Omega$]"); axes[3, 1].set_xlabel("Time [s]")
    axes[3, 1].set_ylim(0.0, 1.15); axes[3, 1].legend(fontsize=8)

    fig.suptitle("Phase 2 Real-Time 100 kHz Switching-Level Verification (Pure C99 float32, 12-bit ADC + 16x OS + PI)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png = os.path.join(FIG_DIR, "fig5_phase2_c99_realtime_sim.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[OK] Saved {out_png}")


if __name__ == "__main__":
    main()
