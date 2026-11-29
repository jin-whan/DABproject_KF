"""
Generate intuitive educational figures for electrical engineering undergraduates:
  1. fig0a_deadtime_waveforms.png
     - Actual switching waveforms vp(t), vs(t), iL(t) across 3 regimes:
       (a) Dual-ZVS (Matched 24V, D0=0.12)
       (b) Buck Secondary Hard-Switching (20V, D0=0.04 -> D_eff = D0 + D_dt)
       (c) Boost Primary Polarity Reversal (28V, D0=0.11 -> Coss cosine-arc reversal!)
  2. fig0b_harmonics_and_observability.png
     - Left : Square-wave Fourier synthesis (m=1 vs m=1,3,5 vs m=1..9) & resulting I2(D) error
     - Right: (Lk, Rs) Observability intersection curves for V2 = 20V, 24V, 28V
              (shows visually why 1 voltage cannot separate Lk & Rs, while 20/24/28V form an X!)
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dab_switching_sim import DABPlantParams, simulate_steady_state_sps, solve_d0_for_target_v2
from kalman_estimators import forward_current_multiharmonic

ROOT = r"c:\Users\jinhw\Desktop\Antigravity\DAB_KF_Project"
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Configure Korean font cleanly on Windows (Malgun Gothic)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160})


def make_fig0a_deadtime_waveforms():
    plant = DABPlantParams(V1=24.0, Lk=6.165e-6, Rs=0.30, t_dead=150e-9, C_oss=190e-12)

    cases = [
        (24.0, 0.12, "(a) 양측 ZVS 정상 (24V, $D_0=0.12$)\n$i_L(0)<0, i_L(t_\\phi)>0 \\Rightarrow D_{\\rm eff} \\approx D_0$"),
        (20.0, 0.04, "(b) 강압 2차측 ZVS 상실 (20V, $D_0=0.04$)\n$i_L(t_\\phi)<0 \\Rightarrow v_s$ 지연, $D_{\\rm eff} = D_0 + D_{dt}$"),
        (28.0, 0.11, "(c) 승압 1차측 극성 반전 (28V, $D_0=0.11$)\n$i_L$ 영점 교차 $\\Rightarrow C_{oss}$ 코사인 반전, $D_{\\rm eff} < D_0$"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 6.4), sharex="col")

    for col, (V2, D0, title) in enumerate(cases):
        r = simulate_steady_state_sps(plant, V2, D0, n_steps_half=1000, n_half_cycles=80, return_waveforms=True)
        # Zoom into the first 1.2 us (1200 ns) around both switching transitions!
        t_ns = r["t"] * 1e9
        mask = t_ns <= 1100.0
        tz = t_ns[mask]
        vp = r["vp"][mask]
        vs = r["vs"][mask]
        iL = r["iL"][mask]

        t_phi_ns = D0 * 5000.0

        # Top row: vp(t) and vs(t)
        ax = axes[0, col]
        ax.axvspan(0.0, 150.0, color="#ff9896", alpha=0.30, label="1차 데드타임 (0~150ns)")
        ax.axvspan(t_phi_ns, t_phi_ns + 150.0, color="#aec7e8", alpha=0.35, label="2차 데드타임 ($t_\\phi \\sim t_\\phi$+150ns)")
        ax.plot(tz, vp, color="#d62728", lw=2.0, label="$v_p(t)$ (1차 단자전압)")
        ax.plot(tz, vs, color="#1f77b4", lw=2.0, ls="--", label="$v_s(t)$ (2차 단자전압)")
        ax.axvline(t_phi_ns, color="#1f77b4", ls=":", lw=1.2, alpha=0.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_ylim(-32, 32)
        if col == 0:
            ax.set_ylabel("변압기 단자 전압 [V]")
        ax.text(0.97, 0.06, f"지령 $D_0$ = {D0:.3f}\n실효 $D_{{\\rm eff}}$ = {r['D_eff_meas']:.4f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888", alpha=0.9))
        if col == 0:
            ax.legend(fontsize=7.3, loc="lower left")

        # Bottom row: inductor current iL(t)
        ax2 = axes[1, col]
        ax2.axvspan(0.0, 150.0, color="#ff9896", alpha=0.30)
        ax2.axvspan(t_phi_ns, t_phi_ns + 150.0, color="#aec7e8", alpha=0.35)
        ax2.axhline(0.0, color="k", lw=1.0, ls="-")
        ax2.plot(tz, iL, color="#2ca02c", lw=2.0, label="인덕터 전류 $i_L(t)$")
        # Mark switching turn-off points
        ax2.plot(0.0, r["iL_at_0"], "ro", ms=6, label="$i_L(0)$ (1차 턴오프)")
        ax2.plot(t_phi_ns, r["iL_at_phi"], "bs", ms=6, label="$i_L(t_\\phi)$ (2차 턴오프)")
        ax2.set_xlabel("시간 $t$ [ns] (반주기 $T_{hs} = 5000$ ns 중 초반 확대)")
        if col == 0:
            ax2.set_ylabel("인덕터 전류 $i_L$ [A]")
            ax2.legend(fontsize=7.8, loc="lower right")
        ax2.set_xlim(-20, 1100)

    fig.suptitle("데드타임($t_d = 150$ ns) 구간에서 전류 극성에 따른 단자 전압 왜곡 메커니즘 (실제 스위칭 파형)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig0a_deadtime_waveforms.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def make_fig0b_harmonics_and_observability():
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # ---- Left: Square wave Fourier synthesis + I2(D) error ----
    ax = axes[0]
    D_grid = np.linspace(0.03, 0.35, 60)
    Lk_true = 6.165e-6
    Rs_true = 0.30
    V1, V2 = 24.0, 24.0
    # Exact steady-state current (m=1..99 odd harmonics matches exact time-domain RL ODE to <1e-5)
    harm_exact = tuple(range(1, 100, 2))
    i_exact = np.array([forward_current_multiharmonic(V1, V2, math.pi * d, Lk_true, Rs_true, harmonics=harm_exact) for d in D_grid])
    i_m1 = np.array([forward_current_multiharmonic(V1, V2, math.pi * d, Lk_true, Rs_true, harmonics=(1,)) for d in D_grid])
    i_m135 = np.array([forward_current_multiharmonic(V1, V2, math.pi * d, Lk_true, Rs_true, harmonics=(1, 3, 5)) for d in D_grid])
    i_m19 = np.array([forward_current_multiharmonic(V1, V2, math.pi * d, Lk_true, Rs_true, harmonics=(1, 3, 5, 7, 9)) for d in D_grid])

    err_m1 = 100.0 * (i_m1 - i_exact) / i_exact
    err_m135 = 100.0 * (i_m135 - i_exact) / i_exact
    err_m19 = 100.0 * (i_m19 - i_exact) / i_exact

    ax.axhline(0.0, color="k", lw=1.0, ls=":")
    ax.plot(D_grid, err_m1, color="#d62728", lw=2.2, label="FHA 1차 기본파만 사용 ($m=1$): -10~-14% 오차!")
    ax.plot(D_grid, err_m135, color="#1f77b4", lw=2.2, label="다중 고조파 ($m=1, 3, 5$): 오차 < 1% 수준!")
    ax.plot(D_grid, err_m19, color="#2ca02c", lw=2.0, ls="--", label="확장 다중 고조파 ($m=1, 3, 5, 7, 9$): 오차 < 0.3%")
    ax.axvspan(0.06, 0.17, color="#ffbb78", alpha=0.22, label="우리 보드 주요 운전 영역 (20~60W)")
    ax.set_xlabel("유효 위상비 $D_{\\rm eff}$ (반주기 기준)")
    ax.set_ylabel("출력 전류 모델 예측 오차 [%]")
    ax.set_title("(a) 왜 FHA($m=1$) 대신 다중 고조파($m=1,3,5$)를 쓰는가?", fontweight="bold")
    ax.set_ylim(-16, 3.5)
    ax.legend(fontsize=8.2, loc="lower right")

    # ---- Right: Observability (Lk, Rs) level curves at V2 = 20V, 24V, 28V ----
    ax2 = axes[1]
    plant_obs = DABPlantParams(V1=24.0, Lk=6.165e-6, Rs=0.30, t_dead=0.0, C_oss=0.0, R_load=12.0)

    Lk_mesh = np.linspace(5.0, 7.2, 220)
    Rs_mesh = np.linspace(0.0, 1.0, 220)
    LK, RS = np.meshgrid(Lk_mesh, Rs_mesh)

    colors_v = [(20.0, "#1f77b4", "강압 $V_2 = 20$ V ($V_1\\cos\\phi - V_2 > 0$)"),
                (24.0, "#2ca02c", "정합 $V_2 = 24$ V ($V_1\\cos\\phi - V_2 \\approx 0$, 수직선!)"),
                (28.0, "#d62728", "승압 $V_2 = 28$ V ($V_1\\cos\\phi - V_2 < 0$)")]

    for V2_val, col_c, lbl in colors_v:
        ss = solve_d0_for_target_v2(plant_obs, V2_val, 12.0)
        phi = math.pi * ss["D0_half"]
        I2_meas = forward_current_multiharmonic(24.0, V2_val, phi, 6.165e-6, 0.30, harmonics=(1, 3, 5))

        # Vectorized h(LK, RS)
        omega_uH = 2.0 * math.pi * 100e3 * 1e-6
        XL = omega_uH * LK
        H_grid = np.zeros_like(LK)
        for m in (1, 3, 5):
            cm = (8.0 / (m * m * math.pi * math.pi))
            Xm = m * XL
            H_grid += cm * (24.0 * (Xm * math.sin(m * phi) + RS * math.cos(m * phi)) - V2_val * RS) / (RS * RS + Xm * Xm)

        cs = ax2.contour(LK, RS, H_grid - I2_meas, levels=[0.0], colors=[col_c], linewidths=2.4)
        # Proxy line for legend
        ax2.plot([], [], color=col_c, lw=2.4, label=lbl)

    ax2.plot(6.165, 0.30, "k*", ms=14, zorder=10, label="유일한 해(교점): $L_k=6.165\\,\\mu$H, $R_s=0.30\\,\\Omega$")
    ax2.set_xlabel("직렬 인덕턴스 $L_k$ [$\\mu$H]")
    ax2.set_ylabel("등가 직렬 저항 $R_s$ [$\\Omega$]")
    ax2.set_title("(b) 왜 전압을 20V → 24V → 28V로 바꿔야만 구할 수 있는가?", fontweight="bold")
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.suptitle("다중 고조파 모델의 필요성 및 전압 스위핑 기반 관측성(Observability) 원리",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig0b_harmonics_and_observability.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


if __name__ == "__main__":
    make_fig0a_deadtime_waveforms()
    make_fig0b_harmonics_and_observability()
