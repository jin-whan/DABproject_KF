"""
Phase 4 Bench Utility: STM32G474RE Live UART CSV Logger & Portfolio Convergence Plotter
========================================================================================
Captures real-time CSV telemetry from NUCLEO-G474RE ST-LINK VCP (115200 bps):
  Header: t_ms,est_mode,cal_state,V2_ref,V2,I2,D0,D_eff,dt_mode,settled,Lk_uH,Rs_ohm,innov

Usage:
  1) Live capture from STM32 COM port:
       python uart_live_logger.py --port COM5 --duration 15 --out bench_run1.csv
  2) Re-plot an already captured CSV file (e.g., from bench or Phase 2 C simulation):
       python uart_live_logger.py --plot-only bench_run1.csv --Lk-ref 6.165 --Rs-ref 0.30
"""

import argparse
import os
import sys
import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def capture_uart(port: str, baud: int, duration_s: float, out_csv: str) -> str:
    try:
        import serial
    except ImportError:
        print("[ERROR] pyserial not installed. Run: pip install pyserial")
        sys.exit(1)

    print(f"[UART] Opening {port} @ {baud} bps for {duration_s:.1f} s -> {out_csv}")
    rows = []
    header = "t_ms,est_mode,cal_state,V2_ref,V2,I2,D0,D_eff,dt_mode,settled,Lk_uH,Rs_ohm,innov"
    with serial.Serial(port, baudrate=baud, timeout=0.5) as ser:
        t0 = time.time()
        while (time.time() - t0) < duration_s:
            line = ser.readline().decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("t_ms,"):
                header = line
                continue
            parts = line.split(",")
            if len(parts) == len(header.split(",")):
                rows.append(line)
                if len(rows) % 20 == 0:
                    print(f"  [{len(rows):4d}] {line}")

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(r + "\n")
    print(f"[UART] Captured {len(rows)} rows to {out_csv}")
    return out_csv


def plot_telemetry(csv_path: str, out_png: str, lk_ref: float | None = 6.165, rs_ref: float | None = None):
    df = pd.read_csv(csv_path)
    t_s = (df["t_ms"] - df["t_ms"].iloc[0]) * 1e-3

    fig, axes = plt.subplots(4, 1, figsize=(11, 9.5), sharex=True)

    # 1. Voltage sweep & Settling Gate
    ax = axes[0]
    ax.plot(t_s, df["V2_ref"], "k--", lw=1.2, label="$V_{2,\\rm ref}$")
    ax.plot(t_s, df["V2"], color="#1f77b4", lw=1.6, label="$V_2$ (AMC1311)")
    ax.fill_between(t_s, df["V2"].min() - 1, df["V2"].max() + 1,
                    where=(df["settled"] > 0), color="#2ca02c", alpha=0.14, label="Settling Gate ON")
    ax.set_ylabel("$V_2$ [V]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)
    ax.set_title("STM32G474RE Online $L_k, R_s$ Self-Calibration Telemetry", fontweight="bold")

    # 2. Output current & Phase shift (D0 vs D_eff)
    ax = axes[1]
    ax.plot(t_s, df["D0"], "k--", lw=1.3, label="Commanded $D_0$")
    ax.plot(t_s, df["D_eff"], color="#d62728", lw=1.6, label="DT-Compensated $D_{\\rm eff}$")
    ax.set_ylabel("Phase Ratio [p.u.]")
    ax2 = ax.twinx()
    ax2.plot(t_s, df["I2"], color="#9467bd", lw=1.2, alpha=0.8, label="$I_2$ [A] (TMCS1100)")
    ax2.set_ylabel("$I_2$ [A]", color="#9467bd")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, ncol=3)

    # 3. Inductance convergence
    ax = axes[2]
    ax.plot(t_s, df["Lk_uH"], color="#1f77b4", lw=2.0, label="Estimated $\\hat{L}_k$ [$\\mu$H]")
    if lk_ref is not None:
        ax.axhline(lk_ref, color="k", ls=":", lw=1.5, label=f"LCR Ref $L_k = {lk_ref:.3f}\\,\\mu$H")
    ax.set_ylabel("$\\hat{L}_k$ [$\\mu$H]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    # 4. Resistance convergence
    ax = axes[3]
    ax.plot(t_s, df["Rs_ohm"], color="#ff7f0e", lw=2.0, label="Estimated $\\hat{R}_{s,\\rm eff}$ [$\\Omega$]")
    if rs_ref is not None:
        ax.axhline(rs_ref, color="k", ls=":", lw=1.5, label=f"Ref $R_{{s,\\rm eff}} = {rs_ref:.3f}\\,\\Omega$")
    ax.set_ylabel("$\\hat{R}_s$ [$\\Omega$]")
    ax.set_xlabel("Elapsed Time [s]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    # Print final converged summary
    tail = df.iloc[-min(30, len(df)):]
    print(f"[PLOT] Saved {out_png}")
    print(f"[FINAL] Lk_hat = {tail['Lk_uH'].mean():.3f} +/- {tail['Lk_uH'].std():.4f} uH | "
          f"Rs_hat = {tail['Rs_ohm'].mean():.4f} +/- {tail['Rs_ohm'].std():.4f} Ohm")


def main():
    ap = argparse.ArgumentParser(description="STM32G474 DAB KF/EKF UART Telemetry Logger & Plotter")
    ap.add_argument("--port", type=str, default="COM3", help="Serial port (e.g. COM5)")
    ap.add_argument("--baud", type=int, default=115200, help="UART baud rate")
    ap.add_argument("--duration", type=float, default=15.0, help="Capture duration [s]")
    ap.add_argument("--out", type=str, default="bench_telemetry.csv", help="Output CSV path")
    ap.add_argument("--plot-only", type=str, default=None, help="Existing CSV path to plot without serial")
    ap.add_argument("--Lk-ref", type=float, default=6.165, help="Reference LCR Lk [uH]")
    ap.add_argument("--Rs-ref", type=float, default=None, help="Optional reference Rs [Ohm]")
    args = ap.parse_args()

    csv_path = args.plot_only if args.plot_only else capture_uart(args.port, args.baud, args.duration, args.out)
    out_png = os.path.splitext(csv_path)[0] + "_plot.png"
    plot_telemetry(csv_path, out_png, lk_ref=args.Lk_ref, rs_ref=args.Rs_ref)


if __name__ == "__main__":
    main()
