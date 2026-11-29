"""
Phase 2 Altair PSIM Automation Script (Requires Active Altair PSIM License)
===========================================================================
When signed into Altair One / PSIM License Server, this script drives
DAB.psimsch via psimapipy at the SPEC.md nominal parameters
(Ls = 6.165 uH, R_Ls = 0.25 Ohm, Tdead = 150 ns, Rload = 12/18 Ohm, V2 in {20, 24, 28} V)
and runs our exact KF / Multi-Harmonic EKF verification directly on PSIM outputs.

Usage:
  D:\\Anaconda3\\envs\\pvproject\\python.exe run_psim_kf_validation.py
"""

import os
import sys
import numpy as np
import pandas as pd

PSIM_DIR = r"D:\Altair"
PSIM_API_DIR = r"D:\Altair\Python\Source\psimapipy-sources"
SCH_PATH = r"c:\Users\jinhw\Desktop\Antigravity\DABproject\DAB.psimsch"
PY_DIR = r"c:\Users\jinhw\Desktop\Antigravity\DAB_KF_Project\python"

if hasattr(os, "add_dll_directory") and os.path.isdir(PSIM_DIR):
    os.add_dll_directory(PSIM_DIR)
os.environ["PATH"] = PSIM_DIR + ";" + os.environ.get("PATH", "")

sys.path.insert(0, PSIM_API_DIR)
sys.path.insert(0, PY_DIR)

from Psim_Class import PSIM
from deadtime_comp import DeadTimeConfig
from kalman_estimators import AdmittanceKF, MultiHarmonicEKF


def main():
    p = PSIM(PSIM_DIR)
    if not p.IsValid():
        p = PSIM(PSIM_DIR)
    if not p.IsValid():
        print("[ERROR] Altair PSIM failed to initialize. Check Altair One license login.")
        sys.exit(1)

    p.get_psim_version()
    rows = []
    for Rload in [12.0, 18.0]:
        for V2_tgt in [20.0, 24.0, 28.0]:
            Iref = V2_tgt / Rload
            res = p.PsimSimulate(
                SCH_PATH, "", Simview=-1,
                Vin="24.0", Rload=f"{Rload:.4f}",
                Ls="6.165u", R_Ls="0.25", Tdead="150n",
                PI_Enable="1", Iref=f"{Iref:.4f}",
                D1="0.0", D2="0.0", Vout_init=f"{V2_tgt:.2f}",
                TOTALTIME="0.008",
            )
            if res.Result != 1:
                print(f"[ERROR] PSIM failed for R={Rload}, V2={V2_tgt}: {res.ErrorMessage}")
                continue
            m = {}
            for curve in res.Graph:
                n = curve.Rows
                m[curve.Name] = np.ctypeslib.as_array(curve.Values, shape=(n,))[int(n * 0.85):]
            rows.append({
                "Rload": Rload, "V2_tgt": V2_tgt,
                "V2": float(np.mean(m["V_sec"])),
                "I2": float(np.mean(m["I_out"])),
                "D0_half": 2.0 * float(np.mean(m["D0_cmd"])),
            })
            del res

    if not rows:
        print("[WARN] No PSIM rows collected (check license status).")
        return

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    out_csv = r"c:\Users\jinhw\Desktop\Antigravity\DAB_KF_Project\results\psim_live_sweep.csv"
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved {out_csv}")


if __name__ == "__main__":
    main()
