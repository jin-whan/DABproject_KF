"""
Kalman Filter & Multi-Harmonic Extended Kalman Filter Estimators for DAB (Lk, Rs)
=================================================================================
Implements all architectures required by SPEC.md Section 4 & Phase 1:
  1. Stage 1A: FHA 2x2 Linear Admittance KF (No Dead-Time Compensation)
  2. Stage 1B: FHA 2x2 Linear Admittance KF (With Dead-Time Compensation)
  3. Stage 2 : Multi-Harmonic (m = 1, 3, 5) EKF (With Dead-Time Compensation)
               (Also supports configurable harmonic set, e.g. m=(1,3,5,7,9))

Robustness features (matched 1:1 with STM32G474 float32 C implementation):
  - Joseph Form covariance update: P = (I - K*H) P (I - K*H)^T + K * R * K^T
  - Explicit symmetrization & diagonal positivity floor
  - Scaled EKF state x = [Lk_uH, Rs_ohm]^T so both states and Jacobians are O(1)
  - Trust-region per-tick step clamping (prevents collinear single-voltage overshoot!)
  - Adaptive measurement variance R_eff inflation inside non-invertible dead-time
    transition zones (Buck-SecZeroCross plateau & Pri-PolRev notch) so high-accuracy
    ZVS / full-hard-switching points dominate while transition points gently assist!
  - Physical clamping: Lk in [1.0, 20.0] uH, Rs in [0.01, 5.0] Ohm
  - Settling Gate (|Delta V2| <= 50 mV) + Minimum Load Guard (I2 >= I2_min, D0 >= D0_min)
"""

from dataclasses import dataclass
import math
import numpy as np

from deadtime_comp import (
    DeadTimeConfig,
    compute_effective_phase,
    MODE_BUCK_SEC_CLAMP,
    MODE_PRI_POL_REV,
)


def forward_current_multiharmonic(
    V1: float,
    V2: float,
    phi_eff: float,
    Lk: float,
    Rs: float,
    f_sw: float = 100e3,
    n: float = 1.0,
    harmonics: tuple[int, ...] = (1, 3, 5),
    delta1: float = 0.0,
    delta2: float = 0.0,
) -> float:
    omega = 2.0 * math.pi * f_sw
    XL = omega * Lk
    inv_pi2 = 1.0 / (math.pi * math.pi)
    total = 0.0
    for m in harmonics:
        cm = (8.0 * n * inv_pi2) / (m * m)
        if delta1 != 0.0:
            cm *= math.cos(0.5 * m * delta1)
        if delta2 != 0.0:
            cm *= math.cos(0.5 * m * delta2)
        Xm = m * XL
        sm = math.sin(m * phi_eff)
        qm = math.cos(m * phi_eff)
        num = V1 * (Xm * sm + Rs * qm) - n * V2 * Rs
        den = Rs * Rs + Xm * Xm
        total += cm * (num / max(den, 1e-12))
    return total


def multiharmonic_h_and_jacobian_uH(
    V1: float,
    V2: float,
    phi_eff: float,
    Lk_uH: float,
    Rs: float,
    f_sw: float = 100e3,
    n: float = 1.0,
    harmonics: tuple[int, ...] = (1, 3, 5),
    delta1: float = 0.0,
    delta2: float = 0.0,
) -> tuple[float, float, float]:
    omega_uH = 2.0 * math.pi * f_sw * 1e-6
    XL = omega_uH * Lk_uH
    inv_pi2 = 1.0 / (math.pi * math.pi)

    h_val = 0.0
    dh_dLk = 0.0
    dh_dRs = 0.0

    for m in harmonics:
        cm = (8.0 * n * inv_pi2) / (m * m)
        if delta1 != 0.0:
            cm *= math.cos(0.5 * m * delta1)
        if delta2 != 0.0:
            cm *= math.cos(0.5 * m * delta2)

        Xm = m * XL
        dXm_dLk = m * omega_uH
        sm = math.sin(m * phi_eff)
        qm = math.cos(m * phi_eff)

        Am = V1 * qm - n * V2
        Nm = V1 * sm * Xm + Am * Rs
        Dm = max(Rs * Rs + Xm * Xm, 1e-12)
        inv_Dm = 1.0 / Dm
        inv_Dm2 = inv_Dm * inv_Dm

        h_val += cm * Nm * inv_Dm
        dh_dLk += cm * dXm_dLk * (V1 * sm * Dm - 2.0 * Xm * Nm) * inv_Dm2
        dh_dRs += cm * (Am * Dm - 2.0 * Rs * Nm) * inv_Dm2

    return h_val, dh_dLk, dh_dRs


@dataclass
class SettlingGate:
    v_thresh: float = 0.05       # 50 mV settling threshold
    settle_ticks_req: int = 5    # Consecutive settled ticks required
    i2_min: float = 0.9          # Minimum load current [A]
    d0_min: float = 0.03         # Minimum half-period phase shift
    alpha_slow: float = 0.25
    v2_prev_slow: float = 0.0
    settled_cnt: int = 0
    initialized: bool = False

    def reset(self):
        self.v2_prev_slow = 0.0
        self.settled_cnt = 0
        self.initialized = False

    def check(self, V2: float, I2: float, D0_half: float) -> bool:
        if not self.initialized:
            self.v2_prev_slow = V2
            self.initialized = True
            self.settled_cnt = 0
            return False

        dv = abs(V2 - self.v2_prev_slow)
        self.v2_prev_slow = (1.0 - self.alpha_slow) * self.v2_prev_slow + self.alpha_slow * V2

        if dv <= self.v_thresh and I2 >= self.i2_min and D0_half >= self.d0_min:
            self.settled_cnt = min(self.settled_cnt + 1, 1000)
        else:
            self.settled_cnt = 0

        return self.settled_cnt >= self.settle_ticks_req


class AdmittanceKF:
    """
    Stage 1: FHA 2x2 Linear Admittance Kalman Filter (SPEC.md Section 4 Stage 1).
    State: x = [B, G]^T where Y = G - j*B = 1 / (Rs + j*XL).
    """

    def __init__(
        self,
        Lk0_uH: float = 6.165,
        Rs0_ohm: float = 0.30,
        f_sw: float = 100e3,
        n: float = 1.0,
        use_dt_comp: bool = True,
        dt_cfg: DeadTimeConfig | None = None,
        Q_diag: tuple[float, float] = (5e-7, 5e-7),
        R_meas: float = 1e-2,
        P0_diag: tuple[float, float] = (2e-2, 2e-2),
        Lk_bounds_uH: tuple[float, float] = (1.0, 20.0),
        Rs_bounds_ohm: tuple[float, float] = (0.01, 5.0),
    ):
        self.f_sw = f_sw
        self.omega = 2.0 * math.pi * f_sw
        self.n = n
        self.use_dt_comp = use_dt_comp
        self.dt_cfg = dt_cfg if dt_cfg is not None else DeadTimeConfig(f_sw=f_sw, n=n)
        self.Q = np.diag(Q_diag).astype(np.float64)
        self.R = float(R_meas)
        self.Lk_min, self.Lk_max = Lk_bounds_uH
        self.Rs_min, self.Rs_max = Rs_bounds_ohm

        self.reset(Lk0_uH, Rs0_ohm, P0_diag)

    def reset(self, Lk0_uH: float, Rs0_ohm: float, P0_diag: tuple[float, float] = (2e-2, 2e-2)):
        XL0 = self.omega * (Lk0_uH * 1e-6)
        Z2 = Rs0_ohm * Rs0_ohm + XL0 * XL0
        self.x = np.array([XL0 / Z2, Rs0_ohm / Z2], dtype=np.float64)
        self.P = np.diag(P0_diag).astype(np.float64)
        self.Lk_uH = float(Lk0_uH)
        self.Rs_ohm = float(Rs0_ohm)
        self.last_D_eff = 0.0
        self.last_innov = 0.0
        self.last_mode = 0

    def _map_to_params(self):
        B, G = float(self.x[0]), float(self.x[1])
        denom = G * G + B * B
        if denom < 1e-8:
            return
        Rs_raw = G / denom
        XL_raw = B / denom
        Lk_raw_uH = (XL_raw / self.omega) * 1e6

        Lk_clamped = max(self.Lk_min, min(self.Lk_max, Lk_raw_uH))
        Rs_clamped = max(self.Rs_min, min(self.Rs_max, Rs_raw))
        self.Lk_uH = Lk_clamped
        self.Rs_ohm = Rs_clamped

        if Lk_clamped != Lk_raw_uH or Rs_clamped != Rs_raw:
            XLc = self.omega * (Lk_clamped * 1e-6)
            Z2c = Rs_clamped * Rs_clamped + XLc * XLc
            self.x[0] = XLc / Z2c
            self.x[1] = Rs_clamped / Z2c

    def update(self, V1: float, V2: float, I2_meas: float, D0_half: float, gate_ok: bool = True) -> dict:
        if self.use_dt_comp:
            dt_res = compute_effective_phase(
                V1, V2, D0_half, self.Lk_uH * 1e-6, self.Rs_ohm, self.dt_cfg
            )
            phi_eff = dt_res.phi_eff
            c_d = math.cos(0.5 * dt_res.delta1) * math.cos(0.5 * dt_res.delta2)
            self.last_D_eff = dt_res.D_eff
            self.last_mode = dt_res.mode
        else:
            phi_eff = math.pi * D0_half
            c_d = 1.0
            self.last_D_eff = D0_half
            self.last_mode = 0

        if not gate_ok:
            return {
                "Lk_uH": self.Lk_uH, "Rs_ohm": self.Rs_ohm,
                "D_eff": self.last_D_eff, "innov": 0.0, "updated": False, "mode": self.last_mode,
            }

        # Adaptive measurement noise in non-invertible dead-time clamping/reversal transitions
        R_eff = self.R
        if self.use_dt_comp:
            if self.last_mode == MODE_BUCK_SEC_CLAMP:
                R_eff = self.R * 25.0
            elif self.last_mode == MODE_PRI_POL_REV:
                R_eff = self.R * 9.0

        # 1. Predict
        P_pred = self.P + self.Q

        # 2. Observation matrix H_k
        k_fha = (8.0 * self.n / (math.pi * math.pi)) * c_d
        H = np.array([
            k_fha * V1 * math.sin(phi_eff),
            k_fha * (V1 * math.cos(phi_eff) - self.n * V2),
        ], dtype=np.float64)

        y_hat = float(H @ self.x)
        innov = I2_meas - y_hat

        S = float((H @ P_pred) @ H) + R_eff
        K = (P_pred @ H) / max(S, 1e-12)

        # Trust-region step limit on admittance delta
        dx = K * innov
        dx[0] = max(-0.025, min(0.025, float(dx[0])))
        dx[1] = max(-0.015, min(0.015, float(dx[1])))
        self.x = self.x + dx

        # Joseph Form covariance update
        I_KH = np.eye(2) - np.outer(K, H)
        P_new = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * R_eff
        P_new = 0.5 * (P_new + P_new.T)
        P_new[0, 0] = max(P_new[0, 0], 1e-10)
        P_new[1, 1] = max(P_new[1, 1], 1e-10)
        self.P = P_new

        self._map_to_params()
        self.last_innov = innov

        return {
            "Lk_uH": self.Lk_uH, "Rs_ohm": self.Rs_ohm,
            "D_eff": self.last_D_eff, "innov": innov, "updated": True, "mode": self.last_mode,
        }


class MultiHarmonicEKF:
    """
    Stage 2: Dead-Time-Compensated Multi-Harmonic (m = 1, 3, 5) EKF (SPEC.md Section 4 Stage 2).
    Scaled state vector: x = [Lk_uH, Rs_ohm]^T (both O(1) for optimal float32 conditioning).
    """

    def __init__(
        self,
        Lk0_uH: float = 6.165,
        Rs0_ohm: float = 0.30,
        f_sw: float = 100e3,
        n: float = 1.0,
        harmonics: tuple[int, ...] = (1, 3, 5),
        use_dt_comp: bool = True,
        dt_cfg: DeadTimeConfig | None = None,
        Q_diag: tuple[float, float] = (4e-4, 2e-4),
        R_meas: float = 1e-2,
        P0_diag: tuple[float, float] = (4.0, 0.25),
        Lk_bounds_uH: tuple[float, float] = (1.0, 20.0),
        Rs_bounds_ohm: tuple[float, float] = (0.01, 5.0),
    ):
        self.f_sw = f_sw
        self.n = n
        self.harmonics = harmonics
        self.use_dt_comp = use_dt_comp
        self.dt_cfg = dt_cfg if dt_cfg is not None else DeadTimeConfig(f_sw=f_sw, n=n)
        self.Q = np.diag(Q_diag).astype(np.float64)
        self.R = float(R_meas)
        self.Lk_min, self.Lk_max = Lk_bounds_uH
        self.Rs_min, self.Rs_max = Rs_bounds_ohm

        self.reset(Lk0_uH, Rs0_ohm, P0_diag)

    def reset(self, Lk0_uH: float, Rs0_ohm: float, P0_diag: tuple[float, float] = (4.0, 0.25)):
        self.x = np.array([float(Lk0_uH), float(Rs0_ohm)], dtype=np.float64)
        self.P = np.diag(P0_diag).astype(np.float64)
        self.Lk_uH = float(Lk0_uH)
        self.Rs_ohm = float(Rs0_ohm)
        self.last_D_eff = 0.0
        self.last_innov = 0.0
        self.last_mode = 0

    def update(self, V1: float, V2: float, I2_meas: float, D0_half: float, gate_ok: bool = True) -> dict:
        if self.use_dt_comp:
            dt_res = compute_effective_phase(
                V1, V2, D0_half, self.Lk_uH * 1e-6, self.Rs_ohm, self.dt_cfg
            )
            phi_eff = dt_res.phi_eff
            d1, d2 = dt_res.delta1, dt_res.delta2
            self.last_D_eff = dt_res.D_eff
            self.last_mode = dt_res.mode
        else:
            phi_eff = math.pi * D0_half
            d1, d2 = 0.0, 0.0
            self.last_D_eff = D0_half
            self.last_mode = 0

        if not gate_ok:
            return {
                "Lk_uH": self.Lk_uH, "Rs_ohm": self.Rs_ohm,
                "D_eff": self.last_D_eff, "innov": 0.0, "updated": False, "mode": self.last_mode,
            }

        # Adaptive measurement variance inflation in dead-time transition zones
        R_eff = self.R
        if self.use_dt_comp:
            if self.last_mode == MODE_BUCK_SEC_CLAMP:
                # Non-invertible zero-crossing clamping plateau (D_eff depends on alpha=Rs/2fLk)
                R_eff = self.R * 16.0
            elif self.last_mode == MODE_PRI_POL_REV:
                # Cosine-arc LC reversal model is accurate to ~0.0005 -> mild 3x inflation
                R_eff = self.R * 3.0

        # 1. Predict
        P_pred = self.P + self.Q

        # 2. Nonlinear observation & exact analytical Jacobian
        y_hat, dh_dLk, dh_dRs = multiharmonic_h_and_jacobian_uH(
            V1, V2, phi_eff, self.x[0], self.x[1],
            f_sw=self.f_sw, n=self.n, harmonics=self.harmonics,
            delta1=d1, delta2=d2,
        )
        H = np.array([dh_dLk, dh_dRs], dtype=np.float64)
        innov = I2_meas - y_hat

        # Scalar innovation variance S = H P H^T + R_eff
        S = float((H @ P_pred) @ H) + R_eff
        K = (P_pred @ H) / max(S, 1e-12)

        # Trust-region step clamping (prevents single-voltage collinear overshoot)
        dx = K * innov
        dx[0] = max(-0.35, min(0.35, float(dx[0])))
        dx[1] = max(-0.06, min(0.06, float(dx[1])))

        x_new = self.x + dx
        x_new[0] = max(self.Lk_min, min(self.Lk_max, float(x_new[0])))
        x_new[1] = max(self.Rs_min, min(self.Rs_max, float(x_new[1])))
        self.x = x_new

        # Joseph Form covariance update
        I_KH = np.eye(2) - np.outer(K, H)
        P_new = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * R_eff
        P_new = 0.5 * (P_new + P_new.T)
        P_new[0, 0] = max(P_new[0, 0], 1e-8)
        P_new[1, 1] = max(P_new[1, 1], 1e-8)
        self.P = P_new

        self.Lk_uH = float(self.x[0])
        self.Rs_ohm = float(self.x[1])
        self.last_innov = innov

        return {
            "Lk_uH": self.Lk_uH, "Rs_ohm": self.Rs_ohm,
            "D_eff": self.last_D_eff, "innov": innov, "updated": True, "mode": self.last_mode,
        }
