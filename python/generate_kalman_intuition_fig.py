"""
Generate fig0c_kalman_intuition.png:
  - Left : Intuitive 1D Gaussian fusion of Prediction (P) + Measurement (R) -> Updated Posterior (smaller P)
  - Right: Intuitive EKF Jacobian (local tangent slope dh/dLk) mapping current innovation -> Lk correction
"""
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kalman_estimators import forward_current_multiharmonic, multiharmonic_h_and_jacobian_uH

ROOT = r"c:\Users\jinhw\Desktop\Antigravity\DAB_KF_Project"
FIG_DIR = os.path.join(ROOT, "figures")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160})


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))

    # ---- Left: Kalman Filter = Optimal Weighted Average of Two Uncertain Beliefs ----
    ax = axes[0]
    x = np.linspace(3.5, 8.5, 400)
    mu_pred, sig_pred = 5.2, 0.70   # Prior prediction (uncertain)
    mu_meas, sig_meas = 6.3, 0.45   # Sensor-implied estimate (less uncertain)
    P_pred = sig_pred ** 2
    R_eq = sig_meas ** 2
    K = P_pred / (P_pred + R_eq)
    mu_post = mu_pred + K * (mu_meas - mu_pred)
    sig_post = math.sqrt((1.0 - K) * P_pred)

    gauss = lambda xx, m, s: (1.0 / (s * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xx - m) / s) ** 2)

    ax.plot(x, gauss(x, mu_pred, sig_pred), color="#1f77b4", lw=2.2,
            label=f"① 예측(이전 믿음): $\\hat{{x}}_{{k|k-1}}={mu_pred:.1f}$, 분산 $P$ 큼")
    ax.fill_between(x, gauss(x, mu_pred, sig_pred), color="#1f77b4", alpha=0.12)

    ax.plot(x, gauss(x, mu_meas, sig_meas), color="#ff7f0e", lw=2.2, ls="--",
            label=f"② 센서 측정 정보: $y_k$ 기반, 노이즈 $R$")
    ax.fill_between(x, gauss(x, mu_meas, sig_meas), color="#ff7f0e", alpha=0.12)

    ax.plot(x, gauss(x, mu_post, sig_post), color="#2ca02c", lw=2.6,
            label=f"③ 보정(Update) 결과: $\\hat{{x}}_k={mu_post:.2f}$ ($K={K:.2f}$)\n     → 둘 다 합쳐서 분산 $P_k$ 가 더 뾰족해짐!")
    ax.fill_between(x, gauss(x, mu_post, sig_post), color="#2ca02c", alpha=0.18)

    ax.axvline(6.165, color="k", ls=":", lw=1.4, label="실제 참값 $L_k = 6.165\\,\\mu$H")
    ax.annotate("", xy=(mu_post, 0.85), xytext=(mu_pred, 0.85),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=2.0))
    ax.text(0.5 * (mu_pred + mu_post), 0.90, "$+K \\times$ (오차)", color="#2ca02c",
            ha="center", fontweight="bold", fontsize=9)

    ax.set_xlabel("추정 파라미터 값 $L_k$ [$\\mu$H]")
    ax.set_ylabel("확률 밀도 (신뢰도)")
    ax.set_title("(a) 칼만 필터의 직관: 불확실한 두 정보의 최적 가중 평균", fontweight="bold")
    ax.set_ylim(0, 1.35)
    ax.legend(fontsize=8.0, loc="upper left")

    # ---- Right: EKF Jacobian = Local Tangent Line Approximation ----
    ax2 = axes[1]
    lk_grid = np.linspace(3.5, 9.0, 200)
    phi = math.pi * 0.12
    V1, V2, Rs = 24.0, 24.0, 0.30
    i_curve = [forward_current_multiharmonic(V1, V2, phi, lk * 1e-6, Rs, harmonics=(1, 3, 5)) for lk in lk_grid]

    lk_hat = 4.6
    h_hat, dh_dLk, _ = multiharmonic_h_and_jacobian_uH(V1, V2, phi, lk_hat, Rs, harmonics=(1, 3, 5))
    i_true = forward_current_multiharmonic(V1, V2, phi, 6.165e-6, Rs, harmonics=(1, 3, 5))

    # Tangent line around lk_hat
    lk_tan = np.linspace(3.8, 7.2, 50)
    i_tan = h_hat + dh_dLk * (lk_tan - lk_hat)

    ax2.plot(lk_grid, i_curve, color="#1f77b4", lw=2.4, label="실제 비선형 관계 곡선 $I_2 = h(L_k, R_s)$")
    ax2.plot(lk_tan, i_tan, color="#d62728", lw=2.0, ls="--",
             label=f"현재점 $\\hat{{L}}_k={lk_hat}$ 에서의 접선 (기울기 = 야코비안 $H = \\partial h/\\partial L_k$)")
    ax2.plot(lk_hat, h_hat, "ro", ms=8, zorder=6, label="현재 추정치 예측 전류 $\\hat{y} = h(\\hat{L}_k)$")
    ax2.plot(6.165, i_true, "k*", ms=13, zorder=7, label="실제 보드 동작점 ($L_k=6.165\\,\\mu$H)")

    # Innovation arrow
    ax2.annotate("", xy=(lk_hat, i_true), xytext=(lk_hat, h_hat),
                 arrowprops=dict(arrowstyle="<->", color="#ff7f0e", lw=2.0))
    ax2.text(lk_hat - 0.12, 0.5 * (h_hat + i_true), "혁신(오차)\n$e = y - \\hat{y}$",
             color="#d95f02", ha="right", va="center", fontweight="bold", fontsize=8.8)

    # Step along tangent
    lk_next_tan = lk_hat + (i_true - h_hat) / dh_dLk
    ax2.plot([lk_hat, lk_next_tan], [i_true, i_true], color="#2ca02c", ls=":", lw=1.6)
    ax2.annotate("", xy=(lk_next_tan, i_true - 0.18), xytext=(lk_hat, i_true - 0.18),
                 arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=2.2))
    ax2.text(0.5 * (lk_hat + lk_next_tan), i_true - 0.34, "접선 기울기로 $\\hat{L}_k$ 보정!",
             color="#2ca02c", ha="center", fontweight="bold", fontsize=8.8)

    ax2.set_xlabel("직렬 인덕턴스 $L_k$ [$\\mu$H]")
    ax2.set_ylabel("출력 전류 $I_2$ [A]")
    ax2.set_title("(b) 확장 칼만 필터(EKF)의 직관: 접선(야코비안)으로 곡선을 직선 근사", fontweight="bold")
    ax2.set_ylim(1.1, 3.6)
    ax2.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("전기공학과 학부생을 위한 칼만 필터(KF) & 확장 칼만 필터(EKF) 핵심 직관",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig0c_kalman_intuition.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


if __name__ == "__main__":
    main()
