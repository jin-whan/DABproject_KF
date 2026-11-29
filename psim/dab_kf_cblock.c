/**
 * @file    dab_kf_cblock.c
 * @brief   Altair PSIM Simplified C-Block (or General C-Block) Real-Time Controller
 *          & Online Dead-Time-Compensated Lk / Rs Kalman Filter Estimator.
 *
 * How to drop into Altair PSIM (DAB.psimsch -> DAB_KF.psimsch):
 *   1. Place a "Simplified C Block" (Elements -> Other -> Function Blocks -> Simplified C Block)
 *      with 4 inputs and 7 outputs:
 *        Inputs :
 *          x[0] = V1_meas    [V] (Primary DC bus voltage, e.g. 24 V)
 *          x[1] = V2_meas    [V] (Output voltage V_sec)
 *          x[2] = I2_meas    [A] (Output load current I_out)
 *          x[3] = Est_Mode   [0..3] (0=FHA_NoDT, 1=FHA_DT, 2=EKF_NoDT, 3=EKF_DT)
 *        Outputs:
 *          y[0] = D0_full    [0..0.20] (Full-period phase shift for DAB.psimsch PWM comparator!)
 *          y[1] = V2_ref     [V]       (Self-Calibration target voltage 20->24->28 V)
 *          y[2] = Lk_est_uH  [uH]      (Online estimated total series inductance)
 *          y[3] = Rs_est_ohm [Ohm]     (Online estimated equivalent series resistance)
 *          y[4] = D_eff_half [p.u.]    (Dead-time compensated half-period phase shift)
 *          y[5] = Gate_Flag  [0/1]     (Quasi-steady-state Settling Gate status)
 *          y[6] = DT_Mode    [0..4]    (Dead-time operating mode index)
 *
 *   2. Add include path or copy #include "../c_core/deadtime_comp.c" and
 *      "../c_core/kalman_param_est.c" in the "Global Definitions" section of the C-Block,
 *      then paste the SimulationStep body below into "Simulation Step".
 *
 *   3. Set PSIM TimeStep <= 50 ns (recommended 20 ns), TotalTime = 0.25 s (accelerated
 *      dwell_ticks = 6 for fast PSIM simulation) or 3.6 s for real-time timescale.
 */

/* ===================== PSIM SIMPLIFIED C-BLOCK: GLOBAL DEFINITIONS ===================== */
#include <math.h>
#include <stdint.h>
#include "c:/Users/jinhw/Desktop/Antigravity/DAB_KF_Project/c_core/deadtime_comp.c"
#include "c:/Users/jinhw/Desktop/Antigravity/DAB_KF_Project/c_core/kalman_param_est.c"

/* User-configurable simulation parameters */
#define PSIM_T_DEAD_S       150.0e-9f   /* Set 300.0e-9f to match legacy DAB.psimsch */
#define PSIM_LK0_UH         4.50f       /* Deliberately wrong initial guess */
#define PSIM_RS0_OHM        0.80f       /* Deliberately wrong initial guess */
#define PSIM_FAST_DT_S      1.0e-3f     /* 1 kHz Voltage PI loop */
#define PSIM_SLOW_DIV       10U         /* 100 Hz KF/EKF update rate (10 ms) */
#define PSIM_CAL_DWELL_TICK 60U         /* 600 ms per V_ref step (set 15U for faster PSIM runs) */

static DAB_ParamEst_t   g_est;
static DAB_SelfCalFSM_t g_cal;
static uint8_t          g_init_done = 0U;
static double           g_next_fast_t = 0.0;
static uint32_t         g_fast_tick = 0U;

static float g_v2_lpf     = 20.0f;
static float g_i2_lpf     = 1.5f;
static float g_v2_ref     = 20.0f;
static float g_pi_int     = 0.08f;
static float g_d0_target  = 0.08f;
static float g_d0_applied = 0.08f;

/* ===================== PSIM SIMPLIFIED C-BLOCK: SIMULATION STEP ===================== */
/* Signature in PSIM Simplified C Block: void SimulationStep(double t, double delt, double *in, double *out) */
void SimulationStep(double t, double delt, double *in, double *out)
{
    (void)delt;

    if (g_init_done == 0U) {
        DAB_EstimatorMode_t mode = (DAB_EstimatorMode_t)((int)(in[3] + 0.5));
        if (mode > KF_MODE_EKF_MH_DTCOMP) {
            mode = KF_MODE_EKF_MH_DTCOMP;
        }
        DAB_ParamEst_Init(&g_est, mode, PSIM_LK0_UH, PSIM_RS0_OHM, PSIM_T_DEAD_S);
        g_est.n_harmonics = 3U; /* m = {1, 3, 5} */
        g_est.gate.i2_min_a    = 0.9f;
        g_est.gate.d0_min_half = 0.02f;

        DAB_SelfCal_Init(&g_cal, PSIM_CAL_DWELL_TICK, 2U);
        DAB_SelfCal_Start(&g_cal);

        g_v2_lpf      = (float)in[1];
        g_i2_lpf      = (float)in[2];
        g_v2_ref      = 20.0f;
        g_pi_int      = 0.08f;
        g_d0_target   = 0.08f;
        g_d0_applied  = 0.08f;
        g_next_fast_t = 0.0;
        g_fast_tick   = 0U;
        g_init_done   = 1U;
    }

    if (t >= g_next_fast_t) {
        g_next_fast_t += (double)PSIM_FAST_DT_S;

        float v1_now = (float)in[0];
        float v2_now = (float)in[1];
        float i2_now = (float)in[2];

        /* 1st-order EMA LPF matching STM32 main.c (alpha = 0.25) */
        g_v2_lpf = 0.75f * g_v2_lpf + 0.25f * v2_now;
        g_i2_lpf = 0.75f * g_i2_lpf + 0.25f * i2_now;

        /* 1 kHz Voltage PI Controller with Clamping Anti-Windup & D0_half <= 0.40 */
        float v_err = g_v2_ref - g_v2_lpf;
        if (!((g_d0_target >= 0.40f && v_err > 0.0f) || (g_d0_target <= 0.005f && v_err < 0.0f))) {
            g_pi_int += 0.80f * v_err * PSIM_FAST_DT_S;
        }
        if (g_pi_int > 0.40f)  g_pi_int = 0.40f;
        if (g_pi_int < 0.005f) g_pi_int = 0.005f;

        g_d0_target = 0.015f * v_err + g_pi_int;
        if (g_d0_target > 0.40f)  g_d0_target = 0.40f;
        if (g_d0_target < 0.005f) g_d0_target = 0.005f;

        /* Soft ramp */
        float diff = g_d0_target - g_d0_applied;
        if (diff > 0.004f)       g_d0_applied += 0.004f;
        else if (diff < -0.004f) g_d0_applied -= 0.004f;
        else                     g_d0_applied  = g_d0_target;

        /* 100 Hz Two-Rate Background Estimation & Self-Calibration */
        if ((g_fast_tick % PSIM_SLOW_DIV) == 0U) {
            float v_cmd = g_v2_ref;
            if (DAB_SelfCal_Step(&g_cal, &v_cmd) != 0U) {
                g_v2_ref = v_cmd;
            }
            DAB_ParamEst_Step(&g_est, v1_now, g_v2_lpf, g_i2_lpf, g_d0_applied);
        }
        g_fast_tick++;
    }

    /* Outputs */
    out[0] = (double)(0.5f * g_d0_applied); /* Convert half-period D0 to DAB.psimsch full-period D0 */
    out[1] = (double)g_v2_ref;
    out[2] = (double)g_est.lk_est_uH;
    out[3] = (double)g_est.rs_est_ohm;
    out[4] = (double)g_est.d_eff_last;
    out[5] = (double)g_est.gate.is_settled;
    out[6] = (double)g_est.dt_mode_last;
}
