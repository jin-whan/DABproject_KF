/**
 * @file    phase2_realtime_sim.c
 * @brief   Phase 2 Real-Time Switching-Level Closed-Loop Verification Harness
 *          Compiled with Altair PSIM's TCC (D:\Altair\tcc\win64\tcc.exe) using
 *          the EXACT production float32 modules (deadtime_comp.c, kalman_param_est.c).
 *
 * Simulates every single 100 kHz switching cycle (dt = 25 ns = 400 steps/period):
 *   - 8x IRFB3806PBF MOSFETs (Rds_on=12.6 mOhm, Coss=190 pF, body diode, t_dead=150/300 ns)
 *   - Series Lk = 6.165 uH, R_winding = 0.25 Ohm (R_total = 0.3004 Ohm)
 *   - Output capacitor Co = 470 uF (ESR = 15 mOhm), fixed R_load
 *   - 12-bit ADC quantization (V_SCALE=22.531, I_GAIN=0.20) + 16x OS + EMA LPF (alpha=0.25)
 *   - 1 kHz Fast Voltage PI loop (Clamping Anti-Windup, D0 <= 0.40, soft ramp)
 *   - 100 Hz Slow Two-Rate Task: Self-Calibration FSM + Settling Gate + KF/EKF (float32!)
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "deadtime_comp.h"
#include "kalman_param_est.h"

/* Deterministic PRNG (xorshift32 + Box-Muller) for reproducible ADC noise */
static uint32_t rng_state = 2463534242U;
static float rand_uniform(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return (float)(x & 0x00FFFFFFU) / 16777216.0f;
}
static float rand_normal(void)
{
    float u1 = rand_uniform();
    float u2 = rand_uniform();
    if (u1 < 1.0e-6f) u1 = 1.0e-6f;
    return (float)(sqrt(-2.0 * log((double)u1)) * cos(6.28318530718 * (double)u2));
}

static float sim_roundf(float x)
{
    return (float)floor((double)x + 0.5);
}

static float bridge_v(float v_dc, float i_out, int state, float v_prev, float dt,
                      float r_on, float v_d, float r_d, float c_oss)
{
    if (state == 1)  return  v_dc - 2.0f * r_on * i_out;
    if (state == -1) return -v_dc - 2.0f * r_on * i_out;
    float v_clamp = v_dc + 2.0f * v_d;
    if (c_oss <= 1.0e-15f) {
        if (i_out > 1.0e-6f)  return -v_clamp - 2.0f * r_d * i_out;
        if (i_out < -1.0e-6f) return  v_clamp - 2.0f * r_d * i_out;
        return v_prev;
    }
    float v_new = v_prev - (i_out / c_oss) * dt;
    if (v_new >= v_clamp)  return  v_clamp - 2.0f * r_d * (i_out < 0.0f ? i_out : 0.0f);
    if (v_new <= -v_clamp) return -v_clamp - 2.0f * r_d * (i_out > 0.0f ? i_out : 0.0f);
    return v_new;
}

typedef struct {
    const char         *name;
    DAB_EstimatorMode_t est_mode;
    uint8_t             n_harmonics;
    float               lk_true_uH;
    float               rs_winding_ohm;
    float               r_ds_on_ohm;
    float               v_diode;
    float               c_oss_f;
    float               t_dead_s;
    float               r_load_ohm;
    float               lk0_uH;
    float               rs0_ohm;
    const char         *csv_out;
} SimCase_t;

static void run_case(const SimCase_t *sc)
{
    const float V1       = 24.0f;
    const float f_sw     = 100000.0f;
    const float Ts       = 1.0f / f_sw;       /* 10 us */
    const float Ths      = 0.5f * Ts;         /* 5 us */
    const int   N_SUB    = 400;               /* 25 ns switching step (exact PSIM-grade resolution) */
    const float dt       = Ts / (float)N_SUB; /* 25 ns */
    const float Lk       = sc->lk_true_uH * 1.0e-6f;
    const float inv_Lk   = 1.0f / Lk;
    const float Co       = 470.0e-6f;
    const float inv_Co   = 1.0f / Co;
    const float R_true   = sc->rs_winding_ohm + 4.0f * sc->r_ds_on_ohm;

    /* Plant states */
    float iL = 0.0f;
    float vp = -V1;
    float vs = -20.0f;
    float v2_cap = 20.0f;

    /* STM32 3-stage ADC sensing mirror */
    const float V_SCALE = 22.531f;
    const float I_GAIN  = 0.20f;
    const float LPF_A   = 0.25f;
    float V_out_lpf = 20.0f;
    float I_out_lpf = 20.0f / sc->r_load_ohm;

    /* Fast 1 kHz Voltage PI controller (SPEC.md safety: D0_half <= 0.40, soft ramp) */
    float V2_ref     = 20.0f;
    float D0_target  = 0.08f;
    float D0_applied = 0.08f;
    float pi_int     = 0.08f;
    const float Kp_v = 0.015f;
    const float Ki_v = 0.80f;

    /* Production float32 Estimator & Self-Calibration FSM */
    DAB_ParamEst_t est;
    DAB_ParamEst_Init(&est, sc->est_mode, sc->lk0_uH, sc->rs0_ohm, sc->t_dead_s);
    est.n_harmonics    = sc->n_harmonics;
    est.dt_cfg.c_oss_f = sc->c_oss_f;
    est.gate.i2_min_a    = 0.9f;
    est.gate.d0_min_half = 0.02f;

    DAB_SelfCalFSM_t cal;
    DAB_SelfCal_Init(&cal, 50U, 3U); /* 500 ms per step x 3 cycles = 4.5 s total */
    DAB_SelfCal_Start(&cal);

    FILE *fp = NULL;
    if (sc->csv_out != NULL) {
        fp = fopen(sc->csv_out, "w");
        if (fp != NULL) {
            fprintf(fp, "t_ms,est_mode,cal_state,V2_ref,V2,I2,D0,D_eff,dt_mode,settled,Lk_uH,Rs_ohm,innov\n");
        }
    }

    rng_state = 123456789U;
    const int TOTAL_MS = 4500; /* 4.5 seconds = 450,000 switching cycles @ 25 ns step! */

    float lk_tail_sum = 0.0f;
    float rs_tail_sum = 0.0f;
    int   tail_cnt    = 0;

    for (int ms = 0; ms < TOTAL_MS; ms++) {
        /* 100 switching cycles = 1.0 ms fast control tick */
        float v2_os_acc = 0.0f;
        float i2_os_acc = 0.0f;
        int   os_cnt    = 0;

        float t_phi = D0_applied * Ths;

        for (int cyc = 0; cyc < 100; cyc++) {
            float idc2_cyc_acc = 0.0f;

            for (int k = 0; k < N_SUB; k++) {
                float t_in = ((float)k + 0.5f) * dt;
                int gp = 0;
                if (t_in >= sc->t_dead_s && t_in < Ths)             gp =  1;
                else if (t_in >= Ths + sc->t_dead_s && t_in < Ts)   gp = -1;

                float t_s = t_in - t_phi;
                if (t_s < 0.0f) t_s += Ts;
                int gs = 0;
                if (t_s >= sc->t_dead_s && t_s < Ths)               gs =  1;
                else if (t_s >= Ths + sc->t_dead_s && t_s < Ts)     gs = -1;

                /* Midpoint / Heun integration of inductor current & Coss */
                float vp1 = bridge_v(V1, iL, gp, vp, dt, sc->r_ds_on_ohm, sc->v_diode, 0.01f, sc->c_oss_f);
                float vs1 = bridge_v(v2_cap, -iL, gs, vs, dt, sc->r_ds_on_ohm, sc->v_diode, 0.01f, sc->c_oss_f);
                float di1 = (vp1 - vs1 - sc->rs_winding_ohm * iL) * inv_Lk;
                float iL_p = iL + di1 * dt;

                float vp2 = bridge_v(V1, iL_p, gp, vp, dt, sc->r_ds_on_ohm, sc->v_diode, 0.01f, sc->c_oss_f);
                float vs2 = bridge_v(v2_cap, -iL_p, gs, vs, dt, sc->r_ds_on_ohm, sc->v_diode, 0.01f, sc->c_oss_f);
                float di2 = (vp2 - vs2 - sc->rs_winding_ohm * iL_p) * inv_Lk;

                iL += 0.5f * (di1 + di2) * dt;
                vp = vp2;
                vs = vs2;

                float i_dc2 = 0.0f;
                if (gs == 1 || vs >= 0.99f * v2_cap)       i_dc2 =  iL;
                else if (gs == -1 || vs <= -0.99f * v2_cap) i_dc2 = -iL;
                idc2_cyc_acc += i_dc2;
            }

            /* Update output capacitor voltage once per switching cycle (10 us << Co*R ~ 6 ms) */
            float i_dab_cyc  = idc2_cyc_acc / (float)N_SUB;
            float i_load_cyc = v2_cap / sc->r_load_ohm;
            v2_cap += (i_dab_cyc - i_load_cyc) * Ts * inv_Co;
            if (v2_cap < 0.5f) v2_cap = 0.5f;

            /* Mirror STM32 ADC1/ADC2 16x hardware oversampling during last 16 cycles of 1ms tick */
            if (cyc >= 84) {
                float v2_noisy = v2_cap + 0.015f * rand_normal();
                float i2_noisy = (v2_cap / sc->r_load_ohm) + 0.012f * rand_normal();

                /* 12-bit ADC quantization (PA0 diff & PA4 single-ended) */
                float raw_v = sim_roundf((v2_noisy / V_SCALE) * (2048.0f / 3.3f) + 2048.0f);
                if (raw_v < 0.0f) raw_v = 0.0f;
                if (raw_v > 4095.0f) raw_v = 4095.0f;
                float v_q = (((raw_v - 2048.0f) * 3.3f) / 2048.0f) * V_SCALE;

                float raw_i = sim_roundf((i2_noisy * I_GAIN) * (4095.0f / 3.3f));
                if (raw_i < 0.0f) raw_i = 0.0f;
                if (raw_i > 4095.0f) raw_i = 4095.0f;
                float i_q = ((raw_i * 3.3f) / 4095.0f) / I_GAIN;

                v2_os_acc += v_q;
                i2_os_acc += i_q;
                os_cnt++;
            }
        }

        /* 3rd stage EMA LPF (1 kHz fast loop) */
        float v2_inst = v2_os_acc / (float)os_cnt;
        float i2_inst = i2_os_acc / (float)os_cnt;
        V_out_lpf = (1.0f - LPF_A) * V_out_lpf + LPF_A * v2_inst;
        I_out_lpf = (1.0f - LPF_A) * I_out_lpf + LPF_A * i2_inst;

        /* 1 kHz Fast Voltage PI Controller (Clamping Anti-Windup, D0_half <= 0.40) */
        float v_err = V2_ref - V_out_lpf;
        if (!((D0_target >= 0.40f && v_err > 0.0f) || (D0_target <= 0.005f && v_err < 0.0f))) {
            pi_int += Ki_v * v_err * 0.001f;
        }
        if (pi_int > 0.40f)  pi_int = 0.40f;
        if (pi_int < 0.005f) pi_int = 0.005f;

        D0_target = Kp_v * v_err + pi_int;
        if (D0_target > 0.40f)  D0_target = 0.40f;
        if (D0_target < 0.005f) D0_target = 0.005f;

        /* Soft ramp (max 0.004 / ms in half-period D0) */
        float diff = D0_target - D0_applied;
        if (diff > 0.004f)       D0_applied += 0.004f;
        else if (diff < -0.004f) D0_applied -= 0.004f;
        else                     D0_applied  = D0_target;

        /* Slow Two-Rate Background Task: 100 Hz (every 10 ms) */
        if ((ms % 10) == 0) {
            float v_cmd = V2_ref;
            if (DAB_SelfCal_Step(&cal, &v_cmd) != 0U) {
                V2_ref = v_cmd;
            }
            DAB_ParamEst_Step(&est, V1, V_out_lpf, I_out_lpf, D0_applied);

            if (fp != NULL) {
                fprintf(fp, "%d,%u,%u,%.2f,%.4f,%.4f,%.5f,%.5f,%u,%u,%.4f,%.5f,%.5f\n",
                        ms, (unsigned)est.mode, (unsigned)cal.state,
                        V2_ref, V_out_lpf, I_out_lpf, D0_applied, est.d_eff_last,
                        (unsigned)est.dt_mode_last, (unsigned)est.gate.is_settled,
                        est.lk_est_uH, est.rs_est_ohm, est.innov_a);
            }

            if (ms >= TOTAL_MS - 300) {
                lk_tail_sum += est.lk_est_uH;
                rs_tail_sum += est.rs_est_ohm;
                tail_cnt++;
            }
        }
    }

    if (fp != NULL) {
        fclose(fp);
    }

    float lk_fin = lk_tail_sum / (float)tail_cnt;
    float rs_fin = rs_tail_sum / (float)tail_cnt;
    float lk_err = 100.0f * (lk_fin - sc->lk_true_uH) / sc->lk_true_uH;
    float rs_err = 100.0f * (rs_fin - R_true) / R_true;
    printf("  %-34s | Lk=%6.3f uH (%+6.2f%%) | Rs=%6.4f Ohm (%+7.2f%%, %+6.1f mOhm) | updates=%lu\n",
           sc->name, lk_fin, lk_err, rs_fin, rs_err, 1000.0f * (rs_fin - R_true), (unsigned long)est.update_count);
}

int main(void)
{
    printf("====================================================================================================\n");
    printf("PHASE 2: PURE C99 (float32, TCC) SWITCHING-LEVEL CLOSED-LOOP REAL-TIME VERIFICATION\n");
    printf("         Plant: 100 kHz DAB, 8x IRFB3806PBF (Rds=12.6mOhm, Coss=190pF), Co=470uF, 12-bit+16xOS ADC\n");
    printf("====================================================================================================\n");

    const char *res_dir = "c:/Users/jinhw/Desktop/Antigravity/DAB_KF_Project/results/";
    char p1[256], p2[256], p3[256], p4[256];
    snprintf(p1, sizeof(p1), "%sphase2_rt_fha_nocomp_18ohm.csv", res_dir);
    snprintf(p2, sizeof(p2), "%sphase2_rt_ekf135_dtcomp_18ohm.csv", res_dir);
    snprintf(p3, sizeof(p3), "%sphase2_rt_ekf135_dtcomp_12ohm.csv", res_dir);
    snprintf(p4, sizeof(p4), "%sphase2_rt_init_high_12ohm.csv", res_dir);

    SimCase_t cases[] = {
        /* Light-medium load 18 Ohm (22~44W, severe dead-time distortion at 150ns) */
        { "18Ohm 150ns FHA_KF (No DT)",        KF_MODE_FHA_NOCOMP,    3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 18.0f, 4.0f, 0.80f, p1 },
        { "18Ohm 150ns FHA_KF (DT Comp)",      KF_MODE_FHA_DTCOMP,    3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 18.0f, 4.0f, 0.80f, NULL },
        { "18Ohm 150ns MH-EKF 135 (No DT)",    KF_MODE_EKF_MH_NOCOMP, 3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 18.0f, 4.0f, 0.80f, NULL },
        { "18Ohm 150ns MH-EKF 135 (DT Comp)",  KF_MODE_EKF_MH_DTCOMP, 3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 18.0f, 4.0f, 0.80f, p2 },
        { "18Ohm 150ns MH-EKF 1..9 (DT Comp)", KF_MODE_EKF_MH_DTCOMP, 5U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 18.0f, 4.0f, 0.80f, NULL },
        /* Medium load 12 Ohm (33~65W) */
        { "12Ohm 150ns FHA_KF (No DT)",        KF_MODE_FHA_NOCOMP,    3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 12.0f, 4.0f, 0.05f, NULL },
        { "12Ohm 150ns MH-EKF 135 (DT Comp)",  KF_MODE_EKF_MH_DTCOMP, 3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 12.0f, 4.0f, 0.05f, p3 },
        { "12Ohm 150ns MH-EKF 1..9 (DT Comp)", KF_MODE_EKF_MH_DTCOMP, 5U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 12.0f, 4.0f, 0.05f, NULL },
        /* Extreme high initial guess (9.0 uH, 1.0 Ohm) */
        { "12Ohm 150ns Init(9.0uH,1.0Ohm)",    KF_MODE_EKF_MH_DTCOMP, 3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 150e-9f, 12.0f, 9.0f, 1.00f, p4 },
        /* Current hrtim.c 300 ns dead-time */
        { "12Ohm 300ns MH-EKF 135 (No DT)",    KF_MODE_EKF_MH_NOCOMP, 3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 300e-9f, 12.0f, 4.0f, 0.80f, NULL },
        { "12Ohm 300ns MH-EKF 135 (DT Comp)",  KF_MODE_EKF_MH_DTCOMP, 3U, 6.165f, 0.25f, 0.0126f, 0.0f, 190e-12f, 300e-9f, 12.0f, 4.0f, 0.80f, NULL },
    };

    int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int i = 0; i < n_cases; i++) {
        run_case(&cases[i]);
    }
    return 0;
}
