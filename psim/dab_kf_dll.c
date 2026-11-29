/**
 * @file    dab_kf_dll.c
 * @brief   Altair PSIM General DLL Block (64-bit Windows DLL) for Real-Time
 *          DAB Voltage PI Control + Online Dead-Time-Compensated Lk/Rs Kalman Filter.
 *
 * Build with Altair PSIM's bundled TCC:
 *   D:\Altair\tcc\win64\tcc.exe -shared -Wall -I../c_core dab_kf_dll.c -o dab_kf_dll.dll
 *
 * PSIM Schematic Connection (General DLL Block: 4 Inputs, 7 Outputs):
 *   in[0]  = V1_meas    [V]     (24 V primary bus)
 *   in[1]  = V2_meas    [V]     (output voltage)
 *   in[2]  = I2_meas    [A]     (output current)
 *   in[3]  = Est_Mode   [0..3]  (0=FHA_NoDT, 1=FHA_DT, 2=EKF_NoDT, 3=EKF_DT)
 *   out[0] = D0_full    [0..0.20] (full-period phase shift for DAB.psimsch PWM)
 *   out[1] = V2_ref     [V]       (Self-Calibration reference 20->24->28 V)
 *   out[2] = Lk_est_uH  [uH]
 *   out[3] = Rs_est_ohm [Ohm]
 *   out[4] = D_eff_half [p.u.]
 *   out[5] = Gate_Flag  [0/1]
 *   out[6] = DT_Mode    [0..4]
 */

#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../c_core/deadtime_comp.c"
#include "../c_core/kalman_param_est.c"

#ifdef _WIN32
#define PSIM_EXPORT __declspec(dllexport)
#else
#define PSIM_EXPORT
#endif

#define DLL_T_DEAD_S        150.0e-9f
#define DLL_LK0_UH          4.50f
#define DLL_RS0_OHM         0.80f
#define DLL_FAST_DT_S       1.0e-3f
#define DLL_SLOW_DIV        10U
#define DLL_CAL_DWELL_TICK  60U

typedef struct {
    DAB_ParamEst_t   est;
    DAB_SelfCalFSM_t cal;
    double           next_fast_t;
    uint32_t         fast_tick;
    float            v2_lpf;
    float            i2_lpf;
    float            v2_ref;
    float            pi_int;
    float            d0_target;
    float            d0_applied;
    uint8_t          initialized;
} PsimKfCtx_t;

PSIM_EXPORT void SimulationBegin(
    const char *szId, int nInputCount, int nOutputCount,
    int nParameterCount, const char **pszParameters,
    int *pnError, char *szErrorMsg,
    void **ptrUserData, int nThreadIndex, void *pAppPtr)
{
    (void)szId; (void)nInputCount; (void)nOutputCount;
    (void)nParameterCount; (void)pszParameters;
    (void)szErrorMsg; (void)nThreadIndex; (void)pAppPtr;

    PsimKfCtx_t *ctx = (PsimKfCtx_t *)calloc(1U, sizeof(PsimKfCtx_t));
    if (ctx == (PsimKfCtx_t *)0) {
        *pnError = 1;
        return;
    }
    *ptrUserData = (void *)ctx;
    *pnError = 0;
}

PSIM_EXPORT void SimulationStep(
    double t, double delt, double *in, double *out,
    int *pnError, char *szErrorMsg,
    void **ptrUserData, int nThreadIndex, void *pAppPtr)
{
    (void)delt; (void)szErrorMsg; (void)nThreadIndex; (void)pAppPtr;

    PsimKfCtx_t *ctx = (PsimKfCtx_t *)(*ptrUserData);
    if (ctx == (PsimKfCtx_t *)0) {
        ctx = (PsimKfCtx_t *)calloc(1U, sizeof(PsimKfCtx_t));
        *ptrUserData = (void *)ctx;
    }
    if (ctx == (PsimKfCtx_t *)0) {
        *pnError = 1;
        return;
    }

    if (ctx->initialized == 0U) {
        int m_int = (int)(in[3] + 0.5);
        DAB_EstimatorMode_t mode = (m_int >= 0 && m_int <= 3)
                                   ? (DAB_EstimatorMode_t)m_int
                                   : KF_MODE_EKF_MH_DTCOMP;
        DAB_ParamEst_Init(&ctx->est, mode, DLL_LK0_UH, DLL_RS0_OHM, DLL_T_DEAD_S);
        ctx->est.n_harmonics      = 3U;
        ctx->est.gate.i2_min_a    = 0.9f;
        ctx->est.gate.d0_min_half = 0.02f;

        DAB_SelfCal_Init(&ctx->cal, DLL_CAL_DWELL_TICK, 3U);
        DAB_SelfCal_Start(&ctx->cal);

        ctx->v2_lpf      = (float)in[1];
        ctx->i2_lpf      = (float)in[2];
        ctx->v2_ref      = 20.0f;
        ctx->pi_int      = 0.08f;
        ctx->d0_target   = 0.08f;
        ctx->d0_applied  = 0.08f;
        ctx->next_fast_t = t;
        ctx->fast_tick   = 0U;
        ctx->initialized = 1U;
    }

    if (t >= ctx->next_fast_t) {
        ctx->next_fast_t += (double)DLL_FAST_DT_S;

        float v1_now = (float)in[0];
        float v2_now = (float)in[1];
        float i2_now = (float)in[2];

        ctx->v2_lpf = 0.75f * ctx->v2_lpf + 0.25f * v2_now;
        ctx->i2_lpf = 0.75f * ctx->i2_lpf + 0.25f * i2_now;

        float v_err = ctx->v2_ref - ctx->v2_lpf;
        if (!((ctx->d0_target >= 0.40f && v_err > 0.0f) || (ctx->d0_target <= 0.005f && v_err < 0.0f))) {
            ctx->pi_int += 0.80f * v_err * DLL_FAST_DT_S;
        }
        if (ctx->pi_int > 0.40f)  ctx->pi_int = 0.40f;
        if (ctx->pi_int < 0.005f) ctx->pi_int = 0.005f;

        ctx->d0_target = 0.015f * v_err + ctx->pi_int;
        if (ctx->d0_target > 0.40f)  ctx->d0_target = 0.40f;
        if (ctx->d0_target < 0.005f) ctx->d0_target = 0.005f;

        float diff = ctx->d0_target - ctx->d0_applied;
        if (diff > 0.004f)       ctx->d0_applied += 0.004f;
        else if (diff < -0.004f) ctx->d0_applied -= 0.004f;
        else                     ctx->d0_applied  = ctx->d0_target;

        if ((ctx->fast_tick % DLL_SLOW_DIV) == 0U) {
            float v_cmd = ctx->v2_ref;
            if (DAB_SelfCal_Step(&ctx->cal, &v_cmd) != 0U) {
                ctx->v2_ref = v_cmd;
            }
            DAB_ParamEst_Step(&ctx->est, v1_now, ctx->v2_lpf, ctx->i2_lpf, ctx->d0_applied);
        }
        ctx->fast_tick++;
    }

    out[0] = (double)(0.5f * ctx->d0_applied);
    out[1] = (double)ctx->v2_ref;
    out[2] = (double)ctx->est.lk_est_uH;
    out[3] = (double)ctx->est.rs_est_ohm;
    out[4] = (double)ctx->est.d_eff_last;
    out[5] = (double)ctx->est.gate.is_settled;
    out[6] = (double)ctx->est.dt_mode_last;
    *pnError = 0;
}

PSIM_EXPORT void SimulationEnd(
    const char *szId, void **ptrUserData, int nThreadIndex, void *pAppPtr)
{
    (void)szId; (void)nThreadIndex; (void)pAppPtr;
    if ((ptrUserData != (void **)0) && (*ptrUserData != (void *)0)) {
        free(*ptrUserData);
        *ptrUserData = (void *)0;
    }
}
