#pragma once

// ** Partially formally-verified solvers for the isothermal Euler equations **
// ** Lax-Friedrichs Solver: **
// ** Proof of hyperbolicity preservation (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_hyperbolicity.rkt **
// ** Proof of hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_strict_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_strict_hyperbolicity.rkt **
// ** Proof of CFL stability (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_cfl_stability.rkt **
// ** Proof of CFL stability (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_cfl_stability.rkt **
// ** Proof of local Lipschitz continuity of discrete flux function (rho and mom_x components): NOT PROVEN **
// ** Proof of local Lipschitz continuity of discrete flux function (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_local_lipschitz.rkt **
// ** Roe Solver: **
// ** Proof of hyperbolicity preservation (rho and mom_x components): NOT PROVEN **
// ** Proof of hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_roe_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (rho and mom_x components): NOT PROVEN **
// ** Proof of strict hyperbolicity preservation (mom_y and mom_z components): NOT PROVEN **
// ** Proof of flux conservation (jump continuity, rho and mom_x components): NOT PROVEN **
// ** Proof of flux conservation (jump continuity, mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_roe_flux_conservation.rkt **

#include <math.h>

#include <gkyl_util.h>
#include <gkyl_wv_iso_euler.h>

// The isothermal Euler equations at one face, in the frame of the face (unit normal, first
// tangent, second tangent). The state is [rho, rho u] with the momentum in the frame,
// [rho, rho u_n, rho u_1, rho u_2], the pressure is vt^2 rho, and the flux through the face is
// the flux along the normal. The Riemann solvers (rp_type) split the jump of two states into
// waves that move with their speeds; the fluctuations are the waves times the negative (amdq) or
// positive (apdq) parts of their speeds, and the numerical flux is F(q_l) + amdq.

/**
 * Flux of a state along the normal of the frame.
 *
 * @param vt Thermal speed.
 * @param q State in the frame.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_flux(double vt, const double *q, double *flux)
{
  flux[0] = q[1];
  flux[1] = (((q[1] * q[1]) / q[0]) + (q[0] * vt * vt));
  flux[2] = (q[2] * (q[1] / q[0]));
  flux[3] = (q[3] * (q[1] / q[0]));
}

/**
 * Largest absolute characteristic speed along the normal of the frame, max |u_n -+ vt|.
 *
 * @param vt Thermal speed.
 * @param q State in the frame.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_iso_euler_frame_max_abs_speed(double vt, const double *q)
{
  return fmax(fabs(((q[1] / q[0]) - vt)), fabs(((q[1] / q[0]) + vt)));
}

/**
 * Components of a state in the frame of a face: the momentum is contracted with the vectors of
 * the frame.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @param qglobal State.
 * @param qlocal On output, the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  qlocal[0] = qglobal[0];
  qlocal[1] = (qglobal[1] * norm[0]) + (qglobal[2] * norm[1]) + (qglobal[3] * norm[2]);
  qlocal[2] = (qglobal[1] * tau1[0]) + (qglobal[2] * tau1[1]) + (qglobal[3] * tau1[2]);
  qlocal[3] = (qglobal[1] * tau2[0]) + (qglobal[2] * tau2[1]) + (qglobal[3] * tau2[2]);
}

/**
 * State (or flux) from its components in an orthonormal frame of a face.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @param qlocal State in the frame.
 * @param qglobal On output, the state.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_rot_to_global(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  qglobal[0] = qlocal[0];
  qglobal[1] = (qlocal[1] * norm[0]) + (qlocal[2] * tau1[0]) + (qlocal[3] * tau2[0]);
  qglobal[2] = (qlocal[1] * norm[1]) + (qlocal[2] * tau1[1]) + (qlocal[3] * tau2[1]);
  qglobal[3] = (qlocal[1] * norm[2]) + (qlocal[2] * tau1[2]) + (qlocal[3] * tau2[2]);
}

/**
 * Waves and speeds of the Lax flux: two waves that move with -+ the largest characteristic speed
 * of the two states.
 *
 * @param vt Thermal speed.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the two waves (4 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_iso_euler_frame_lax_waves(
  double vt, const double *ql, const double *qr, double *waves, double *s
)
{
  double sl = gkyl_iso_euler_frame_max_abs_speed(vt, ql);
  double sr = gkyl_iso_euler_frame_max_abs_speed(vt, qr);
  double amax = fmax(sl, sr);

  double fl[4], fr[4];
  gkyl_iso_euler_frame_flux(vt, ql, fl);
  gkyl_iso_euler_frame_flux(vt, qr, fr);

  double *w0 = &waves[0], *w1 = &waves[4];
  for (int i = 0; i < 4; i++) {
    w0[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / amax);
    w1[i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / amax);
  }

  s[0] = -amax;
  s[1] = amax;

  return s[1];
}

/**
 * Waves and speeds of the Roe flux: the jump projected onto the eigenvectors of the flux Jacobian
 * at the Roe average of the two states, with speeds u_n - vt, u_n (the shear waves, lumped into
 * one) and u_n + vt.
 *
 * @param vt Thermal speed.
 * @param delta Jump qr - ql.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the three waves (4 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_iso_euler_frame_roe_waves(
  double vt, const double *delta, const double *ql, const double *qr, double *waves, double *s
)
{
  double a0 = (delta[0] *
               (vt + ((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
                       (1.0 / (sqrt(ql[0]) + sqrt(qr[0])))) /
               vt / 2.0) -
              (delta[1] / vt / 2.0);
  double a1 =
    delta[2] - (delta[0] * ((ql[2] * (1.0 / sqrt(ql[0]))) + (qr[2] * (1.0 / sqrt(qr[0])))) *
                (1.0 / (sqrt(ql[0]) + sqrt(qr[0]))));
  double a2 =
    delta[3] - (delta[0] * ((ql[3] * (1.0 / sqrt(ql[0]))) + (qr[3] * (1.0 / sqrt(qr[0])))) *
                (1.0 / (sqrt(ql[0]) + sqrt(qr[0]))));
  double a3 = (delta[0] *
               (vt - ((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
                       (1.0 / (sqrt(ql[0]) + sqrt(qr[0])))) /
               vt / 2.0) +
              (delta[1] / vt / 2.0);

  double *w0 = &waves[0 * 4], *w1 = &waves[1 * 4], *w2 = &waves[2 * 4];
  for (int i = 0; i < 4; i++) {
    w0[i] = 0.0;
    w1[i] = 0.0;
    w2[i] = 0.0;
  }

  w0[0] = a0;
  w0[1] = a0 * (((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
                  (1.0 / (sqrt(ql[0]) + sqrt(qr[0]))) -
                vt);
  w0[2] = a0 * ((ql[2] * (1.0 / sqrt(ql[0]))) + (qr[2] * (1.0 / sqrt(qr[0])))) *
          (1.0 / (sqrt(ql[0]) + sqrt(qr[0])));
  w0[3] = a0 * ((ql[3] * (1.0 / sqrt(ql[0]))) + (qr[3] * (1.0 / sqrt(qr[0])))) *
          (1.0 / (sqrt(ql[0]) + sqrt(qr[0])));
  s[0] = ((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
           (1.0 / (sqrt(ql[0]) + sqrt(qr[0]))) -
         vt;

  w1[0] = 0.0;
  w1[1] = 0.0;
  w1[2] = a1;
  w1[3] = a2;
  s[1] = ((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
         (1.0 / (sqrt(ql[0]) + sqrt(qr[0])));

  w2[0] = a3;
  w2[1] = a3 * (((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
                  (1.0 / (sqrt(ql[0]) + sqrt(qr[0]))) +
                vt);
  w2[2] = a3 * ((ql[2] * (1.0 / sqrt(ql[0]))) + (qr[2] * (1.0 / sqrt(qr[0])))) *
          (1.0 / (sqrt(ql[0]) + sqrt(qr[0])));
  w2[3] = a3 * ((ql[3] * (1.0 / sqrt(ql[0]))) + (qr[3] * (1.0 / sqrt(qr[0])))) *
          (1.0 / (sqrt(ql[0]) + sqrt(qr[0])));
  s[2] = ((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
           (1.0 / (sqrt(ql[0]) + sqrt(qr[0]))) +
         vt;

  return fabs(
           ((ql[1] * (1.0 / sqrt(ql[0]))) + (qr[1] * (1.0 / sqrt(qr[0])))) *
           (1.0 / (sqrt(ql[0]) + sqrt(qr[0])))
         ) +
         vt;
}

// Eigensystem of the flux Jacobian of the isothermal Euler equations at a state: the sound waves
// of speeds u_n -+ vt, eigenvectors [1, u_n -+ vt, u_1, u_2], and the two shear waves of speed
// u_n, rho times the changes of the tangential velocities, [0, 0, 1, 0] and [0, 0, 0, 1]. With the
// Roe-averaged velocity of two states it is that of gkyl_iso_euler_frame_roe_waves.
struct gkyl_iso_euler_frame_eig {
  double u, v, w; // Velocity in the frame (normal, first tangent, second tangent).
  double vt, rvt; // Thermal speed and its reciprocal.
};

/**
 * Eigensystem of the flux Jacobian at a state. It does not change with a positive factor of the
 * state.
 *
 * @param vt Thermal speed.
 * @param q State in the frame.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_eig_state(double vt, const double *q, struct gkyl_iso_euler_frame_eig *eig)
{
  const double rrho = 1.0 / q[0];
  eig->u = q[1] * rrho;
  eig->v = q[2] * rrho;
  eig->w = q[3] * rrho;
  eig->vt = vt;
  eig->rvt = 1.0 / vt;
}

/**
 * Speeds of the 4 characteristic waves, in the order of their amplitudes
 * (gkyl_iso_euler_frame_char_amp).
 *
 * @param eig Eigensystem.
 * @param s On output, the 4 speeds.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_char_speeds(const struct gkyl_iso_euler_frame_eig *eig, double *s)
{
  s[0] = eig->u - eig->vt;
  s[1] = eig->u + eig->vt;
  s[2] = eig->u;
  s[3] = eig->u;
}

/**
 * Amplitudes of the 4 characteristic waves of a jump: [sound wave u_n - vt, sound wave u_n + vt,
 * shear wave of u_1, shear wave of u_2]. The two sound amplitudes have mirror-image formulas.
 * gkyl_iso_euler_frame_char_recomp is the inverse.
 *
 * @param eig Eigensystem.
 * @param dq Jump of the state in the frame (4 components).
 * @param amp On output, the 4 amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_char_amp(
  const struct gkyl_iso_euler_frame_eig *eig, const double *dq, double *amp
)
{
  const double u = eig->u, vt = eig->vt;
  amp[0] = 0.5 * (dq[0] * (vt + u) - dq[1]) * eig->rvt;
  amp[1] = 0.5 * (dq[0] * (vt - u) + dq[1]) * eig->rvt;
  amp[2] = dq[2] - dq[0] * eig->v;
  amp[3] = dq[3] - dq[0] * eig->w;
}

/**
 * Jump of the state from the amplitudes of its 4 characteristic waves (inverse of
 * gkyl_iso_euler_frame_char_amp).
 *
 * @param eig Eigensystem.
 * @param amp Amplitudes (4).
 * @param dq On output, the jump of the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_char_recomp(
  const struct gkyl_iso_euler_frame_eig *eig, const double *amp, double *dq
)
{
  const double u = eig->u, v = eig->v, w = eig->w, vt = eig->vt;
  const double evec_m[4] = {1.0, u - vt, v, w};
  const double evec_p[4] = {1.0, u + vt, v, w};
  dq[0] = amp[0] * evec_m[0] + amp[1] * evec_p[0];
  dq[1] = amp[0] * evec_m[1] + amp[1] * evec_p[1];
  dq[2] = amp[0] * evec_m[2] + amp[2] + amp[1] * evec_p[2];
  dq[3] = amp[0] * evec_m[3] + amp[3] + amp[1] * evec_p[3];
}

/**
 * Number of waves of a Riemann solver.
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_iso_euler_frame_num_waves(enum gkyl_wv_iso_euler_rp rp_type)
{
  return rp_type == WV_ISO_EULER_RP_LAX ? 2 : 3;
}

// Waves and speeds of a Riemann solver between two states in the frame, the type of the functions
// gkyl_iso_euler_frame_waves_<solver>: the jump delta = qr - ql, the two states, and on output the
// waves (gkyl_iso_euler_frame_num_waves of them, 4 components each) and their speeds. Returns the
// largest absolute speed.
typedef double (*gkyl_iso_euler_frame_waves_t)(
  double vt, const double *delta, const double *ql, const double *qr, double *waves, double *s
);

GKYL_CU_DH static inline double
gkyl_iso_euler_frame_waves_roe(
  double vt, const double *delta, const double *ql, const double *qr, double *waves, double *s
)
{
  return gkyl_iso_euler_frame_roe_waves(vt, delta, ql, qr, waves, s);
}

GKYL_CU_DH static inline double
gkyl_iso_euler_frame_waves_lax(
  double vt, const double *delta, const double *ql, const double *qr, double *waves, double *s
)
{
  return gkyl_iso_euler_frame_lax_waves(vt, ql, qr, waves, s);
}

/**
 * Waves function of a Riemann solver (gkyl_iso_euler_frame_waves_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its waves function.
 */
GKYL_CU_DH static inline gkyl_iso_euler_frame_waves_t
gkyl_iso_euler_frame_waves_func(enum gkyl_wv_iso_euler_rp rp_type)
{
  return rp_type == WV_ISO_EULER_RP_LAX ? gkyl_iso_euler_frame_waves_lax :
                                          gkyl_iso_euler_frame_waves_roe;
}

/**
 * Fluctuations of two or three waves.
 *
 * @param num_waves Number of waves (2 or 3).
 * @param waves Waves (4 components each).
 * @param s Their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_qfluct(
  int num_waves, const double *waves, const double *s, double *amdq, double *apdq
)
{
  const double *w0 = &waves[0 * 4], *w1 = &waves[1 * 4];
  double s0m = fmin(0.0, s[0]), s1m = fmin(0.0, s[1]);
  double s0p = fmax(0.0, s[0]), s1p = fmax(0.0, s[1]);
  if (num_waves == 2) {
    for (int i = 0; i < 4; i++) {
      amdq[i] = (s0m * w0[i]) + (s1m * w1[i]);
      apdq[i] = (s0p * w0[i]) + (s1p * w1[i]);
    }
  } else {
    const double *w2 = &waves[2 * 4];
    double s2m = fmin(0.0, s[2]), s2p = fmax(0.0, s[2]);
    for (int i = 0; i < 4; i++) {
      amdq[i] = (s0m * w0[i]) + (s1m * w1[i]) + (s2m * w2[i]);
      apdq[i] = (s0p * w0[i]) + (s1p * w1[i]) + (s2p * w2[i]);
    }
  }
}

/**
 * Numerical flux through a face of two states in its frame, lenr F(q_l) + amdq, with the wave
 * speeds scaled by lenr (the ratio of the face length to the cell spacing, or the area of the
 * face of a mapped grid).
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param vt Thermal speed.
 * @param lenr Scale of the flux and of the wave speeds.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr.
 */
GKYL_CU_DH static inline double
gkyl_iso_euler_frame_numerical_flux(
  gkyl_iso_euler_frame_waves_t waves_func, int num_waves, double vt, double lenr, const double *ql,
  const double *qr, double *flux
)
{
  double delta[4], waves[12], s[3], amdq[4], apdq[4];
  for (int i = 0; i < 4; ++i) {
    delta[i] = qr[i] - ql[i];
  }
  double smax = waves_func(vt, delta, ql, qr, waves, s);
  for (int i = 0; i < num_waves; ++i) {
    s[i] *= lenr;
  }
  gkyl_iso_euler_frame_qfluct(num_waves, waves, s, amdq, apdq);
  gkyl_iso_euler_frame_flux(vt, ql, flux);
  for (int i = 0; i < 4; ++i) {
    flux[i] = lenr * flux[i] + amdq[i];
  }
  return lenr * smax;
}

/**
 * Flux along the normal of the particles of the local Maxwellian whose normal velocity has the
 * sign sgn (kinetic flux splitting). The Maxwellian has the density and flow of q and the thermal
 * speed vt. The two halves add up to the flux F(q), and for a flow along sgn times the normal
 * much faster than vt the half is F(q). The flux through an absorbing wall is the half that moves
 * toward the wall: no particle comes back.
 *
 * @param vt Thermal speed.
 * @param sgn +1 for the particles that move along the normal, -1 for those that move against it.
 * @param q State in the frame.
 * @param flux On output, the flux in the frame.
 */
GKYL_CU_DH static inline void
gkyl_iso_euler_frame_split_flux(double vt, double sgn, const double *q, double *flux)
{
  const double rho = q[0];
  const double un = sgn * q[1] / rho; // along sgn n
  const double s = 0.7071067811865476 * un / vt; // un / (sqrt(2) vt)
  const double hf = 0.5 * erfc(-s); // fraction of the particles that move along sgn n
  const double ex = 0.3989422804014327 * vt * exp(-s * s); // vt exp(-s^2) / sqrt(2 pi)
  // half-range moments of the normal velocity per unit mass density
  const double m1 = un * hf + ex;
  const double m2 = (un * un + vt * vt) * hf + un * ex;
  flux[0] = sgn * rho * m1;
  flux[1] = rho * m2;
  flux[2] = q[2] / rho * flux[0];
  flux[3] = q[3] / rho * flux[0];
}

/**
 * Numerical flux through a face on an edge of a domain, from the state next to the edge. Through
 * an open edge it is the flux of the Riemann solver between the state and an exterior state, at a
 * reflecting wall that between the state and its mirror image (the state with its normal momentum
 * reversed), and at an absorbing wall the flux of the particles that move toward the wall
 * (gkyl_iso_euler_frame_split_flux), with the largest characteristic speed of the state.
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param vt Thermal speed.
 * @param lenr Scale of the flux and of the speeds.
 * @param edge_sign -1: the state is right of the face (the exterior left of it); +1: the state is
 *   left of the face.
 * @param edge_type Open edge, reflecting wall or absorbing wall.
 * @param q State in the frame.
 * @param q_ext Exterior state of an open edge in the frame (not used at a wall).
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr.
 */
GKYL_CU_DH static inline double
gkyl_iso_euler_frame_edge_numerical_flux(
  gkyl_iso_euler_frame_waves_t waves_func, int num_waves, double vt, double lenr, int edge_sign,
  enum gkyl_fluid_edge_type edge_type, const double *q, const double *q_ext, double *flux
)
{
  if (edge_type == GKYL_FLUID_EDGE_ABSORB) {
    gkyl_iso_euler_frame_split_flux(vt, edge_sign, q, flux);
    for (int i = 0; i < 4; ++i) {
      flux[i] *= lenr;
    }
    return lenr * gkyl_iso_euler_frame_max_abs_speed(vt, q);
  }
  const double q_mirror[4] = {q[0], -q[1], q[2], q[3]};
  const double *q_out = edge_type == GKYL_FLUID_EDGE_REFLECT ? q_mirror : q_ext;
  const double *ql = edge_sign < 0 ? q_out : q;
  const double *qr = edge_sign < 0 ? q : q_out;
  return gkyl_iso_euler_frame_numerical_flux(waves_func, num_waves, vt, lenr, ql, qr, flux);
}
