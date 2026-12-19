#pragma once

#include <math.h>

#include <gkyl_math.h>
#include <gkyl_util.h>

// Lapse, shift and spatial metric at a point, with their first spatial derivatives, in the
// coordinates of the spacetime.
struct gkyl_gr_metric_point {
  double lapse; // alpha.
  double shift[3]; // beta^i.
  double metric[3][3]; // gamma_ij.
  double dlapse[3]; // dlapse[k] = d_k alpha.
  double dshift[3][3]; // dshift[k][i] = d_k beta^i.
  double dmetric[3][3][3]; // dmetric[k][i][j] = d_k gamma_ij.
};

// Frame of a face for the Riemann solve: a triad orthonormal in the spatial metric with the unit
// normal of the face first, and the two factors that take wave speeds of the frame to coordinate
// speeds, s -> lenr s - shift[0].
struct gkyl_gr_face_frame {
  double norm[3]; // Unit normal (contravariant components).
  double tau1[3]; // First tangent (contravariant components).
  double tau2[3]; // Second tangent (contravariant components).
  double lapse; // alpha.
  double lenr; // alpha sqrt(gamma^ij n_i n_j), n_i the covector of the face.
  // lenr beta^(a)/alpha, beta^(a) the components of the shift along norm, tau1, tau2. shift[0] is
  // n_i beta^i, the coordinate shift through the face.
  double shift[3];
};

// Metric at a node of a solver that reads the spatial metric, its inverse and its determinant but
// not their derivatives: the lapse, the shift, gamma_ij and gamma^ij (each in the order xx, xy,
// xz, yy, yz, zz) and sqrt(det gamma_ij).
struct gkyl_gr_node_metric {
  double lapse; // alpha.
  double shift[3]; // beta^i.
  double metric[6]; // gamma_ij.
  double metric_inv[6]; // gamma^ij.
  double sqrt_det; // sqrt(det gamma_ij).
};

// Geometry at a node of a solver that works at points: the metric with its gradient, and an
// orthonormal frame at the node (that of gkyl_gr_metric_point_face_frame for the triple of the
// coordinate directions), whose legs give the inverse metric, gamma^ij = sum_a e_a^i e_a^j.
struct gkyl_gr_node_geom {
  struct gkyl_gr_metric_point metric; // Metric and its gradient.
  struct gkyl_gr_face_frame frame; // Orthonormal frame, normal along gamma^xi.
};

/**
 * Metric of the slab through a point: the same lapse, shift and spatial metric, independent of
 * the coordinates beyond the first ndim, so that their derivatives along those coordinates vanish.
 * A fluid solved on an ndim-dimensional grid of a spacetime is the fluid of this slab spacetime:
 * its equations then have no transverse metric gradient that a transverse flux would balance.
 *
 * @param ndim Number of coordinates the metric depends on.
 * @param mp Metric at the point; on output, that of the slab.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_slab(int ndim, struct gkyl_gr_metric_point *mp)
{
  for (int k = ndim; k < 3; ++k) {
    mp->dlapse[k] = 0.0;
    for (int i = 0; i < 3; ++i) {
      mp->dshift[k][i] = 0.0;
      for (int j = 0; j < 3; ++j) {
        mp->dmetric[k][i][j] = 0.0;
      }
    }
  }
}

/**
 * Inverse of the spatial metric.
 *
 * @param mp Metric at the point.
 * @param inv On output, gamma^ij.
 * @return Determinant of gamma_ij.
 */
GKYL_CU_DH static inline double
gkyl_gr_metric_point_inv(const struct gkyl_gr_metric_point *mp, double inv[3][3])
{
  return gkyl_mat3_block_inv(3, mp->metric, inv);
}

/**
 * Extrinsic curvature of a stationary spacetime (d_t gamma_ij = 0), in the sign of York:
 * K_ij = (gamma_jk d_i beta^k + gamma_ik d_j beta^k + beta^k d_k gamma_ij)/(2 alpha).
 *
 * @param mp Metric at the point.
 * @param kij On output, K_ij.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_extrinsic_curvature(const struct gkyl_gr_metric_point *mp, double kij[3][3])
{
  double fac = 0.5 / mp->lapse;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double lie = 0.0;
      for (int k = 0; k < 3; ++k) {
        lie += mp->metric[j][k] * mp->dshift[i][k] + mp->metric[i][k] * mp->dshift[j][k] +
               mp->shift[k] * mp->dmetric[k][i][j];
      }
      kij[i][j] = fac * lie;
    }
  }
}

/**
 * Whether the slices of constant time are regular at a point: the lapse is positive. The lapse
 * vanishes on the horizon of a black hole in coordinates whose observers are at rest there
 * (Boyer-Lindquist, quasi-isotropic), which end on it.
 *
 * @param mp Metric at the point.
 * @return True when the lapse is positive.
 */
GKYL_CU_DH static inline bool
gkyl_gr_metric_point_is_regular(const struct gkyl_gr_metric_point *mp)
{
  return mp->lapse > 0.0;
}

/**
 * Time-time component of the spacetime metric, g_tt = -alpha^2 + beta_k beta^k: minus the squared
 * norm of the generator of the time translations, negative where observers at rest in the
 * coordinates exist.
 *
 * @param mp Metric at the point.
 * @return g_tt.
 */
GKYL_CU_DH static inline double
gkyl_gr_metric_point_gtt(const struct gkyl_gr_metric_point *mp)
{
  double gtt = -mp->lapse * mp->lapse;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      gtt += mp->metric[i][j] * mp->shift[i] * mp->shift[j];
    }
  }
  return gtt;
}

/**
 * Contravariant components of a spacetime covector w_mu: w^t = -(w_t - beta^j w_j) / alpha^2 and
 * w^i = gamma^ij w_j - beta^i w^t.
 *
 * @param mp Metric at the point.
 * @param inv Inverse of the spatial metric, gamma^ij.
 * @param wt Time component w_t.
 * @param wcov Spatial components w_i.
 * @param wcon On output, the spatial components w^i.
 * @return Time component w^t.
 */
GKYL_CU_DH static inline double
gkyl_gr_metric_point_raise(
  const struct gkyl_gr_metric_point *mp, const double inv[3][3], double wt, const double *wcov,
  double *wcon
)
{
  double normal = wt;
  for (int j = 0; j < 3; ++j) {
    normal -= mp->shift[j] * wcov[j];
  }
  double wt_con = -normal / (mp->lapse * mp->lapse);
  for (int i = 0; i < 3; ++i) {
    wcon[i] = -mp->shift[i] * wt_con;
    for (int j = 0; j < 3; ++j) {
      wcon[i] += inv[i][j] * wcov[j];
    }
  }
  return wt_con;
}

/**
 * Time component U^t of a four-velocity with the spatial components U^i: a root of
 * g_tt (U^t)^2 + 2 beta_i U^i U^t + gamma_ij U^i U^j + 1 = 0, the future one where g_tt is
 * negative, written so that it stays finite where g_tt vanishes (the horizon of a hole in
 * horizon-penetrating coordinates, for an infalling U^i).
 *
 * @param mp Metric at the point.
 * @param ucon Spatial components U^i.
 * @return Time component U^t.
 */
GKYL_CU_DH static inline double
gkyl_gr_metric_point_four_vel_time(const struct gkyl_gr_metric_point *mp, const double *ucon)
{
  double quad = -mp->lapse * mp->lapse, lin = 0.0, con = 1.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      quad += mp->metric[i][j] * mp->shift[i] * mp->shift[j];
      lin += 2.0 * mp->metric[i][j] * mp->shift[i] * ucon[j];
      con += mp->metric[i][j] * ucon[i] * ucon[j];
    }
  }
  return 2.0 * con / (-lin + sqrt(lin * lin - 4.0 * quad * con));
}

/**
 * Velocity that the normal observers measure for a four-velocity with the spatial components
 * U^i, v^i = (U^i / U^t + beta^i) / alpha, with U^t that of gkyl_gr_metric_point_four_vel_time.
 *
 * @param mp Metric at the point.
 * @param ucon Spatial components U^i.
 * @param vel On output, v^i.
 * @return Lorentz factor alpha U^t.
 */
GKYL_CU_DH static inline double
gkyl_gr_metric_point_eulerian_vel(
  const struct gkyl_gr_metric_point *mp, const double *ucon, double *vel
)
{
  double ut = gkyl_gr_metric_point_four_vel_time(mp, ucon);
  for (int i = 0; i < 3; ++i) {
    vel[i] = (ucon[i] / ut + mp->shift[i]) / mp->lapse;
  }
  return mp->lapse * ut;
}

/**
 * Energy of a particle of a given mass with the covariant momentum p_i, the constant of its
 * motion in a stationary spacetime: E = -p_t = alpha sqrt(m^2 + gamma^ij p_i p_j) - beta^i p_i.
 *
 * @param mp Metric at the point.
 * @param inv Inverse of the spatial metric, gamma^ij.
 * @param mass Mass of the particle.
 * @param pcov Covariant momentum p_i.
 * @return Energy E.
 */
GKYL_CU_DH static inline double
gkyl_gr_metric_point_energy(
  const struct gkyl_gr_metric_point *mp, const double inv[3][3], double mass, const double *pcov
)
{
  double mom_sq = 0.0, advect = 0.0;
  for (int i = 0; i < 3; ++i) {
    advect += mp->shift[i] * pcov[i];
    for (int j = 0; j < 3; ++j) {
      mom_sq += inv[i][j] * pcov[i] * pcov[j];
    }
  }
  return mp->lapse * sqrt(mass * mass + mom_sq) - advect;
}

/**
 * Triad of the first num x num block of the spatial metric and its inverse. The triad is the upper
 * triangular Cholesky factor of the block, gamma_ij = sum_a triad[i][a] triad[j][a] for i, j < num
 * with triad[i][a] = 0 for a < i: the first num coordinate directions orthonormalized from the last
 * to the first, so that the last leg lies along the last direction and the first along the
 * gradient of the first coordinate within the block. With num = 3 the legs are those of
 * gkyl_gr_metric_point_face_frame for the coordinate directions. The factor of a block is not the
 * block of the factor of the whole metric when the other directions couple to the block. Entries
 * outside the block are zero.
 *
 * @param num Size of the block (1, 2 or 3).
 * @param mp Metric at the point.
 * @param triad On output, triad[i][a] = e_i^a (coordinate index i, leg index a).
 * @param triad_inv On output, the inverse of the triad, triad_inv[a][i] = e_a^i.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_triad(
  int num, const struct gkyl_gr_metric_point *mp, double triad[3][3], double triad_inv[3][3]
)
{
  const double(*metric)[3] = mp->metric;
  for (int i = 0; i < 3; ++i) {
    for (int a = 0; a < 3; ++a) {
      triad[i][a] = triad_inv[i][a] = 0.0;
    }
  }
  for (int i = num - 1; i >= 0; --i) {
    for (int a = num - 1; a > i; --a) {
      double sum = metric[i][a];
      for (int b = a + 1; b < num; ++b) {
        sum -= triad[i][b] * triad[a][b];
      }
      triad[i][a] = sum / triad[a][a];
    }
    double sum = metric[i][i];
    for (int b = i + 1; b < num; ++b) {
      sum -= triad[i][b] * triad[i][b];
    }
    triad[i][i] = sqrt(sum);
  }
  for (int a = num - 1; a >= 0; --a) {
    triad_inv[a][a] = 1.0 / triad[a][a];
    for (int i = a - 1; i >= 0; --i) {
      double sum = 0.0;
      for (int b = i + 1; b <= a; ++b) {
        sum -= triad[i][b] * triad_inv[b][a];
      }
      triad_inv[i][a] = sum / triad[i][i];
    }
  }
}

/**
 * Gradient of the triad of gkyl_gr_metric_point_triad along the three coordinate directions. With
 * the block gamma = U U^T, d_k U = U Phi(U^-1 (d_k gamma) U^-T), Phi the strictly upper triangle
 * plus half the diagonal (U^-1 d_k U is upper triangular and its symmetric part is half the
 * argument of Phi).
 *
 * @param num Size of the block (1, 2 or 3).
 * @param mp Metric at the point, with its gradient.
 * @param triad Triad of the block, from gkyl_gr_metric_point_triad.
 * @param triad_inv Inverse of the triad, from gkyl_gr_metric_point_triad.
 * @param dtriad On output, dtriad[k][i][a] = d_k triad[i][a], zero outside the block.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_triad_grad(
  int num, const struct gkyl_gr_metric_point *mp, const double triad[3][3],
  const double triad_inv[3][3], double dtriad[3][3][3]
)
{
  for (int k = 0; k < 3; ++k) {
    // inv_dmetric = U^-1 d_k gamma, phi = Phi(inv_dmetric U^-T).
    double inv_dmetric[3][3] = {{0.0}}, phi[3][3] = {{0.0}};
    for (int a = 0; a < num; ++a) {
      for (int j = 0; j < num; ++j) {
        for (int i = 0; i < num; ++i) {
          inv_dmetric[a][j] += triad_inv[a][i] * mp->dmetric[k][i][j];
        }
      }
    }
    for (int a = 0; a < num; ++a) {
      double sum = 0.0;
      for (int j = 0; j < num; ++j) {
        sum += inv_dmetric[a][j] * triad_inv[a][j];
      }
      phi[a][a] = 0.5 * sum;
      for (int b = a + 1; b < num; ++b) {
        sum = 0.0;
        for (int j = 0; j < num; ++j) {
          sum += inv_dmetric[a][j] * triad_inv[b][j];
        }
        phi[a][b] = sum;
      }
    }
    for (int i = 0; i < 3; ++i) {
      for (int a = 0; a < 3; ++a) {
        double sum = 0.0;
        for (int b = 0; b < num; ++b) {
          sum += triad[i][b] * phi[b][a];
        }
        dtriad[k][i][a] = sum;
      }
    }
  }
}

/**
 * Reciprocal of a triple of vectors: conorm . norm = 1, conorm . tau1 = conorm . tau2 = 0, and
 * cyclic. For a triad orthonormal in a metric these are its legs with the index lowered; no metric
 * is needed.
 *
 * @param norm First vector.
 * @param tau1 Second vector.
 * @param tau2 Third vector.
 * @param conorm On output, reciprocal of norm.
 * @param cotau1 On output, reciprocal of tau1.
 * @param cotau2 On output, reciprocal of tau2.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_recip_triple(
  const double *norm, const double *tau1, const double *tau2, double *conorm, double *cotau1,
  double *cotau2
)
{
  conorm[0] = tau1[1] * tau2[2] - tau1[2] * tau2[1];
  conorm[1] = tau1[2] * tau2[0] - tau1[0] * tau2[2];
  conorm[2] = tau1[0] * tau2[1] - tau1[1] * tau2[0];
  double dinv = 1.0 / (norm[0] * conorm[0] + norm[1] * conorm[1] + norm[2] * conorm[2]);
  cotau1[0] = (tau2[1] * norm[2] - tau2[2] * norm[1]) * dinv;
  cotau1[1] = (tau2[2] * norm[0] - tau2[0] * norm[2]) * dinv;
  cotau1[2] = (tau2[0] * norm[1] - tau2[1] * norm[0]) * dinv;
  cotau2[0] = (norm[1] * tau1[2] - norm[2] * tau1[1]) * dinv;
  cotau2[1] = (norm[2] * tau1[0] - norm[0] * tau1[2]) * dinv;
  cotau2[2] = (norm[0] * tau1[1] - norm[1] * tau1[0]) * dinv;
  conorm[0] *= dinv;
  conorm[1] *= dinv;
  conorm[2] *= dinv;
}

/**
 * Frame of a face from the metric at a point of the face and the triple of the face in flat
 * space (the triple of gkyl_wave_cell_geom): the normal becomes gamma^ij n_j normalized in the
 * metric, and the two tangents are orthonormalized against it in the metric (Gram-Schmidt, tau2
 * first, so tau2 keeps the direction of the second flat tangent). For the coordinate directions
 * (ex, ey, ez) the legs are the gradient of the first coordinate, the second direction made
 * orthogonal to the third, and the third direction. With the identity metric the triple is
 * returned unchanged.
 *
 * @param mp Metric at the point.
 * @param norm_flat Unit normal of the face in flat space (used as the covector of the face).
 * @param tau1_flat First tangent of the face in flat space.
 * @param tau2_flat Second tangent of the face in flat space.
 * @param frame On output, the frame.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_face_frame(
  const struct gkyl_gr_metric_point *mp, const double *norm_flat, const double *tau1_flat,
  const double *tau2_flat, struct gkyl_gr_face_frame *frame
)
{
  double inv[3][3];
  gkyl_gr_metric_point_inv(mp, inv);
  const double(*g)[3] = mp->metric;

  double gnn = 0.0;
  for (int i = 0; i < 3; ++i) {
    frame->norm[i] = inv[i][0] * norm_flat[0] + inv[i][1] * norm_flat[1] + inv[i][2] * norm_flat[2];
    gnn += frame->norm[i] * norm_flat[i];
  }
  double sgnn = sqrt(gnn);
  for (int i = 0; i < 3; ++i) {
    frame->norm[i] /= sgnn;
  }

  // Legs with the index lowered as they are built, for the projections.
  double lnorm[3], ltau2[3];
  for (int i = 0; i < 3; ++i) {
    lnorm[i] = g[i][0] * frame->norm[0] + g[i][1] * frame->norm[1] + g[i][2] * frame->norm[2];
  }
  double t2n = lnorm[0] * tau2_flat[0] + lnorm[1] * tau2_flat[1] + lnorm[2] * tau2_flat[2];
  double nrm = 0.0;
  for (int i = 0; i < 3; ++i) {
    frame->tau2[i] = tau2_flat[i] - t2n * frame->norm[i];
  }
  for (int i = 0; i < 3; ++i) {
    ltau2[i] = g[i][0] * frame->tau2[0] + g[i][1] * frame->tau2[1] + g[i][2] * frame->tau2[2];
    nrm += ltau2[i] * frame->tau2[i];
  }
  nrm = sqrt(nrm);
  for (int i = 0; i < 3; ++i) {
    frame->tau2[i] /= nrm;
    ltau2[i] /= nrm;
  }
  double t1n = lnorm[0] * tau1_flat[0] + lnorm[1] * tau1_flat[1] + lnorm[2] * tau1_flat[2];
  double t1t = ltau2[0] * tau1_flat[0] + ltau2[1] * tau1_flat[1] + ltau2[2] * tau1_flat[2];
  double ltau1[3];
  nrm = 0.0;
  for (int i = 0; i < 3; ++i) {
    frame->tau1[i] = tau1_flat[i] - t1n * frame->norm[i] - t1t * frame->tau2[i];
  }
  for (int i = 0; i < 3; ++i) {
    ltau1[i] = g[i][0] * frame->tau1[0] + g[i][1] * frame->tau1[1] + g[i][2] * frame->tau1[2];
    nrm += ltau1[i] * frame->tau1[i];
  }
  nrm = sqrt(nrm);
  for (int i = 0; i < 3; ++i) {
    frame->tau1[i] /= nrm;
    ltau1[i] /= nrm;
  }

  frame->lapse = mp->lapse;
  frame->lenr = mp->lapse * sgnn;
  const double *beta = mp->shift;
  frame->shift[0] = norm_flat[0] * beta[0] + norm_flat[1] * beta[1] + norm_flat[2] * beta[2];
  frame->shift[1] = sgnn * (ltau1[0] * beta[0] + ltau1[1] * beta[1] + ltau1[2] * beta[2]);
  frame->shift[2] = sgnn * (ltau2[0] * beta[0] + ltau2[1] * beta[1] + ltau2[2] * beta[2]);
}

/**
 * Frame of the coordinate directions at a point (that of gkyl_gr_metric_point_face_frame for the
 * triple of the coordinate directions) from the legs of a frame orthonormal in the spatial metric
 * there: the metric is gamma_ij = sum_a e^a_i e^a_j, with e^a the reciprocals of the legs.
 *
 * @param frame Frame at the point (its legs are read).
 * @param coord On output, the frame of the coordinate directions, with lapse 1 and no shift.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_coord_frame(
  const struct gkyl_gr_face_frame *frame, struct gkyl_gr_face_frame *coord
)
{
  double co[3][3];
  gkyl_gr_metric_point_recip_triple(frame->norm, frame->tau1, frame->tau2, co[0], co[1], co[2]);
  struct gkyl_gr_metric_point mp;
  mp.lapse = 1.0;
  for (int i = 0; i < 3; ++i) {
    mp.shift[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      mp.metric[i][j] = co[0][i] * co[0][j] + co[1][i] * co[1][j] + co[2][i] * co[2][j];
    }
  }
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, coord);
}

/**
 * Legs of a frame carried to a second point so that they have there the components in the frame
 * of the coordinate directions (gkyl_gr_metric_point_coord_frame) that they have at the first
 * point. A covector at the second point then has the components along the carried legs that a
 * covector at the first point with the same components in the frame of the coordinate directions
 * has along the legs of the frame. With the identity metric at both points the legs are unchanged.
 *
 * @param frame Frame at the first point.
 * @param frame_to A frame at the second point (its legs are read).
 * @param carried On output, the carried legs, with the lapse, lenr and shift of frame.
 */
GKYL_CU_DH static inline void
gkyl_gr_metric_point_carry_frame(
  const struct gkyl_gr_face_frame *frame, const struct gkyl_gr_face_frame *frame_to,
  struct gkyl_gr_face_frame *carried
)
{
  struct gkyl_gr_face_frame coord, coord_to;
  gkyl_gr_metric_point_coord_frame(frame, &coord);
  gkyl_gr_metric_point_coord_frame(frame_to, &coord_to);
  double co[3][3];
  gkyl_gr_metric_point_recip_triple(coord.norm, coord.tau1, coord.tau2, co[0], co[1], co[2]);
  const double *legs[3] = {frame->norm, frame->tau1, frame->tau2};
  const double *legs_to[3] = {coord_to.norm, coord_to.tau1, coord_to.tau2};
  double *out[3] = {carried->norm, carried->tau1, carried->tau2};
  for (int k = 0; k < 3; ++k) {
    // Components of leg k along the frame of the coordinate directions at the first point.
    double comp[3];
    for (int a = 0; a < 3; ++a) {
      comp[a] = co[a][0] * legs[k][0] + co[a][1] * legs[k][1] + co[a][2] * legs[k][2];
    }
    for (int j = 0; j < 3; ++j) {
      out[k][j] = comp[0] * legs_to[0][j] + comp[1] * legs_to[1][j] + comp[2] * legs_to[2][j];
    }
  }
  carried->lapse = frame->lapse;
  carried->lenr = frame->lenr;
  for (int i = 0; i < 3; ++i) {
    carried->shift[i] = frame->shift[i];
  }
}
