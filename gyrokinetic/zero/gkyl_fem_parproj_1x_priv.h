#pragma once

#include <stdbool.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_fem_parproj.h>
#include <gkyl_mat_triples.h>
#include <gkyl_range.h>

#ifdef GKYL_HAVE_CUDA

struct gkyl_fem_parproj_thomas_1x {
  bool active;
  bool is_cyclic;
  long n;
  double sm_vlast;
  double sm_inv_denom;
  double *factors_cu; // [mult, inv_piv, sup] (3*n) or [mult, inv_piv, sup, z] (4*n)
  double *rhs_cu; // Length n device buffer for split set_rhs + solve API
};

// Try to extract and prefactor a 1x_ser_p1 tridiagonal (or cyclic tridiagonal)
// linear system from host triples tri0. Returns true and populates t if the
// system is strictly tridiagonal (+ periodic corners), N >= 3, and all Thomas /
// Sherman-Morrison pivots pass the stability guard.
bool gkyl_fem_parproj_thomas_1x_try_init_cu(
  struct gkyl_fem_parproj_thomas_1x *t, const struct gkyl_mat_triples *tri0, long n, bool isperiodic
);

void gkyl_fem_parproj_thomas_1x_release_cu(struct gkyl_fem_parproj_thomas_1x *t);

// Direct STACK:0 1x_ser_p1 set_rhs and get_sol kernels (used by both the Thomas
// split API and the cuDSS 1x_ser_p1 fallback).
void gkyl_fem_parproj_set_rhs_1x_ser_p1_cu(
  double *rhs_cu, const struct gkyl_array *rhsin, const struct gkyl_array *weight_rhs,
  const struct gkyl_array *phibc, const struct gkyl_range *solve_range,
  enum gkyl_fem_parproj_bc_type bctype, bool has_weight_rhs
);

void gkyl_fem_parproj_get_sol_1x_ser_p1_cu(
  struct gkyl_array *phiout, const double *x_cu, const struct gkyl_range *solve_range,
  bool isperiodic
);

// Solve Ax = rhs_cu in-place using the prefactored 1x Thomas/Sherman-Morrison
// factors and write the modal 1x_ser_p1 solution into phiout.
void gkyl_fem_parproj_thomas_1x_solve_cu(
  const struct gkyl_fem_parproj_thomas_1x *t, const struct gkyl_range *solve_range, bool isperiodic,
  struct gkyl_array *phiout
);

// Single-launch alias-safe (rhsin == phiout allowed) 1x_ser_p1 fused set_rhs +
// Thomas/Sherman-Morrison solve + get_sol.
void gkyl_fem_parproj_thomas_1x_advance_cu(
  const struct gkyl_fem_parproj_thomas_1x *t, const struct gkyl_array *rhsin,
  const struct gkyl_array *weight_rhs, const struct gkyl_array *phibc,
  const struct gkyl_range *solve_range, enum gkyl_fem_parproj_bc_type bctype, bool has_weight_rhs,
  struct gkyl_array *phiout
);

// Single-launch 1x_ser_p1 Thomas/Sherman-Morrison advance wrapper taking gkyl_fem_parproj*.
// Returns true if handled on the fast 1x Thomas path, false if caller should use set_rhs + solve.
bool gkyl_fem_parproj_advance_1x_p1_cu(
  struct gkyl_fem_parproj *up, const struct gkyl_array *rhsin, const struct gkyl_array *phibc,
  struct gkyl_array *phiout
);

#endif
