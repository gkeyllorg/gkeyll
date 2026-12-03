// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_fluid_em_coupling_kernels.h>
#include <gkyl_fluid_em_coupling_sr_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <assert.h>

typedef void (*fluid_em_coupling_t)(
  int num_species, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
  double epsilon0, bool is_field_static, double dt, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
);

typedef void (*fluid_em_coupling_sr_t)(
  int num_species, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
  const bool is_sr[GKYL_MAX_SPECIES], const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES],
  double epsilon0, bool is_field_static, double dt, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
);

struct gkyl_dg_calc_fluid_em_coupling {
  struct gkyl_range conf_range; // Configuration space range of the update

  fluid_em_coupling_t fluid_em_coupling; // kernel for the source update of the nodes of a cell
  // The same with special relativistic species; used when num_sr > 0.
  fluid_em_coupling_sr_t fluid_em_coupling_sr;

  bool is_field_static; // true if the EM fields are static: the species currents do not advance E

  int num_species; // number of species being implicitly solved for
  double qbym[GKYL_MAX_SPECIES]; // charge/mass ratio for each species
  bool has_energy[GKYL_MAX_SPECIES]; // whether the state of each species carries an energy
  int num_sr; // number of special relativistic species
  bool is_sr[GKYL_MAX_SPECIES]; // whether each species is special relativistic
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES]; // equation of state of each relativistic species
  double epsilon0; // permittivity of free space

  uint32_t flags;
  struct gkyl_dg_calc_fluid_em_coupling *on_dev; // pointer to itself or device data
};

// Nodal locally implicit source kernels (p=1 serendipity only; indexed [cdim-1])
GKYL_CU_D static const fluid_em_coupling_t ser_fluid_em_coupling_kernels[] = {
  fluid_em_coupling_1x_ser_p1, fluid_em_coupling_2x_ser_p1, fluid_em_coupling_3x_ser_p1
};

// The same with special relativistic species.
GKYL_CU_D static const fluid_em_coupling_sr_t ser_fluid_em_coupling_sr_kernels[] = {
  fluid_em_coupling_sr_1x_ser_p1, fluid_em_coupling_sr_2x_ser_p1, fluid_em_coupling_sr_3x_ser_p1
};

GKYL_CU_D static fluid_em_coupling_t
choose_fluid_em_coupling_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  // The tensor and serendipity p = 1 bases are the same.
  assert(
    poly_order == 1 && (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)
  );
  return ser_fluid_em_coupling_kernels[cdim - 1];
}

GKYL_CU_D static fluid_em_coupling_sr_t
choose_fluid_em_coupling_sr_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  assert(
    poly_order == 1 && (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)
  );
  return ser_fluid_em_coupling_sr_kernels[cdim - 1];
}
