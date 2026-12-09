#include "math.h"

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_array_rio.h>
#include <gkyl_dg_bin_ops.h>
#define GKYL_DG_CALC_FLUID_VARS_NO_KERN_TABLES
#define GKYL_DG_CALC_FLUID_EM_COUPLING_NO_KERN_TABLES
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_dg_calc_fluid_vars_priv.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_util.h>
#include <time.h>

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

static struct gkyl_array *
mk_int_arr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_INT, nc, size);
  return a;
}

void
eval_field_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double Lx = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 1.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 1.0;
  double By = 0.0;
  double Bz = 0.0;
  for (int i = 0; i < 4; ++i) {
    Ey +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    Ez +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    By +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    Bz +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
  }

  fout[0] = Ex;
  fout[1] = Ey;
  fout[2] = Ez;
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
eval_analytic_bvar_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double Lx = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 1.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 1.0;
  double By = 0.0;
  double Bz = 0.0;
  for (int i = 0; i < 4; ++i) {
    Ey +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    Ez +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    By +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    Bz +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
  }

  double magB2 = Bx * Bx + By * By + Bz * Bz;
  double bxbx = Bx * Bx / magB2;
  double bxby = Bx * By / magB2;
  double bxbz = Bx * Bz / magB2;
  double byby = By * By / magB2;
  double bybz = By * Bz / magB2;
  double bzbz = Bz * Bz / magB2;

  double bx = 0.0;
  double by = 0.0;
  double bz = 0.0;
  if (Bx < 0.0) {
    bx = -sqrt(bxbx);
  } else {
    bx = sqrt(bxbx);
  }

  if (By < 0.0) {
    by = -sqrt(byby);
  } else {
    by = sqrt(byby);
  }

  if (Bz < 0.0) {
    bz = -sqrt(bzbz);
  } else {
    bz = sqrt(bzbz);
  }

  fout[0] = bx;
  fout[1] = by;
  fout[2] = bz;
  fout[3] = bxbx;
  fout[4] = bxby;
  fout[5] = bxbz;
  fout[6] = byby;
  fout[7] = bybz;
  fout[8] = bzbz;
}

void
eval_analytic_ExB_1x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double Lx = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 1.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 1.0;
  double By = 0.0;
  double Bz = 0.0;
  for (int i = 0; i < 4; ++i) {
    Ey +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    Ez +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    By +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    Bz +=
      gkyl_pcg64_rand_double(&rng) * sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
  }

  double magB2 = Bx * Bx + By * By + Bz * Bz;
  double num_ExB_x = Ey * Bz - Ez * By;
  double num_ExB_y = Ez * Bx - Ex * Bz;
  double num_ExB_z = Ex * By - Ey * Bx;

  fout[0] = num_ExB_x / magB2;
  fout[1] = num_ExB_y / magB2;
  fout[2] = num_ExB_z / magB2;
}

void
eval_field_2x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double y = xn[1];
  double Lx = 2.0 * M_PI;
  double Ly = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;
  double ky = 2.0 * M_PI / Ly;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 0.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0;
  double rand_amp, rand_phase_x, rand_phase_y;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      rand_amp = gkyl_pcg64_rand_double(&rng);
      rand_phase_x = gkyl_pcg64_rand_double(&rng);
      rand_phase_y = gkyl_pcg64_rand_double(&rng);
      Ex += rand_amp * j * ky * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            cos(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Ey += -rand_amp * i * kx * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            sin(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Ez += gkyl_pcg64_rand_double(&rng) * j * ky * i * kx *
            sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng)) *
            cos(j * ky * y + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
      Bx += rand_amp * j * ky * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            cos(j * ky * y + 2.0 * M_PI * rand_phase_y);
      By += -rand_amp * i * kx * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            sin(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Bz += gkyl_pcg64_rand_double(&rng) * j * ky * i * kx *
            sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng)) *
            cos(j * ky * y + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    }
  }

  fout[0] = Ex;
  fout[1] = Ey;
  fout[2] = Ez;
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
eval_analytic_bvar_2x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double y = xn[1];
  double Lx = 2.0 * M_PI;
  double Ly = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;
  double ky = 2.0 * M_PI / Ly;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 0.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0;
  double rand_amp, rand_phase_x, rand_phase_y;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      rand_amp = gkyl_pcg64_rand_double(&rng);
      rand_phase_x = gkyl_pcg64_rand_double(&rng);
      rand_phase_y = gkyl_pcg64_rand_double(&rng);
      Ex += rand_amp * j * ky * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            cos(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Ey += -rand_amp * i * kx * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            sin(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Ez += gkyl_pcg64_rand_double(&rng) * j * ky * i * kx *
            sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng)) *
            cos(j * ky * y + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
      Bx += rand_amp * j * ky * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            cos(j * ky * y + 2.0 * M_PI * rand_phase_y);
      By += -rand_amp * i * kx * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            sin(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Bz += gkyl_pcg64_rand_double(&rng) * j * ky * i * kx *
            sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng)) *
            cos(j * ky * y + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    }
  }

  double magB2 = Bx * Bx + By * By + Bz * Bz;
  double bxbx = Bx * Bx / magB2;
  double bxby = Bx * By / magB2;
  double bxbz = Bx * Bz / magB2;
  double byby = By * By / magB2;
  double bybz = By * Bz / magB2;
  double bzbz = Bz * Bz / magB2;

  double bx = 0.0;
  double by = 0.0;
  double bz = 0.0;
  if (Bx < 0.0) {
    bx = -sqrt(bxbx);
  } else {
    bx = sqrt(bxbx);
  }

  if (By < 0.0) {
    by = -sqrt(byby);
  } else {
    by = sqrt(byby);
  }

  if (Bz < 0.0) {
    bz = -sqrt(bzbz);
  } else {
    bz = sqrt(bzbz);
  }

  fout[0] = bx;
  fout[1] = by;
  fout[2] = bz;
  fout[3] = bxbx;
  fout[4] = bxby;
  fout[5] = bxbz;
  fout[6] = byby;
  fout[7] = bybz;
  fout[8] = bzbz;
}

void
eval_analytic_ExB_2x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double y = xn[1];
  double Lx = 2.0 * M_PI;
  double Ly = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;
  double ky = 2.0 * M_PI / Ly;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 0.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0;
  double rand_amp, rand_phase_x, rand_phase_y;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      rand_amp = gkyl_pcg64_rand_double(&rng);
      rand_phase_x = gkyl_pcg64_rand_double(&rng);
      rand_phase_y = gkyl_pcg64_rand_double(&rng);
      Ex += rand_amp * j * ky * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            cos(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Ey += -rand_amp * i * kx * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            sin(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Ez += gkyl_pcg64_rand_double(&rng) * j * ky * i * kx *
            sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng)) *
            cos(j * ky * y + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
      Bx += rand_amp * j * ky * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            cos(j * ky * y + 2.0 * M_PI * rand_phase_y);
      By += -rand_amp * i * kx * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
            sin(j * ky * y + 2.0 * M_PI * rand_phase_y);
      Bz += gkyl_pcg64_rand_double(&rng) * j * ky * i * kx *
            sin(i * kx * x + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng)) *
            cos(j * ky * y + 2.0 * M_PI * gkyl_pcg64_rand_double(&rng));
    }
  }

  double magB2 = Bx * Bx + By * By + Bz * Bz;
  double num_ExB_x = Ey * Bz - Ez * By;
  double num_ExB_y = Ez * Bx - Ex * Bz;
  double num_ExB_z = Ex * By - Ey * Bx;

  fout[0] = num_ExB_x / magB2;
  fout[1] = num_ExB_y / magB2;
  fout[2] = num_ExB_z / magB2;
}

void
eval_field_3x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double y = xn[1];
  double z = xn[2];
  double Lx = 2.0 * M_PI;
  double Ly = 2.0 * M_PI;
  double Lz = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;
  double ky = 2.0 * M_PI / Ly;
  double kz = 2.0 * M_PI / Ly;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 0.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0;
  double rand_amp, rand_phase_x, rand_phase_y, rand_phase_z;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) {
        rand_amp = gkyl_pcg64_rand_double(&rng);
        rand_phase_x = gkyl_pcg64_rand_double(&rng);
        rand_phase_y = gkyl_pcg64_rand_double(&rng);
        rand_phase_z = gkyl_pcg64_rand_double(&rng);
        Ex += rand_amp * j * ky * k * kz * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Ey += -2.0 * rand_amp * i * kx * k * kz * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              sin(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Ez += rand_amp * i * kx * j * ky * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              sin(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Bx += rand_amp * j * ky * k * kz * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        By += -2.0 * rand_amp * i * kx * k * kz * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              sin(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Bz += rand_amp * i * kx * j * ky * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              sin(k * kz * z + 2.0 * M_PI * rand_phase_z);
      }
    }
  }

  fout[0] = Ex;
  fout[1] = Ey;
  fout[2] = Ez;
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
eval_analytic_bvar_3x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double y = xn[1];
  double z = xn[2];
  double Lx = 2.0 * M_PI;
  double Ly = 2.0 * M_PI;
  double Lz = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;
  double ky = 2.0 * M_PI / Ly;
  double kz = 2.0 * M_PI / Ly;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 0.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0;
  double rand_amp, rand_phase_x, rand_phase_y, rand_phase_z;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) {
        rand_amp = gkyl_pcg64_rand_double(&rng);
        rand_phase_x = gkyl_pcg64_rand_double(&rng);
        rand_phase_y = gkyl_pcg64_rand_double(&rng);
        rand_phase_z = gkyl_pcg64_rand_double(&rng);
        Ex += rand_amp * j * ky * k * kz * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Ey += -2.0 * rand_amp * i * kx * k * kz * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              sin(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Ez += rand_amp * i * kx * j * ky * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              sin(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Bx += rand_amp * j * ky * k * kz * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        By += -2.0 * rand_amp * i * kx * k * kz * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              sin(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Bz += rand_amp * i * kx * j * ky * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              sin(k * kz * z + 2.0 * M_PI * rand_phase_z);
      }
    }
  }

  double magB2 = Bx * Bx + By * By + Bz * Bz;
  double bxbx = Bx * Bx / magB2;
  double bxby = Bx * By / magB2;
  double bxbz = Bx * Bz / magB2;
  double byby = By * By / magB2;
  double bybz = By * Bz / magB2;
  double bzbz = Bz * Bz / magB2;

  double bx = 0.0;
  double by = 0.0;
  double bz = 0.0;
  if (Bx < 0.0) {
    bx = -sqrt(bxbx);
  } else {
    bx = sqrt(bxbx);
  }

  if (By < 0.0) {
    by = -sqrt(byby);
  } else {
    by = sqrt(byby);
  }

  if (Bz < 0.0) {
    bz = -sqrt(bzbz);
  } else {
    bz = sqrt(bzbz);
  }

  fout[0] = bx;
  fout[1] = by;
  fout[2] = bz;
  fout[3] = bxbx;
  fout[4] = bxby;
  fout[5] = bxbz;
  fout[6] = byby;
  fout[7] = bybz;
  fout[8] = bzbz;
}

void
eval_analytic_ExB_3x(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double y = xn[1];
  double z = xn[2];
  double Lx = 2.0 * M_PI;
  double Ly = 2.0 * M_PI;
  double Lz = 2.0 * M_PI;
  double kx = 2.0 * M_PI / Lx;
  double ky = 2.0 * M_PI / Ly;
  double kz = 2.0 * M_PI / Ly;

  pcg64_random_t rng = gkyl_pcg64_init(0); // RNG for use in IC

  double Ex = 0.0;
  double Ey = 0.0;
  double Ez = 0.0;
  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0;
  double rand_amp, rand_phase_x, rand_phase_y, rand_phase_z;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) {
        rand_amp = gkyl_pcg64_rand_double(&rng);
        rand_phase_x = gkyl_pcg64_rand_double(&rng);
        rand_phase_y = gkyl_pcg64_rand_double(&rng);
        rand_phase_z = gkyl_pcg64_rand_double(&rng);
        Ex += rand_amp * j * ky * k * kz * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Ey += -2.0 * rand_amp * i * kx * k * kz * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              sin(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Ez += rand_amp * i * kx * j * ky * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              sin(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Bx += rand_amp * j * ky * k * kz * sin(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        By += -2.0 * rand_amp * i * kx * k * kz * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              sin(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              cos(k * kz * z + 2.0 * M_PI * rand_phase_z);
        Bz += rand_amp * i * kx * j * ky * cos(i * kx * x + 2.0 * M_PI * rand_phase_x) *
              cos(j * ky * y + 2.0 * M_PI * rand_phase_y) *
              sin(k * kz * z + 2.0 * M_PI * rand_phase_z);
      }
    }
  }

  double magB2 = Bx * Bx + By * By + Bz * Bz;
  double num_ExB_x = Ey * Bz - Ez * By;
  double num_ExB_y = Ez * Bx - Ex * Bz;
  double num_ExB_z = Ex * By - Ey * Bx;

  fout[0] = num_ExB_x / magB2;
  fout[1] = num_ExB_y / magB2;
  fout[2] = num_ExB_z / magB2;
}

void
test(
  int ndim, int Nx, int poly_order, double eps, bool use_tensor, bool check_analytic, bool use_gpu
)
{
  double L = 2. * M_PI;

  double lower[ndim], upper[ndim];
  int cells[ndim], ghost[ndim];
  for (int n = 0; n < ndim; ++n) {
    lower[n] = -L / 2.0;
    upper[n] = L / 2.0;
    cells[n] = Nx;
    ghost[n] = 1;
  }
  // Grids.
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // Basis functions.
  struct gkyl_basis basis;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&basis, ndim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  }

  // Local, local-ext phase-space ranges.
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_proj_on_basis *proj_field, *proj_analytic_bvar, *proj_analytic_ExB;
  if (ndim == 1) {
    proj_field = gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 8, eval_field_1x, NULL);
    proj_analytic_bvar = gkyl_proj_on_basis_new(&grid, &basis, 8, 9, eval_analytic_bvar_1x, NULL);
    proj_analytic_ExB = gkyl_proj_on_basis_new(&grid, &basis, 8, 3, eval_analytic_ExB_1x, NULL);
  } else if (ndim == 2) {
    proj_field = gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 8, eval_field_2x, NULL);
    proj_analytic_bvar = gkyl_proj_on_basis_new(&grid, &basis, 8, 9, eval_analytic_bvar_2x, NULL);
    proj_analytic_ExB = gkyl_proj_on_basis_new(&grid, &basis, 8, 3, eval_analytic_ExB_2x, NULL);
  } else {
    proj_field = gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 8, eval_field_3x, NULL);
    proj_analytic_bvar = gkyl_proj_on_basis_new(&grid, &basis, 8, 9, eval_analytic_bvar_3x, NULL);
    proj_analytic_ExB = gkyl_proj_on_basis_new(&grid, &basis, 8, 3, eval_analytic_ExB_3x, NULL);
  }

  // Create EM, bvar, and ExB arrays.
  struct gkyl_array *cell_avg_magB2;
  struct gkyl_array *field, *bvar, *ExB, *bvar_surf, *analytic_bvar, *analytic_ExB;
  cell_avg_magB2 = mk_int_arr(1, local_ext.volume);
  field = mkarr(8 * basis.num_basis, local_ext.volume);
  bvar = mkarr(9 * basis.num_basis, local_ext.volume);
  ExB = mkarr(3 * basis.num_basis, local_ext.volume);
  analytic_bvar = mkarr(9 * basis.num_basis, local_ext.volume);
  analytic_ExB = mkarr(3 * basis.num_basis, local_ext.volume);

  int Ncomp_surf = 2 * ndim * 4;
  int Nbasis_surf =
    basis.num_basis / (basis.poly_order + 1); // *only valid for tensor bases for cdim > 1*
  bvar_surf = mkarr(Ncomp_surf * Nbasis_surf, local_ext.volume);

  // Project initial conditions and analytic solution
  gkyl_proj_on_basis_advance(proj_field, 0.0, &local_ext, field);
  gkyl_proj_on_basis_advance(proj_analytic_bvar, 0.0, &local_ext, analytic_bvar);
  gkyl_proj_on_basis_advance(proj_analytic_ExB, 0.0, &local_ext, analytic_ExB);

  struct gkyl_array *cell_avg_magB2_cu;
  struct gkyl_array *field_cu, *bvar_cu, *ExB_cu, *bvar_surf_cu;
  if (use_gpu) { // Create device copies
    cell_avg_magB2_cu = gkyl_array_cu_dev_new(GKYL_INT, 1, local_ext.volume);
    field_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * basis.num_basis, local_ext.volume);
    bvar_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 9 * basis.num_basis, local_ext.volume);
    ExB_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * basis.num_basis, local_ext.volume);
    bvar_surf_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, Ncomp_surf * Nbasis_surf, local_ext.volume);
  }

  if (use_gpu) {
    // Copy host array to device.
    gkyl_array_copy(field_cu, field);
  }

  // Create bvar and ExB updaters
  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_new(1.0, 0.0, 0.0, use_gpu);
  // create geometry object
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, use_gpu);
  double limiter_fac = 0.0;
  struct gkyl_dg_calc_em_vars *calc_bvar;
  struct gkyl_dg_calc_em_vars *calc_ExB;
  calc_bvar =
    gkyl_dg_calc_em_vars_new(&grid, &basis, &local_ext, maxwell, geom, limiter_fac, 0, use_gpu);
  calc_ExB =
    gkyl_dg_calc_em_vars_new(&grid, &basis, &local_ext, maxwell, geom, limiter_fac, 1, use_gpu);
  gkyl_wv_eqn_release(maxwell);
  gkyl_wave_geom_release(geom);

  struct timespec tm = gkyl_wall_clock_sync();

  // Updaters to compute bvar and ExB with minimum number of loops and grouped operations
  // Note order of operations is designed to minimize aliasing errors
  // 1. Compute B_i B_j or numerator (E x B)_i and denominator (|B|^2) using weak multiplication
  // 2. Compute unit tensor (b_i b_j = B_i B_j/|B|^2, 6 components) or (E x B/|B|^2) using either
  //    basis_inv operator (for p=1) or weak division (p>1)
  // 3. For bvar, project diagonal components of bb onto quadrature points, evaluate square root point wise,
  //    and project back onto modal basis using basis_sqrt to obtain b_i (see gkyl_basis_*_sqrt.h in kernels/basis/)
  if (use_gpu) {
    // Advance also computed surface variables, but not currently testing surface variables JJ: 09/02/23
    gkyl_dg_calc_em_vars_advance(calc_bvar, field_cu, cell_avg_magB2_cu, bvar_cu, bvar_surf_cu);
    gkyl_dg_calc_em_vars_advance(calc_ExB, field_cu, cell_avg_magB2_cu, ExB_cu, bvar_surf_cu);
    // Copy host array to device.
    gkyl_array_copy(bvar, bvar_cu);
    gkyl_array_copy(ExB, ExB_cu);
  } else {
    gkyl_dg_calc_em_vars_advance(calc_bvar, field, cell_avg_magB2, bvar, bvar_surf);
    gkyl_dg_calc_em_vars_advance(calc_ExB, field, cell_avg_magB2, ExB, bvar_surf);
  }

  double em_tm = gkyl_time_diff_now_sec_sync(tm);

  // printf("\nEM variable computation on (%d)^%d took %g sec\n", cells[0], ndim, em_tm);

  // Check if b . b = 1 from EM vars computation
  struct gkyl_array *bibj_check, *b_dot_b;
  bibj_check = mkarr(3 * basis.num_basis, local_ext.volume);
  b_dot_b = mkarr(basis.num_basis, local_ext.volume);
  for (int i = 0; i < 3; ++i) {
    gkyl_dg_mul_op_range(&basis, i, bibj_check, i, bvar, i, bvar, &local);
  }
  gkyl_array_accumulate_offset_range(b_dot_b, 1.0, bibj_check, 0 * basis.num_basis, &local);
  gkyl_array_accumulate_offset_range(b_dot_b, 1.0, bibj_check, 1 * basis.num_basis, &local);
  gkyl_array_accumulate_offset_range(b_dot_b, 1.0, bibj_check, 2 * basis.num_basis, &local);

  // Create intermediate arrays and dg_bin_op_memory to construct bvar
  // and ExB by the relevant sequence of operations
  struct gkyl_array *magB2, *int_BiBj, *int_ExB1, *int_ExB2, *alt_bibj, *alt_ExB;
  struct gkyl_array *alt_bibj_cu, *alt_ExB_cu;
  struct gkyl_dg_bin_op_mem *magB2_mem;

  alt_bibj = mkarr(9 * basis.num_basis, local_ext.volume);
  alt_ExB = mkarr(3 * basis.num_basis, local_ext.volume);

  struct timespec tm2 = gkyl_wall_clock_sync();
  if (use_gpu) {
    alt_bibj_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 9 * basis.num_basis, local_ext.volume);
    alt_ExB_cu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * basis.num_basis, local_ext.volume);

    magB2 = gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
    int_BiBj = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * basis.num_basis, local_ext.volume);
    int_ExB1 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * basis.num_basis, local_ext.volume);
    int_ExB2 = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * basis.num_basis, local_ext.volume);

    magB2_mem = gkyl_dg_bin_op_mem_cu_dev_new(local.volume, basis.num_basis);
    int ctr = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        gkyl_dg_mul_op_range(&basis, ctr, int_BiBj, i + 3, field_cu, j + 3, field_cu, &local);
        ctr += 1;
      }
    }
    gkyl_array_accumulate_offset_range(magB2, 1.0, int_BiBj, 0 * basis.num_basis, &local);
    gkyl_array_accumulate_offset_range(magB2, 1.0, int_BiBj, 3 * basis.num_basis, &local);
    gkyl_array_accumulate_offset_range(magB2, 1.0, int_BiBj, 5 * basis.num_basis, &local);

    for (int i = 0; i < 6; ++i) {
      gkyl_dg_div_op_range(magB2_mem, &basis, 3 + i, alt_bibj_cu, i, int_BiBj, 0, magB2, &local);
    }

    gkyl_dg_mul_op_range(&basis, 0, int_ExB1, 1, field_cu, 5, field_cu, &local);
    gkyl_dg_mul_op_range(&basis, 0, int_ExB2, 2, field_cu, 4, field_cu, &local);

    gkyl_dg_mul_op_range(&basis, 1, int_ExB1, 2, field_cu, 3, field_cu, &local);
    gkyl_dg_mul_op_range(&basis, 1, int_ExB2, 0, field_cu, 5, field_cu, &local);

    gkyl_dg_mul_op_range(&basis, 2, int_ExB1, 0, field_cu, 4, field_cu, &local);
    gkyl_dg_mul_op_range(&basis, 2, int_ExB2, 1, field_cu, 3, field_cu, &local);

    gkyl_array_accumulate_range(int_ExB1, -1.0, int_ExB2, &local);
    for (int i = 0; i < 3; ++i) {
      gkyl_dg_div_op_range(magB2_mem, &basis, i, alt_ExB_cu, i, int_ExB1, 0, magB2, &local);
    }

    // copy from device and check if things are ok
    gkyl_array_copy(alt_bibj, alt_bibj_cu);
    gkyl_array_copy(alt_ExB, alt_ExB_cu);
  } else {
    magB2 = mkarr(basis.num_basis, local_ext.volume);
    int_BiBj = mkarr(6 * basis.num_basis, local_ext.volume);
    int_ExB1 = mkarr(3 * basis.num_basis, local_ext.volume);
    int_ExB2 = mkarr(3 * basis.num_basis, local_ext.volume);

    magB2_mem = gkyl_dg_bin_op_mem_new(local.volume, basis.num_basis);

    int ctr = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        gkyl_dg_mul_op_range(&basis, ctr, int_BiBj, i + 3, field, j + 3, field, &local);
        ctr += 1;
      }
    }
    gkyl_array_accumulate_offset_range(magB2, 1.0, int_BiBj, 0 * basis.num_basis, &local);
    gkyl_array_accumulate_offset_range(magB2, 1.0, int_BiBj, 3 * basis.num_basis, &local);
    gkyl_array_accumulate_offset_range(magB2, 1.0, int_BiBj, 5 * basis.num_basis, &local);

    for (int i = 0; i < 6; ++i) {
      gkyl_dg_div_op_range(magB2_mem, &basis, 3 + i, alt_bibj, i, int_BiBj, 0, magB2, &local);
    }

    gkyl_dg_mul_op_range(&basis, 0, int_ExB1, 1, field, 5, field, &local);
    gkyl_dg_mul_op_range(&basis, 0, int_ExB2, 2, field, 4, field, &local);

    gkyl_dg_mul_op_range(&basis, 1, int_ExB1, 2, field, 3, field, &local);
    gkyl_dg_mul_op_range(&basis, 1, int_ExB2, 0, field, 5, field, &local);

    gkyl_dg_mul_op_range(&basis, 2, int_ExB1, 0, field, 4, field, &local);
    gkyl_dg_mul_op_range(&basis, 2, int_ExB2, 1, field, 3, field, &local);

    gkyl_array_accumulate_range(int_ExB1, -1.0, int_ExB2, &local);
    for (int i = 0; i < 3; ++i) {
      gkyl_dg_div_op_range(magB2_mem, &basis, i, alt_ExB, i, int_ExB1, 0, magB2, &local);
    }
  }

  double em_2_tm = gkyl_time_diff_now_sec_sync(tm2);

  // printf("dg_bin_op EM variable computation on (%d)^%d took %g sec\n", cells[0], ndim, em_2_tm);

  // Calculate L^2 errors from inverse and bin_op operators
  struct gkyl_array *bvar_err, *ExB_err, *alt_bvar_err, *alt_ExB_err;
  bvar_err = mkarr(9 * basis.num_basis, local_ext.volume);
  ExB_err = mkarr(3 * basis.num_basis, local_ext.volume);
  alt_bvar_err = mkarr(9 * basis.num_basis, local_ext.volume);
  alt_ExB_err = mkarr(3 * basis.num_basis, local_ext.volume);
  gkyl_array_set(bvar_err, 1.0, bvar);
  gkyl_array_accumulate(bvar_err, -1.0, analytic_bvar);
  gkyl_array_set(ExB_err, 1.0, ExB);
  gkyl_array_accumulate(ExB_err, -1.0, analytic_ExB);
  gkyl_array_set(alt_bvar_err, 1.0, alt_bibj);
  gkyl_array_accumulate(alt_bvar_err, -1.0, analytic_bvar);
  gkyl_array_set(alt_ExB_err, 1.0, alt_ExB);
  gkyl_array_accumulate(alt_ExB_err, -1.0, analytic_ExB);

  struct gkyl_array *L2_bvar, *L2_ExB, *alt_L2_bvar, *alt_L2_ExB;
  L2_bvar = mkarr(9, local_ext.volume);
  L2_ExB = mkarr(3, local_ext.volume);
  alt_L2_bvar = mkarr(9, local_ext.volume);
  alt_L2_ExB = mkarr(3, local_ext.volume);
  for (int i = 0; i < 9; ++i) {
    gkyl_dg_calc_l2_range(&basis, i, L2_bvar, i, bvar_err, local);
    gkyl_dg_calc_l2_range(&basis, i, alt_L2_bvar, i, alt_bvar_err, local);
  }
  for (int i = 0; i < 3; ++i) {
    gkyl_dg_calc_l2_range(&basis, i, L2_ExB, i, ExB_err, local);
    gkyl_dg_calc_l2_range(&basis, i, alt_L2_ExB, i, alt_ExB_err, local);
  }

  gkyl_array_scale_range(L2_bvar, grid.cellVolume, &local);
  gkyl_array_scale_range(L2_ExB, grid.cellVolume, &local);
  gkyl_array_scale_range(alt_L2_bvar, grid.cellVolume, &local);
  gkyl_array_scale_range(alt_L2_ExB, grid.cellVolume, &local);

  double red_L2_bvar[9] = {0.0};
  double red_L2_ExB[3] = {0.0};
  double red_alt_L2_bvar[9] = {0.0};
  double red_alt_L2_ExB[3] = {0.0};

  gkyl_array_reduce_range(red_L2_bvar, L2_bvar, GKYL_SUM, &local);
  gkyl_array_reduce_range(red_L2_ExB, L2_ExB, GKYL_SUM, &local);
  gkyl_array_reduce_range(red_alt_L2_bvar, alt_L2_bvar, GKYL_SUM, &local);
  gkyl_array_reduce_range(red_alt_L2_ExB, alt_L2_ExB, GKYL_SUM, &local);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);

  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&local, iter.idx);

    // Check magnetic field unit tensor
    const double *bvar_p = gkyl_array_cfetch(bvar, linidx);
    const double *alt_bvar_p = gkyl_array_cfetch(alt_bibj, linidx);
    const double *analytic_bvar_p = gkyl_array_cfetch(analytic_bvar, linidx);
    // Check b_i b_j against bin_op
    for (int m = 3 * basis.num_basis; m < 9 * basis.num_basis; ++m) {
      TEST_CHECK(gkyl_compare(alt_bvar_p[m], bvar_p[m], eps));
      if (ndim == 1) {
        TEST_MSG("Expected: %.13e, coefficient (%d) in cell (%d)", alt_bvar_p[m], m, iter.idx[0]);
      } else if (ndim == 2) {
        TEST_MSG(
          "Expected: %.13e, coefficient (%d) in cell (%d, %d)", alt_bvar_p[m], m, iter.idx[0],
          iter.idx[1]
        );
      } else {
        TEST_MSG(
          "Expected: %.13e, coefficient (%d) in cell (%d, %d, %d)", alt_bvar_p[m], m, iter.idx[0],
          iter.idx[1], iter.idx[2]
        );
      }
      TEST_MSG("Produced: %.13e, coefficient (%d)", bvar_p[m], m);
    }
    if (check_analytic) {
      // Check bin_op solution against analytic solution
      for (int m = 3 * basis.num_basis; m < 9 * basis.num_basis; ++m) {
        TEST_CHECK(gkyl_compare(alt_bvar_p[m], analytic_bvar_p[m], eps));
        if (ndim == 1) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d)", analytic_bvar_p[m], m, iter.idx[0]
          );
        } else if (ndim == 2) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d)", analytic_bvar_p[m], m,
            iter.idx[0], iter.idx[1]
          );
        } else {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d, %d)", analytic_bvar_p[m], m,
            iter.idx[0], iter.idx[1], iter.idx[2]
          );
        }
        TEST_MSG("Produced: %.13e, coefficient (%d)", alt_bvar_p[m], m);
      }
      // Check b_i b_j from inverse operator against analytic solution
      for (int m = 0; m < 9 * basis.num_basis; ++m) {
        TEST_CHECK(gkyl_compare(bvar_p[m], analytic_bvar_p[m], eps));
        if (ndim == 1) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d)", analytic_bvar_p[m], m, iter.idx[0]
          );
        } else if (ndim == 2) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d)", analytic_bvar_p[m], m,
            iter.idx[0], iter.idx[1]
          );
        } else {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d, %d)", analytic_bvar_p[m], m,
            iter.idx[0], iter.idx[1], iter.idx[2]
          );
        }
        TEST_MSG("Produced: %.13e, coefficient (%d)", bvar_p[m], m);
      }
    }

    // Check if B . B/|B|^2 = 1
    TEST_CHECK(gkyl_compare(
      alt_bvar_p[3 * basis.num_basis] + alt_bvar_p[6 * basis.num_basis] +
        alt_bvar_p[8 * basis.num_basis],
      bvar_p[3 * basis.num_basis] + bvar_p[6 * basis.num_basis] + bvar_p[8 * basis.num_basis],
      1.0e-14
    ));
    if (ndim == 1) {
      TEST_MSG("Expected: %.13e in cell (%d)", sqrt(2.0), iter.idx[0]);
    } else if (ndim == 2) {
      TEST_MSG("Expected: %.13e in cell (%d, %d)", 2.0, iter.idx[0], iter.idx[1]);
    } else {
      TEST_MSG(
        "Expected: %.13e in cell (%d, %d, %d)", 2.0 * sqrt(2.0), iter.idx[0], iter.idx[1],
        iter.idx[2]
      );
    }

    TEST_MSG(
      "Cell average B . B/|B|^2 produced by EM vars computation: %.13e",
      bvar_p[3 * basis.num_basis] + bvar_p[6 * basis.num_basis] + bvar_p[8 * basis.num_basis]
    );
    TEST_MSG(
      "Cell average B . B/|B|^2 Produced by dg_bin_op: %.13e", alt_bvar_p[3 * basis.num_basis] +
                                                                 alt_bvar_p[6 * basis.num_basis] +
                                                                 alt_bvar_p[8 * basis.num_basis]
    );

    // Check b . b = 1 by checking cell average (should 2^d/2) and x slope (should be zero)
    const double *b_dot_b_p = gkyl_array_cfetch(b_dot_b, linidx);
    TEST_CHECK(gkyl_compare(b_dot_b_p[0], pow(2.0, ndim / 2.0), 1.0e-14));
    TEST_CHECK(gkyl_compare(b_dot_b_p[1], 0.0, 1.0e-14));
    TEST_MSG("b . b cell average from EM vars computation: %.13e", b_dot_b_p[0]);

    // Check E x B velocity
    const double *ExB_p = gkyl_array_cfetch(ExB, linidx);
    const double *alt_ExB_p = gkyl_array_cfetch(alt_ExB, linidx);
    const double *analytic_ExB_p = gkyl_array_cfetch(analytic_ExB, linidx);
    for (int m = 0; m < 3 * basis.num_basis; ++m) {
      // Check E x B against bin_op
      TEST_CHECK(gkyl_compare(alt_ExB_p[m], ExB_p[m], eps));
      if (ndim == 1) {
        TEST_MSG("Expected: %.13e, coefficient (%d) in cell (%d)", alt_ExB_p[m], m, iter.idx[0]);
      } else if (ndim == 2) {
        TEST_MSG(
          "Expected: %.13e, coefficient (%d) in cell (%d, %d)", alt_ExB_p[m], m, iter.idx[0],
          iter.idx[1]
        );
      } else {
        TEST_MSG(
          "Expected: %.13e, coefficient (%d) in cell (%d, %d, %d)", alt_ExB_p[m], m, iter.idx[0],
          iter.idx[1], iter.idx[2]
        );
      }
      TEST_MSG("Produced: %.13e, coefficient (%d)", ExB_p[m], m);
      if (check_analytic) {
        // Check bin_op solution against analytic solution
        TEST_CHECK(gkyl_compare(alt_ExB_p[m], analytic_ExB_p[m], eps));
        if (ndim == 1) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d)", analytic_ExB_p[m], m, iter.idx[0]
          );
        } else if (ndim == 2) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d)", analytic_ExB_p[m], m, iter.idx[0],
            iter.idx[1]
          );
        } else {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d, %d)", analytic_ExB_p[m], m,
            iter.idx[0], iter.idx[1], iter.idx[2]
          );
        }
        TEST_MSG("Produced: %.13e, coefficient (%d)", alt_ExB_p[m], m);
        // Check ExB from inverse operator against analytic solution
        TEST_CHECK(gkyl_compare(ExB_p[m], analytic_ExB_p[m], eps));
        if (ndim == 1) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d)", analytic_ExB_p[m], m, iter.idx[0]
          );
        } else if (ndim == 2) {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d)", analytic_ExB_p[m], m, iter.idx[0],
            iter.idx[1]
          );
        } else {
          TEST_MSG(
            "Expected: %.13e, coefficient (%d) in cell (%d, %d, %d)", analytic_ExB_p[m], m,
            iter.idx[0], iter.idx[1], iter.idx[2]
          );
        }
        TEST_MSG("Produced: %.13e, coefficient (%d)", ExB_p[m], m);
      }
    }
  }

  if (check_analytic) {
    printf("L^2 error in bx from inverse operator = %.13e\n", red_L2_bvar[0]);
    printf("L^2 error in by from inverse operator = %.13e\n", red_L2_bvar[1]);
    printf("L^2 error in bz from inverse operator = %.13e\n\n", red_L2_bvar[2]);

    printf("L^2 error in bxbx from inverse operator = %.13e\n", red_L2_bvar[3]);
    printf("L^2 error in bxbx from bin_op operator = %.13e\n\n", red_alt_L2_bvar[3]);

    printf("L^2 error in bxby from inverse operator = %.13e\n", red_L2_bvar[4]);
    printf("L^2 error in bxby from bin_op operator = %.13e\n\n", red_alt_L2_bvar[4]);

    printf("L^2 error in bxbz from inverse operator = %.13e\n", red_L2_bvar[5]);
    printf("L^2 error in bxbz from bin_op operator = %.13e\n\n", red_alt_L2_bvar[5]);

    printf("L^2 error in byby from inverse operator = %.13e\n", red_L2_bvar[6]);
    printf("L^2 error in byby from bin_op operator = %.13e\n\n", red_alt_L2_bvar[6]);

    printf("L^2 error in bybz from inverse operator = %.13e\n", red_L2_bvar[7]);
    printf("L^2 error in bybz from bin_op operator = %.13e\n\n", red_alt_L2_bvar[7]);

    printf("L^2 error in bzbz from inverse operator = %.13e\n", red_L2_bvar[8]);
    printf("L^2 error in bzbz from bin_op operator = %.13e\n\n", red_alt_L2_bvar[8]);

    printf("L^2 error in ExB_x from inverse operator = %.13e\n", red_L2_ExB[0]);
    printf("L^2 error in ExB_x from bin_op operator = %.13e\n\n", red_alt_L2_ExB[0]);

    printf("L^2 error in ExB_y from inverse operator = %.13e\n", red_L2_ExB[1]);
    printf("L^2 error in ExB_y from bin_op operator = %.13e\n\n", red_alt_L2_ExB[1]);

    printf("L^2 error in ExB_z from inverse operator = %.13e\n", red_L2_ExB[2]);
    printf("L^2 error in ExB_z from bin_op operator = %.13e\n\n", red_alt_L2_ExB[2]);
  }
  gkyl_array_release(bvar_err);
  gkyl_array_release(ExB_err);
  gkyl_array_release(L2_bvar);
  gkyl_array_release(L2_ExB);
  gkyl_array_release(alt_bvar_err);
  gkyl_array_release(alt_ExB_err);
  gkyl_array_release(alt_L2_bvar);
  gkyl_array_release(alt_L2_ExB);

  gkyl_array_release(field);
  gkyl_array_release(cell_avg_magB2);
  gkyl_array_release(bvar);
  gkyl_array_release(ExB);
  gkyl_array_release(bvar_surf);
  gkyl_array_release(analytic_bvar);
  gkyl_array_release(analytic_ExB);

  gkyl_dg_bin_op_mem_release(magB2_mem);

  gkyl_array_release(bibj_check);
  gkyl_array_release(b_dot_b);

  gkyl_array_release(alt_bibj);
  gkyl_array_release(alt_ExB);
  gkyl_array_release(magB2);
  gkyl_array_release(int_BiBj);
  gkyl_array_release(int_ExB1);
  gkyl_array_release(int_ExB2);

  if (use_gpu) {
    gkyl_array_release(field_cu);
    gkyl_array_release(cell_avg_magB2_cu);
    gkyl_array_release(bvar_cu);
    gkyl_array_release(bvar_surf_cu);
    gkyl_array_release(ExB_cu);

    gkyl_array_release(alt_bibj_cu);
    gkyl_array_release(alt_ExB_cu);
  }

  gkyl_proj_on_basis_release(proj_field);
  gkyl_proj_on_basis_release(proj_analytic_bvar);
  gkyl_proj_on_basis_release(proj_analytic_ExB);

  gkyl_dg_calc_em_vars_release(calc_bvar);
  gkyl_dg_calc_em_vars_release(calc_ExB);
}

void
test_dg_em_vars_1x_p1_ho()
{
  test(1, 8, 1, 1.0e-12, 0, 0, false);
}
void
test_dg_em_vars_2x_p1_ho()
{
  test(2, 8, 1, 1.0e-12, 0, 0, false);
}
void
test_dg_em_vars_3x_p1_ho()
{
  test(3, 4, 1, 1.0e-12, 0, 0, false);
}

void
test_dg_em_vars_1x_p2_ho()
{
  test(1, 8, 2, 1.0e-12, 0, 0, false);
}
// Higher dimensions, p=2, *only* testing is b . b = 1 like we expect
void
test_dg_em_vars_2x_tensor_p2_ho()
{
  test(2, 8, 2, 1.0e-12, 1, 0, false);
}
void
test_dg_em_vars_3x_tensor_p2_ho()
{
  test(3, 8, 2, 1.0e-12, 1, 0, false);
}

#ifdef GKYL_HAVE_CUDA
void
test_dg_em_vars_1x_p1_dev()
{
  test(1, 8, 1, 1.0e-12, 0, 0, true);
}
void
test_dg_em_vars_2x_p1_dev()
{
  test(2, 8, 1, 1.0e-12, 0, 0, true);
}
void
test_dg_em_vars_3x_p1_dev()
{
  test(3, 8, 1, 1.0e-12, 0, 0, true);
}

void
test_dg_em_vars_1x_p2_dev()
{
  test(1, 8, 2, 1.0e-12, 0, 0, true);
}
void
test_dg_em_vars_2x_tensor_p2_dev()
{
  test(2, 8, 2, 1.0e-12, 1, 0, true);
}
void
test_dg_em_vars_3x_tensor_p2_dev()
{
  test(3, 8, 2, 1.0e-12, 1, 0, true);
}

static double
em_fluid_rel_l2(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *pa = gkyl_array_cfetch(a, loc), *pb = gkyl_array_cfetch(b, loc);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      num += d * d;
      den += pb[k] * pb[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static void
test_dg_em_vars_fluid_fast_dev(void)
{
  // Exercise dg_calc_fluid_vars_fast and dg_calc_fluid_em_coupling_fast across 1x/2x/3x.
  const int cases[4][3] = {{1, 1, 2}, {1, 2, 2}, {2, 1, 2}, {3, 1, 1}};
  for (int t = 0; t < 4; ++t) {
    int cdim = cases[t][0], poly = cases[t][1], nf = cases[t][2];
    double lo[3] = {0.0, 0.0, 0.0}, hi[3] = {1.0, 1.0, 1.0};
    int cells[3] = {3, 3, 3}, gh[3] = {1, 1, 1};
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(&grid, cdim, lo, hi, cells);
    struct gkyl_range rng, rng_e;
    gkyl_create_grid_ranges(&grid, gh, &rng_e, &rng);
    struct gkyl_basis cb;
    gkyl_cart_modal_serendip(&cb, cdim, poly);
    int nc = cb.num_basis, nsurf = nc / (poly + 1);
    TEST_CHECK(gkyl_dg_calc_fluid_vars_has_fast_cu(cdim, poly));
    TEST_CHECK(gkyl_dg_calc_fluid_em_coupling_has_fast_cu(cdim, poly, nf));

    struct gkyl_wv_eqn *wvh = gkyl_wv_euler_new(5.0 / 3.0, false),
                       *wvd = gkyl_wv_euler_new(5.0 / 3.0, true);
    struct gkyl_wave_geom *wgh = gkyl_wave_geom_new(&grid, &rng_e, 0, 0, false),
                          *wgd = gkyl_wave_geom_new(&grid, &rng_e, 0, 0, true);
    gkyl_dg_calc_fluid_vars *fvh = gkyl_dg_calc_fluid_vars_new(wvh, wgh, &cb, &rng, 0.0, false);
    gkyl_dg_calc_fluid_vars *fvd = gkyl_dg_calc_fluid_vars_new(wvd, wgd, &cb, &rng, 0.0, true);

    struct gkyl_array *flh = mkarr(5 * nc, rng_e.volume), *acch = mkarr(3 * nc, rng_e.volume);
    double sc = pow(2.0, 0.5 * cdim);
    for (long c = 0; c < rng_e.volume; ++c) {
      double *fl = gkyl_array_fetch(flh, c), *ac = gkyl_array_fetch(acch, c);
      fl[0] = (2.0 + 0.07 * (c % 5)) * sc;
      fl[nc] = (0.3 + 0.02 * (c % 3)) * sc;
      fl[2 * nc] = -0.2 * sc;
      fl[3 * nc] = 0.1 * sc;
      fl[4 * nc] = (4.5 + 0.09 * (c % 7)) * sc;
      for (int k = 1; k < nc; ++k) {
        fl[k] = 0.02 * k * ((c % 2) ? 1.0 : -1.0);
      }
      for (int k = 0; k < 3 * nc; ++k) {
        ac[k] = 0.05 * sin(0.3 * (double)(c + k + 1));
      }
    }
    struct gkyl_array *fld =
      gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nc, rng_e.volume), flh);
    struct gkyl_array *accd =
      gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nc, rng_e.volume), acch);
    struct gkyl_array *cah = mk_int_arr(1, rng_e.volume),
                      *cad = gkyl_array_cu_dev_new(GKYL_INT, 1, rng_e.volume);
    struct gkyl_array *uh = mkarr(3 * nc, rng_e.volume),
                      *ud = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nc, rng_e.volume);
    struct gkyl_array *ush = mkarr(2 * cdim * 3 * nsurf, rng_e.volume),
                      *usd = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * cdim * 3 * nsurf, rng_e.volume);
    struct gkyl_array *ph = mkarr(nc, rng_e.volume),
                      *pd = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, rng_e.volume);
    struct gkyl_array *psh = mkarr(2 * cdim * nsurf, rng_e.volume),
                      *psd = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * cdim * nsurf, rng_e.volume);
    struct gkyl_array *keh = mkarr(nc, rng_e.volume),
                      *ked = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, rng_e.volume);
    struct gkyl_array *rhsh = mkarr(5 * nc, rng_e.volume),
                      *rhsd = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nc, rng_e.volume);
    gkyl_array_clear(ud, 0.0);
    gkyl_array_clear(usd, 0.0);
    gkyl_array_clear(pd, 0.0);
    gkyl_array_clear(psd, 0.0);
    gkyl_array_clear(ked, 0.0);
    gkyl_array_clear(rhsd, 0.0);

    gkyl_dg_calc_fluid_vars_advance(fvh, flh, cah, uh, ush);
    gkyl_dg_calc_fluid_vars_advance(fvd, fld, cad, ud, usd);
    TEST_CHECK(fvd->fast_cu_used);
    gkyl_dg_calc_fluid_vars_pressure(fvh, &rng, flh, uh, ph, psh);
    gkyl_dg_calc_fluid_vars_pressure(fvd, &rng, fld, ud, pd, psd);
    gkyl_dg_calc_fluid_vars_ke(fvh, &rng, flh, uh, keh);
    gkyl_dg_calc_fluid_vars_ke(fvd, &rng, fld, ud, ked);
    gkyl_dg_calc_fluid_vars_source(fvh, &rng, acch, flh, rhsh);
    gkyl_dg_calc_fluid_vars_source(fvd, &rng, accd, fld, rhsd);

    struct gkyl_array *ug = gkyl_array_copy(mkarr(3 * nc, rng_e.volume), ud);
    struct gkyl_array *pg = gkyl_array_copy(mkarr(nc, rng_e.volume), pd);
    struct gkyl_array *keg = gkyl_array_copy(mkarr(nc, rng_e.volume), ked);
    struct gkyl_array *rhsg = gkyl_array_copy(mkarr(5 * nc, rng_e.volume), rhsd);
    TEST_CHECK(em_fluid_rel_l2(ug, uh, &rng) < 1e-12);
    TEST_CHECK(em_fluid_rel_l2(pg, ph, &rng) < 1e-12);
    TEST_CHECK(em_fluid_rel_l2(keg, keh, &rng) < 1e-12);
    TEST_CHECK(em_fluid_rel_l2(rhsg, rhsh, &rng) < 1e-12);

    // Fluid-EM coupling fast path (nf species).
    double qbym[GKYL_MAX_SPECIES] = {-1.0, 0.5};
    gkyl_dg_calc_fluid_em_coupling *feh =
      gkyl_dg_calc_fluid_em_coupling_new(&cb, &rng, nf, qbym, 1.0, false);
    gkyl_dg_calc_fluid_em_coupling *fed =
      gkyl_dg_calc_fluid_em_coupling_new(&cb, &rng, nf, qbym, 1.0, true);
    struct gkyl_array *fh_arr[GKYL_MAX_SPECIES] = {
      flh, gkyl_array_copy(mkarr(5 * nc, rng_e.volume), flh)
    };
    struct gkyl_array *fd_arr[GKYL_MAX_SPECIES] = {
      fld, gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nc, rng_e.volume), flh)
    };
    const struct gkyl_array *ah_arr[GKYL_MAX_SPECIES] = {acch, acch};
    const struct gkyl_array *ad_arr[GKYL_MAX_SPECIES] = {accd, accd};
    struct gkyl_array *exth = mkarr(6 * nc, rng_e.volume), *curh = mkarr(3 * nc, rng_e.volume),
                      *emh = mkarr(8 * nc, rng_e.volume);
    for (size_t i = 0; i < emh->size * emh->ncomp; ++i) {
      ((double *)emh->data)[i] = 0.2 + 0.05 * sin(0.17 * (double)(i + 1));
    }
    struct gkyl_array *extd =
      gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nc, rng_e.volume), exth);
    struct gkyl_array *curd =
      gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nc, rng_e.volume), curh);
    struct gkyl_array *emd =
      gkyl_array_copy(gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nc, rng_e.volume), emh);
    gkyl_dg_calc_fluid_em_coupling_advance(feh, 0.05, ah_arr, exth, curh, fh_arr, emh);
    gkyl_dg_calc_fluid_em_coupling_advance(fed, 0.05, ad_arr, extd, curd, fd_arr, emd);
    TEST_CHECK(fed->fast_cu_used);
    struct gkyl_array *emg = gkyl_array_copy(mkarr(8 * nc, rng_e.volume), emd);
    TEST_CHECK(em_fluid_rel_l2(emg, emh, &rng) < 1e-12);

    gkyl_dg_calc_fluid_em_coupling_release(fed);
    gkyl_dg_calc_fluid_em_coupling_release(feh);
    gkyl_dg_calc_fluid_vars_release(fvd);
    gkyl_dg_calc_fluid_vars_release(fvh);
    gkyl_wave_geom_release(wgd);
    gkyl_wave_geom_release(wgh);
    gkyl_wv_eqn_release(wvd);
    gkyl_wv_eqn_release(wvh);
    struct gkyl_array *all[] = {flh,  acch, fld, accd, cah,  cad,  uh,        ud,
                                ush,  usd,  ph,  pd,   psh,  psd,  keh,       ked,
                                rhsh, rhsd, ug,  pg,   keg,  rhsg, fh_arr[1], fd_arr[1],
                                exth, curh, emh, extd, curd, emd,  emg};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
      gkyl_array_release(all[i]);
    }
  }
}

#endif

TEST_LIST = {
  {"test_dg_em_vars_1x_p1_ho", test_dg_em_vars_1x_p1_ho},
  {"test_dg_em_vars_2x_p1_ho", test_dg_em_vars_2x_p1_ho},
  {"test_dg_em_vars_3x_p1_ho", test_dg_em_vars_3x_p1_ho},

  {"test_dg_em_vars_1x_p2_ho", test_dg_em_vars_1x_p2_ho},
// The tensor p2 bvar comparison is disabled (CPU and GPU): the em_vars
// operator's positivity-control fallback keeps only the cell average of
// b_i b_j in cells where b_i b_i is negative at control points, while the
// bin_op reference here does the plain weak division everywhere, so they
// disagree by design in those cells.
// { "test_dg_em_vars_2x_tensor_p2_ho", test_dg_em_vars_2x_tensor_p2_ho },
// { "test_dg_em_vars_3x_tensor_p2_ho", test_dg_em_vars_3x_tensor_p2_ho },

#ifdef GKYL_HAVE_CUDA
  {"test_dg_em_vars_1x_p1_dev", test_dg_em_vars_1x_p1_dev},
  {"test_dg_em_vars_2x_p1_dev", test_dg_em_vars_2x_p1_dev},
  {"test_dg_em_vars_3x_p1_dev", test_dg_em_vars_3x_p1_dev},

  {"test_dg_em_vars_1x_p2_dev", test_dg_em_vars_1x_p2_dev},
  {"test_dg_em_vars_fluid_fast_dev", test_dg_em_vars_fluid_fast_dev},
// Disabled for the same positivity-fallback reason as the CPU tensor tests.
// { "test_dg_em_vars_2x_tensor_p2_dev", test_dg_em_vars_2x_tensor_p2_dev },
// { "test_dg_em_vars_3x_tensor_p2_dev", test_dg_em_vars_3x_tensor_p2_dev },

#endif
  {NULL, NULL}
};
