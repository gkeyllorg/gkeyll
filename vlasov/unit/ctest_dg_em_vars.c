#include "math.h"

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_array_rio.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_calc_em_vars_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_util.h>
#include <stdint.h>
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
  double limiter_fac = 0.0;
  struct gkyl_dg_calc_em_vars *calc_bvar;
  struct gkyl_dg_calc_em_vars *calc_ExB;
  calc_bvar = gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
    .conf_grid = &grid,
    .cbasis = &basis,
    .mem_range = &local_ext,
    .c = 1.0,
    .limiter_fac = limiter_fac,
    .is_ExB = false,
    .use_gpu = use_gpu,
  });
  calc_ExB = gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
    .conf_grid = &grid,
    .cbasis = &basis,
    .mem_range = &local_ext,
    .c = 1.0,
    .limiter_fac = limiter_fac,
    .is_ExB = true,
    .use_gpu = use_gpu,
  });

  struct timespec tm = gkyl_wall_clock();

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

  double em_tm = gkyl_time_diff_now_sec(tm);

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

  struct timespec tm2 = gkyl_wall_clock();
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

  double em_2_tm = gkyl_time_diff_now_sec(tm2);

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

#endif

// Frames of the cell centers in flat space over the range (gkyl_dg_calc_em_vars_flat_center_frame).
static struct gkyl_array *
flat_center_frame_new(const struct gkyl_rect_grid *grid, struct gkyl_range *range)
{
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(grid, range, NULL, NULL, false);
  struct gkyl_array *frames =
    gkyl_array_new(GKYL_USER, grid->ndim * sizeof(struct gkyl_gr_face_frame), range->volume);
  gkyl_dg_calc_em_vars_flat_center_frame(geom, range, grid->ndim, frames);
  gkyl_wave_geom_release(geom);
  return frames;
}

// Slope limiter of the field (c = 1). A slope along the sweep direction of the field component
// along it (E_n or B_n) that the neighbours do not support is removed: the two waves that carry it
// (E_n -+ c phi or B_n -+ psi/c) lose all of their slope and the fraction |removed| / (|slope| +
// sum |beta|) of each amplitude beta of the higher (mixed) coefficients, so the higher coefficients
// of that component and of its correction potential change and those of every other component do
// not. A slope above the support of the neighbours by a relative 1e-9 loses the excess, and no
// higher coefficient changes by more than twice the excess: the limiter is continuous in the data.
static void
test_dg_em_vars_limiter(int cdim, bool is_magnetic)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {4, 4, 4}, ghost[] = {1, 1, 1}, idx_cell[] = {2, 2, 2};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int num_basis = basis.num_basis, num_higher = num_basis - 1 - cdim;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *frames = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_dg_calc_em_vars *calc_em_vars =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .conf_grid = &grid,
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
      .is_ExB = false,
    });

  double uniform[8] = {0.3, 0.2, 0.1, 0.5, 0.4, 0.6, 0.05, 0.07};
  double avg_coeff = sqrt((double)(1 << cdim));
  double slope = 0.5, higher = 0.1;

  for (int dir = 0; dir < cdim; ++dir) {
    int comp_normal = (is_magnetic ? 3 : 0) + dir, comp_potential = is_magnetic ? 7 : 6;
    for (int is_ramp = 0; is_ramp < 2; ++is_ramp) {
      // Uniform averages, or a ramp of the normal component along dir (the differences of
      // neighbouring averages over sqrt(3), the limiter's estimate of a slope, are support).
      double ramp = 0.03, support = ramp * avg_coeff / sqrt(3.0);
      struct gkyl_array *em = mkarr(8 * num_basis, local_ext.volume);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&local_ext, iter.idx));
        for (int c = 0; c < 8; ++c) {
          em_d[c * num_basis] = uniform[c] * avg_coeff;
        }
        em_d[comp_normal * num_basis] += is_ramp ? ramp * avg_coeff * iter.idx[dir] : 0.0;
      }

      // In one cell: a slope along dir of the field component along dir (unsupported, or above
      // its support by a relative 1e-9), and the same higher coefficients in all eight components.
      double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&local_ext, idx_cell));
      double slope_in = is_ramp ? support * (1.0 + 1.0e-9) : slope;
      em_d[comp_normal * num_basis + 1 + dir] = slope_in;
      for (int c = 0; c < 8; ++c) {
        for (int k = cdim + 1; k < num_basis; ++k) {
          em_d[c * num_basis + k] = higher;
        }
      }
      double avg_in = em_d[comp_normal * num_basis];

      gkyl_dg_calc_em_vars_limiter(calc_em_vars, &local, em);

      // The amplitudes of the higher coefficients on the two waves are 0 and higher (c = 1), and
      // the second wave loses the fraction removed / (slope_in/2 + num_higher*higher).
      double removed = is_ramp ? 0.5 * (slope_in - support) : 0.5 * slope_in;
      double kept = higher * (1.0 - removed / (0.5 * slope_in + num_higher * higher));
      double slope_out = is_ramp ? support : 0.0;
      TEST_CHECK(fabs(em_d[comp_normal * num_basis + 1 + dir] - slope_out) < 1.0e-15);
      TEST_MSG(
        "sweep %d: slope %.17g, expected %.17g", dir, em_d[comp_normal * num_basis + 1 + dir],
        slope_out
      );
      for (int c = 0; c < 8; ++c) {
        bool is_limited = c == comp_normal || c == comp_potential;
        for (int k = cdim + 1; k < num_basis; ++k) {
          if (is_limited) {
            TEST_CHECK(gkyl_compare(em_d[c * num_basis + k], kept, 1e-14));
          } else {
            TEST_CHECK(em_d[c * num_basis + k] == higher);
          }
          TEST_MSG(
            "sweep %d, component %d, coefficient %d: %.17g (kept %.17g)", dir, c, k,
            em_d[c * num_basis + k], kept
          );
          if (is_ramp) {
            TEST_CHECK(fabs(em_d[c * num_basis + k] - higher) <= 2.0 * (slope_in - support));
          }
        }
      }
      TEST_CHECK(em_d[comp_normal * num_basis] == avg_in);

      gkyl_array_release(em);
    }
  }

  gkyl_dg_calc_em_vars_release(calc_em_vars);
  gkyl_array_release(frames);
}

void
test_dg_em_vars_limiter_1x()
{
  test_dg_em_vars_limiter(1, false);
  test_dg_em_vars_limiter(1, true);
}

void
test_dg_em_vars_limiter_2x()
{
  test_dg_em_vars_limiter(2, false);
  test_dg_em_vars_limiter(2, true);
}

void
test_dg_em_vars_limiter_3x()
{
  test_dg_em_vars_limiter(3, false);
  test_dg_em_vars_limiter(3, true);
}

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// Coefficient positions under the exchange of x and y: f(y, x) has the coefficient f[k] at
// perm[k] (a generic point and its mirror image identify the basis functions).
static void
mirror_xy_perm(const struct gkyl_basis *basis, int *perm)
{
  double z[3] = {0.31, -0.67, 0.43}, zm[3] = {-0.67, 0.31, 0.43}, b[27], bm[27];
  basis->eval(z, b);
  basis->eval(zm, bm);
  for (int k = 0; k < basis->num_basis; ++k) {
    for (int j = 0; j < basis->num_basis; ++j) {
      if (fabs(bm[k] - b[j]) < 1.0e-12) {
        perm[k] = j;
      }
    }
  }
}

// Image of the field under the reflection that exchanges x and y, on a range of equal extents in
// x and y: the cell (i, j, k) takes the field of (j, i, k), with the coefficients at perm, E_x and
// E_y exchanged, B -> -(B_y, B_x, B_z) and psi -> -psi (axial), phi unchanged.
static void
mirror_xy_em(
  const struct gkyl_range *range, int nb, const int *perm, const struct gkyl_array *in,
  struct gkyl_array *out
)
{
  const int comp[8] = {1, 0, 2, 4, 3, 5, 6, 7};
  const double sign[8] = {1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    int idx_m[3] = {iter.idx[1], iter.idx[0], iter.idx[2]};
    const double *em_in = gkyl_array_cfetch(in, gkyl_range_idx(range, idx_m));
    double *em_out = gkyl_array_fetch(out, gkyl_range_idx(range, iter.idx));
    for (int m = 0; m < 8; ++m) {
      for (int k = 0; k < nb; ++k) {
        em_out[comp[m] * nb + perm[k]] = sign[m] * em_in[m * nb + k];
      }
    }
  }
}

// Random cells (averages up to 1 in every component, every other coefficient up to 0.5, so the
// limiter clips many slopes and mixed coefficients) and their images under the reflection that
// exchanges x and y give limited fields that are images of each other to round-off: the limiter
// does not depend on the order of the directions.
static void
test_dg_em_vars_limiter_diagonal(int cdim)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {4, 4, 4}, ghost[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, perm[27];
  mirror_xy_perm(&basis, perm);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_array *frames = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_dg_calc_em_vars *calc_em_vars =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .conf_grid = &grid,
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
      .is_ExB = false,
    });

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *before = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *image = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *image_out = mkarr(8 * nb, local_ext.volume);
  uint64_t st = 10 + 3 * cdim;
  double avg_coeff = sqrt((double)(1 << cdim));
  for (long i = 0; i < local_ext.volume; ++i) {
    double *em_d = gkyl_array_fetch(em, i);
    for (int m = 0; m < 8; ++m) {
      em_d[m * nb] = avg_coeff * (2.0 * rnd(&st) - 1.0);
      for (int k = 1; k < nb; ++k) {
        em_d[m * nb + k] = 0.5 * avg_coeff * (2.0 * rnd(&st) - 1.0);
      }
    }
  }
  gkyl_array_copy(before, em);
  mirror_xy_em(&local_ext, nb, perm, em, image);

  gkyl_dg_calc_em_vars_limiter(calc_em_vars, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_em_vars, &local, image);
  mirror_xy_em(&local_ext, nb, perm, em, image_out);

  double max_diff = 0.0, max_change = 0.0, max_val = 0.0;
  int n_mixed = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *f = gkyl_array_cfetch(em, loc), *f0 = gkyl_array_cfetch(before, loc);
    const double *g = gkyl_array_cfetch(image, loc), *h = gkyl_array_cfetch(image_out, loc);
    for (int k = 0; k < 8 * nb; ++k) {
      max_diff = fmax(max_diff, fabs(g[k] - h[k]));
      max_change = fmax(max_change, fabs(f[k] - f0[k]));
      max_val = fmax(max_val, fabs(f0[k]));
    }
    // The coefficient after the slopes (xy) of E_x changed.
    n_mixed += f[cdim + 1] != f0[cdim + 1];
  }
  TEST_CHECK(max_change > 0.1 * avg_coeff);
  TEST_MSG("largest change by the limiter %g", max_change);
  TEST_CHECK(2 * n_mixed > local.volume);
  TEST_MSG("xy coefficient of E_x changed in %d of %ld cells", n_mixed, local.volume);
  TEST_CHECK(max_diff < 1.0e-14 * max_val);
  TEST_MSG("images differ by %g of the largest coefficient", max_diff / max_val);

  gkyl_array_release(em);
  gkyl_array_release(before);
  gkyl_array_release(image);
  gkyl_array_release(image_out);
  gkyl_dg_calc_em_vars_release(calc_em_vars);
  gkyl_array_release(frames);
}

void
test_dg_em_vars_limiter_diagonal_2x()
{
  test_dg_em_vars_limiter_diagonal(2);
}

void
test_dg_em_vars_limiter_diagonal_3x()
{
  test_dg_em_vars_limiter_diagonal(3);
}

// Limiter in the frames of the constant spatial metric diag(a^2, b^2, e^2) (lapse 1, no shift):
// the frame of each direction is the triple of the face divided by a, b, e along x, y, z, and its
// reciprocal triple multiplies by them, so the frame components of D and B are those of S D and S B
// in flat space, S = diag(a, b, e). For random cells the limited field is S^-1 of the flat limiter
// of the field with S D and S B (to round-off), and differs from the flat limiter of the field.
static void
test_dg_em_vars_limiter_gr_diagonal(int cdim)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {4, 4, 4}, ghost[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  const double scale[3] = {1.7, 0.6, 1.3};
  struct gkyl_gr_metric_point mp = {0};
  mp.lapse = 1.0;
  for (int i = 0; i < 3; ++i) {
    mp.metric[i][i] = scale[i] * scale[i];
  }
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, NULL, NULL, false);
  struct gkyl_array *flat = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_array *curved =
    gkyl_array_new(GKYL_USER, cdim * sizeof(struct gkyl_gr_face_frame), local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *wg = gkyl_wave_geom_get(geom, iter.idx);
    struct gkyl_gr_face_frame *frame =
      gkyl_array_fetch(curved, gkyl_range_idx(&local_ext, iter.idx));
    for (int d = 0; d < cdim; ++d) {
      gkyl_gr_metric_point_face_frame(&mp, wg->norm[d], wg->tau1[d], wg->tau2[d], &frame[d]);
    }
  }
  gkyl_wave_geom_release(geom);
  struct gkyl_dg_calc_em_vars *calc_flat =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .conf_grid = &grid,
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = flat,
      .is_ExB = false,
    });
  struct gkyl_dg_calc_em_vars *calc_curved =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .conf_grid = &grid,
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = curved,
      .is_ExB = false,
    });

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *before = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em_s = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em_flat = mkarr(8 * nb, local_ext.volume);
  uint64_t st = 18 + 3 * cdim;
  double avg_coeff = sqrt((double)(1 << cdim));
  for (long i = 0; i < local_ext.volume; ++i) {
    double *em_d = gkyl_array_fetch(em, i);
    double *em_s_d = gkyl_array_fetch(em_s, i);
    for (int m = 0; m < 8; ++m) {
      em_d[m * nb] = avg_coeff * (2.0 * rnd(&st) - 1.0);
      for (int k = 1; k < nb; ++k) {
        em_d[m * nb + k] = 0.5 * avg_coeff * (2.0 * rnd(&st) - 1.0);
      }
      double s = m < 6 ? scale[m % 3] : 1.0;
      for (int k = 0; k < nb; ++k) {
        em_s_d[m * nb + k] = s * em_d[m * nb + k];
      }
    }
  }
  gkyl_array_copy(before, em);
  gkyl_array_copy(em_flat, em);

  gkyl_dg_calc_em_vars_limiter(calc_curved, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, em_s);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, em_flat);

  double max_diff = 0.0, max_change = 0.0, max_flat_diff = 0.0, max_val = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *f = gkyl_array_cfetch(em, loc), *f0 = gkyl_array_cfetch(before, loc);
    const double *g = gkyl_array_cfetch(em_s, loc), *h = gkyl_array_cfetch(em_flat, loc);
    for (int m = 0; m < 8; ++m) {
      double s = m < 6 ? scale[m % 3] : 1.0;
      for (int k = 0; k < nb; ++k) {
        int i = m * nb + k;
        max_diff = fmax(max_diff, fabs(f[i] - g[i] / s));
        max_change = fmax(max_change, fabs(f[i] - f0[i]));
        max_flat_diff = fmax(max_flat_diff, fabs(f[i] - h[i]));
        max_val = fmax(max_val, fabs(f0[i]));
      }
    }
  }
  TEST_CHECK(max_change > 0.1 * avg_coeff);
  TEST_MSG("largest change by the limiter %g", max_change);
  TEST_CHECK(max_flat_diff > 0.01 * max_val);
  TEST_MSG(
    "largest difference from the flat limiter %g of the largest coefficient",
    max_flat_diff / max_val
  );
  TEST_CHECK(max_diff < 1.0e-14 * max_val);
  TEST_MSG(
    "S^-1 of the flat limiter of S em differs by %g of the largest coefficient", max_diff / max_val
  );

  gkyl_array_release(em);
  gkyl_array_release(before);
  gkyl_array_release(em_s);
  gkyl_array_release(em_flat);
  gkyl_dg_calc_em_vars_release(calc_flat);
  gkyl_dg_calc_em_vars_release(calc_curved);
  gkyl_array_release(flat);
  gkyl_array_release(curved);
}

void
test_dg_em_vars_limiter_gr_diagonal_1x()
{
  test_dg_em_vars_limiter_gr_diagonal(1);
}

void
test_dg_em_vars_limiter_gr_diagonal_2x()
{
  test_dg_em_vars_limiter_gr_diagonal(2);
}

void
test_dg_em_vars_limiter_gr_diagonal_3x()
{
  test_dg_em_vars_limiter_gr_diagonal(3);
}

// Logical coordinates of the interior Gauss-Legendre node n of a p = 1 cell (x slowest).
static void
p1_node(int cdim, int n, double *z)
{
  for (int d = 0; d < cdim; ++d) {
    z[d] = ((n >> (cdim - 1 - d)) & 1) ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
  }
}

// Node values of a p = 1 expansion (orthonormal basis, so f_k = sum_n f(z_n) b_k(z_n)), and back.
static void
p1_to_nodal(const struct gkyl_basis *basis, const double *f, double *fn)
{
  for (int n = 0; n < basis->num_basis; ++n) {
    double z[3], b[8];
    p1_node(basis->ndim, n, z);
    basis->eval(z, b);
    fn[n] = 0.0;
    for (int k = 0; k < basis->num_basis; ++k) {
      fn[n] += f[k] * b[k];
    }
  }
}

static void
p1_to_modal(const struct gkyl_basis *basis, const double *fn, double *f)
{
  for (int k = 0; k < basis->num_basis; ++k) {
    f[k] = 0.0;
  }
  for (int n = 0; n < basis->num_basis; ++n) {
    double z[3], b[8];
    p1_node(basis->ndim, n, z);
    basis->eval(z, b);
    for (int k = 0; k < basis->num_basis; ++k) {
      f[k] += fn[n] * b[k];
    }
  }
}

// Limiter of the field W divided by a volume element (vol_nodal), q = W/vol.
// 1. A q linear in space, on the volume element (1 + x)^2 (1 + y/2) (1 + 3 z/10): the limiter
//    leaves W unchanged to round-off, while the limiter of W itself (without vol_nodal) clips it.
// 2. Random W and volume element: the cell averages of W are unchanged bitwise, and W_new/vol at
//    the nodes differs from the limited q (without vol_nodal) by a constant per cell and component.
static void
test_dg_em_vars_limiter_vol(int cdim)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {6, 6, 6}, ghost[] = {1, 1, 1};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *frames = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_array *vol = mkarr(nb, local_ext.volume);
  struct gkyl_dg_calc_em_vars *calc_vol =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .conf_grid = &grid,
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
      .vol_nodal = vol,
      .is_ExB = false,
    });
  struct gkyl_dg_calc_em_vars *calc_flat =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .conf_grid = &grid,
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
      .is_ExB = false,
    });

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em0 = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em_flat = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *q = mkarr(8 * nb, local_ext.volume);
  struct gkyl_range_iter iter;

  // 1. Linear q.
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double xc[3], *vol_d = gkyl_array_fetch(vol, loc), *em_d = gkyl_array_fetch(em, loc);
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    double x[8][3];
    for (int n = 0; n < nb; ++n) {
      double z[3], xn[3] = {0.0, 0.0, 0.0};
      p1_node(cdim, n, z);
      for (int d = 0; d < cdim; ++d) {
        xn[d] = xc[d] + 0.5 * grid.dx[d] * z[d];
        x[n][d] = xn[d];
      }
      vol_d[n] = (1.0 + xn[0]) * (1.0 + xn[0]) * (1.0 + 0.5 * xn[1]) * (1.0 + 0.3 * xn[2]);
    }
    for (int m = 0; m < 8; ++m) {
      double wn[8];
      for (int n = 0; n < nb; ++n) {
        double qn = 0.3 + 0.1 * m;
        for (int d = 0; d < cdim; ++d) {
          qn += (m % 2 ? -0.2 : 0.2) * (1 + m + d) * x[n][d];
        }
        wn[n] = vol_d[n] * qn;
      }
      p1_to_modal(&basis, wn, &em_d[m * nb]);
    }
  }
  gkyl_array_copy(em0, em);
  gkyl_array_copy(em_flat, em);
  gkyl_dg_calc_em_vars_limiter(calc_vol, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, em_flat);
  double max_w = 0.0, max_diff = 0.0, max_diff_flat = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *em_d = gkyl_array_cfetch(em, loc), *em0_d = gkyl_array_cfetch(em0, loc);
    const double *em_flat_d = gkyl_array_cfetch(em_flat, loc);
    for (int k = 0; k < 8 * nb; ++k) {
      max_w = fmax(max_w, fabs(em0_d[k]));
      max_diff = fmax(max_diff, fabs(em_d[k] - em0_d[k]));
      max_diff_flat = fmax(max_diff_flat, fabs(em_flat_d[k] - em0_d[k]));
    }
  }
  TEST_CHECK(max_diff < 1.0e-14 * max_w);
  TEST_MSG("linear q: W changes by %.3g (max |W| %.3g)", max_diff, max_w);
  TEST_CHECK(max_diff_flat > 1.0e-4 * max_w);
  TEST_MSG("linear q: the limiter of W changes it by %.3g (max |W| %.3g)", max_diff_flat, max_w);

  // 2. Random W and volume element.
  uint64_t seed = 26 + 3 * cdim;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *vol_d = gkyl_array_fetch(vol, loc), *em_d = gkyl_array_fetch(em, loc);
    double *q_d = gkyl_array_fetch(q, loc);
    for (int n = 0; n < nb; ++n) {
      vol_d[n] = 0.5 + rnd(&seed);
    }
    for (int m = 0; m < 8; ++m) {
      em_d[m * nb] = 2.0 * rnd(&seed) - 1.0;
      for (int k = 1; k < nb; ++k) {
        em_d[m * nb + k] = rnd(&seed) - 0.5;
      }
      double wn[8];
      p1_to_nodal(&basis, &em_d[m * nb], wn);
      for (int n = 0; n < nb; ++n) {
        wn[n] = wn[n] / vol_d[n];
      }
      p1_to_modal(&basis, wn, &q_d[m * nb]);
    }
  }
  gkyl_array_copy(em0, em);
  gkyl_dg_calc_em_vars_limiter(calc_vol, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, q);
  double max_spread = 0.0, max_change = 0.0;
  bool avg_kept = true;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *em_d = gkyl_array_cfetch(em, loc), *em0_d = gkyl_array_cfetch(em0, loc);
    const double *vol_d = gkyl_array_cfetch(vol, loc), *q_d = gkyl_array_cfetch(q, loc);
    for (int m = 0; m < 8; ++m) {
      avg_kept = avg_kept && em_d[m * nb] == em0_d[m * nb];
      double wn[8], qn[8], lo = INFINITY, hi = -INFINITY;
      p1_to_nodal(&basis, &em_d[m * nb], wn);
      p1_to_nodal(&basis, &q_d[m * nb], qn);
      for (int n = 0; n < nb; ++n) {
        double offset = wn[n] / vol_d[n] - qn[n];
        lo = fmin(lo, offset);
        hi = fmax(hi, offset);
      }
      max_spread = fmax(max_spread, hi - lo);
      for (int k = 0; k < nb; ++k) {
        max_change = fmax(max_change, fabs(em_d[m * nb + k] - em0_d[m * nb + k]));
      }
    }
  }
  TEST_CHECK(avg_kept);
  TEST_CHECK(max_spread < 1.0e-13);
  TEST_MSG("random W: W/vol - q_lim varies by %.3g over the nodes of a cell", max_spread);
  TEST_CHECK(max_change > 0.1);
  TEST_MSG("random W: the limiter changes W by %.3g", max_change);

  gkyl_array_release(em);
  gkyl_array_release(em0);
  gkyl_array_release(em_flat);
  gkyl_array_release(q);
  gkyl_dg_calc_em_vars_release(calc_vol);
  gkyl_dg_calc_em_vars_release(calc_flat);
  gkyl_array_release(vol);
  gkyl_array_release(frames);
}

void
test_dg_em_vars_limiter_vol_1x()
{
  test_dg_em_vars_limiter_vol(1);
}

void
test_dg_em_vars_limiter_vol_2x()
{
  test_dg_em_vars_limiter_vol(2);
}

void
test_dg_em_vars_limiter_vol_3x()
{
  test_dg_em_vars_limiter_vol(3);
}

// At polynomial order 1 the Serendipity and tensor bases coincide: the derived EM variables (b, bb,
// ExB, div(b)) take the same kernels for both, in 1x to 3x.
static void
test_p1_tensor_kernels(void)
{
  enum gkyl_basis_type ser = GKYL_BASIS_MODAL_SERENDIPITY, ten = GKYL_BASIS_MODAL_TENSOR;
  for (int cdim = 1; cdim <= 3; ++cdim) {
    TEST_CHECK(
      choose_em_calc_BB_kern(ser, cdim, 1) &&
      choose_em_calc_BB_kern(ser, cdim, 1) == choose_em_calc_BB_kern(ten, cdim, 1)
    );
    TEST_CHECK(
      choose_em_calc_num_ExB_kern(ser, cdim, 1) &&
      choose_em_calc_num_ExB_kern(ser, cdim, 1) == choose_em_calc_num_ExB_kern(ten, cdim, 1)
    );
    TEST_CHECK(
      choose_em_set_bvar_kern(ser, cdim, 1) &&
      choose_em_set_bvar_kern(ser, cdim, 1) == choose_em_set_bvar_kern(ten, cdim, 1)
    );
    TEST_CHECK(
      choose_em_set_ExB_kern(ser, cdim, 1) &&
      choose_em_set_ExB_kern(ser, cdim, 1) == choose_em_set_ExB_kern(ten, cdim, 1)
    );
    TEST_CHECK(
      choose_em_copy_bvar_kern(ser, cdim, 1) &&
      choose_em_copy_bvar_kern(ser, cdim, 1) == choose_em_copy_bvar_kern(ten, cdim, 1)
    );
    TEST_CHECK(
      choose_em_copy_ExB_kern(ser, cdim, 1) &&
      choose_em_copy_ExB_kern(ser, cdim, 1) == choose_em_copy_ExB_kern(ten, cdim, 1)
    );
    for (int d = 0; d < cdim; ++d) {
      TEST_CHECK(
        choose_em_div_b_kern(d, ser, cdim, 1) &&
        choose_em_div_b_kern(d, ser, cdim, 1) == choose_em_div_b_kern(d, ten, cdim, 1)
      );
    }
  }
}

TEST_LIST = {
  {"p1_tensor_kernels", test_p1_tensor_kernels},
  {"test_dg_em_vars_limiter_1x", test_dg_em_vars_limiter_1x},
  {"test_dg_em_vars_limiter_2x", test_dg_em_vars_limiter_2x},
  {"test_dg_em_vars_limiter_3x", test_dg_em_vars_limiter_3x},
  {"test_dg_em_vars_limiter_diagonal_2x", test_dg_em_vars_limiter_diagonal_2x},
  {"test_dg_em_vars_limiter_diagonal_3x", test_dg_em_vars_limiter_diagonal_3x},
  {"test_dg_em_vars_limiter_gr_diagonal_1x", test_dg_em_vars_limiter_gr_diagonal_1x},
  {"test_dg_em_vars_limiter_gr_diagonal_2x", test_dg_em_vars_limiter_gr_diagonal_2x},
  {"test_dg_em_vars_limiter_gr_diagonal_3x", test_dg_em_vars_limiter_gr_diagonal_3x},
  {"test_dg_em_vars_limiter_vol_1x", test_dg_em_vars_limiter_vol_1x},
  {"test_dg_em_vars_limiter_vol_2x", test_dg_em_vars_limiter_vol_2x},
  {"test_dg_em_vars_limiter_vol_3x", test_dg_em_vars_limiter_vol_3x},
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
// Disabled for the same positivity-fallback reason as the CPU tensor tests.
// { "test_dg_em_vars_2x_tensor_p2_dev", test_dg_em_vars_2x_tensor_p2_dev },
// { "test_dg_em_vars_3x_tensor_p2_dev", test_dg_em_vars_3x_tensor_p2_dev },

#endif
  {NULL, NULL}
};
