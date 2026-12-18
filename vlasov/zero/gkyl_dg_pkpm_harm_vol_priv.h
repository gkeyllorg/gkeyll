// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_pkpm_harm_vol.h>
#include <gkyl_pkpm_harm_ops.h>
#include <gkyl_pkpm_harm_slots.h>
#include <gkyl_pkpm_kinetic_kernels.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_vel_map_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>

// Tensor Legendre modes of degree <= 2 per configuration direction (3^cdim, k0 + 3 k1 + 9 k2).
#define PKPM_HM_N2 27
// (Output, input) block pairs of the source-rate estimate.
#define PKPM_HM_MAXSRC (PKPM_DIST_NUM_BLOCKS * PKPM_DIST_NUM_BLOCKS)
// The nc x nc matrices of the stored operator of a configuration cell (pkpm_harm_mat_*).
#define PKPM_HM_MAT (PKPM_HO_NOP_MAX * PKPM_MAX_CONF_BASIS * PKPM_MAX_CONF_BASIS)

// Slot of the source rate of the column in the stored coefficients of a configuration cell
// (gkyl_dg_pkpm_harm_vol_coef): after the nop entries of n2 modes.
#define PKPM_HM_RATE(up) ((up)->nop * (up)->n2)
// Gauss-Legendre nodes per direction of the stored operator (the w-face nodes).
#define PKPM_HM_NQ 5
// Largest number of distinct coefficients of the stored operator (pkpm_harm_node_tables_*).
#define PKPM_HM_NU_MAX 138
// Shared memory of a block of the device coef kernel (the default limit: no opt-in).
#define PKPM_HM_STAGE_BYTES 49152

// Generated kernels: the distinct coefficients of the stored operator of a configuration cell at
// one node from the p=1 fields (with the raw w-flux values there), the tables of their projection,
// the matrices of the stored operator, and the volume terms of a phase cell from them.
typedef void (*pkpm_harm_node_t)(
  double qbym, const double *bvar, const double *grad_b, const double *u, const double *grad_u,
  const double *xi, const double *grad_xi, const double *grad_ln_n, const double *theta,
  const double *dtb, const double *em, int node, double *GKYL_RESTRICT c, double *GKYL_RESTRICT wn
);
typedef int (*pkpm_harm_node_tables_t)(int *uidx, double *wq);
typedef void (*pkpm_harm_mat_t)(
  int e, const double *dxv, const double *jacob_pos, const double *ho, double *GKYL_RESTRICT mat
);
typedef void (*pkpm_harm_vol_t)(
  const double *w, const double *dxv, const double *vmap, const double *mat, const double *f,
  double *GKYL_RESTRICT out
);

struct gkyl_dg_pkpm_harm_vol {
  struct gkyl_rect_grid phase_grid; // Phase-space grid.
  int cdim; // Configuration-space dimensions.
  int n2; // Number of degree <= 2 tensor modes (3^cdim).
  int nop; // Number of entries of the stored operator (gkyl_pkpm_harm_ops.h).
  double qbym; // Charge to mass ratio (gyration).
  double bmax[PKPM_HM_N2]; // Largest |value| over the cell of each degree <= 2 mode.
  double wmax; // Larger |w| edge of the velocity domain (physical).
  // the (output, input) source pairs of the rate estimate: the source entry of each power of w
  // (-1 if absent); the gyration is rated apart (pkpm_hm_src_bound)
  int nsrc, src_o[PKPM_HM_MAXSRC], src_i[PKPM_HM_MAXSRC], src_ent[PKPM_HM_MAXSRC][3];
  // the projection of the node values of the distinct coefficients (pkpm_hm_project)
  int num_nodes; // Nodes of a configuration cell (PKPM_HM_NQ^cdim).
  int nu; // Number of distinct coefficients.
  int ent_uidx[PKPM_HO_NOP_MAX]; // Distinct coefficient of each entry.
  double wq[3][PKPM_HM_NQ]; // Projection weights w_i Q_m(x_i) of the nodes of a direction.
  int cells_per_block; // Configuration cells of a block of the device coef kernel (1 on the host).
  int chunk; // Distinct coefficients projected together (all of them on the host).
  double *buffer; // Node values and projections of a cell (host updater; 0 on the GPU).
  // Kernels of the host updater (0 on the device, whose kernels call them directly).
  pkpm_harm_node_t node_kern; // distinct coefficients of a configuration cell at a node
  pkpm_harm_mat_t mat_kern; // matrix of an entry of the stored operator of a configuration cell
  pkpm_harm_vol_t vol_kern; // volume terms of a phase cell
  const struct gkyl_vlasov_position_map
    *pos_map; // Position map (acquired; host pointer, 0 on the device copy).
  const struct gkyl_array
    *jacob_pos; // Per-direction Jacobians (borrowed from pos_map; device pointer on device).
  struct pkpm_vel_map vel_map; // Velocity map of the normalized velocity.
  bool use_gpu; // Whether the updater runs on the GPU.
  uint32_t flags;
  struct gkyl_dg_pkpm_harm_vol *on_dev; // pointer to itself or device data
};

// Fill the updater (sizes, the largest values of the degree <= 2 modes, the source pairs of the
// rate) from the input and the generated tables; host function shared by the host and device
// constructors (the kernel pointers are set by each).
void gkyl_dg_pkpm_harm_vol_setup(
  struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_dg_pkpm_harm_vol_inp *inp
);

// Generated kernels of the host updater (p=1 serendipity; indexed by cdim-1). The device kernels
// take them as template arguments (dg_pkpm_harm_vol_cu.cu), so these tables are host only.
static const pkpm_harm_node_t ser_pkpm_harm_node_kernels[] = {
  pkpm_harm_node_1x_ser_p1, pkpm_harm_node_2x_ser_p1, pkpm_harm_node_3x_ser_p1
};
static const pkpm_harm_node_tables_t ser_pkpm_harm_node_tables[] = {
  pkpm_harm_node_tables_1x_ser_p1, pkpm_harm_node_tables_2x_ser_p1, pkpm_harm_node_tables_3x_ser_p1
};
static const pkpm_harm_mat_t ser_pkpm_harm_mat_kernels[] = {
  pkpm_harm_mat_1x_ser_p1, pkpm_harm_mat_2x_ser_p1, pkpm_harm_mat_3x_ser_p1
};
static const pkpm_harm_vol_t ser_pkpm_harm_vol_kernels[] = {
  pkpm_harm_vol_1x1v_ser_p1, pkpm_harm_vol_2x1v_ser_p1, pkpm_harm_vol_3x1v_ser_p1
};

// Bound of the source rate of the column of a configuration cell (time-step rate):
// the largest row sum (Gershgorin) of the source matrix with every entry bounded over the column by
// its absolute coefficients, sum_j W^j sum_k |e_jk| max|mode_k|, W the larger |w| edge (no w of the
// column and no point of the cell exceeds it), plus the bound of |Omega| = |(q/m) B| over the cell,
// the spectral radius of the gyration (explicit in SSP-RK3; its row sums would depend on the
// direction of B relative to the axes).
GKYL_CU_DH static inline double
pkpm_hm_src_bound(const struct gkyl_dg_pkpm_harm_vol *up, const double *ho)
{
  int n2 = up->n2;
  double row[PKPM_DIST_NUM_BLOCKS] = {0.0}, wj[3] = {1.0, up->wmax, up->wmax * up->wmax};
  for (int p = 0; p < up->nsrc; ++p) {
    for (int j = 0; j < 3; ++j) {
      if (up->src_ent[p][j] >= 0) {
        const double *c = &ho[up->src_ent[p][j] * n2];
        double v = 0.0;
        for (int k = 0; k < n2; ++k) {
          v += up->bmax[k] * fabs(c[k]);
        }
        row[up->src_o[p]] += wj[j] * v;
      }
    }
  }
  double rate = 0.0;
  for (int o = 0; o < PKPM_DIST_NUM_BLOCKS; ++o) {
    rate = fmax(rate, row[o]);
  }
  double om2 = 0.0;
  for (int e = 0; e < 3; ++e) {
    const double *c = &ho[PKPM_HO_GYR(e) * n2];
    double v = 0.0;
    for (int k = 0; k < n2; ++k) {
      v += up->bmax[k] * fabs(c[k]);
    }
    om2 += v * v;
  }
  return rate + sqrt(om2);
}

// Doubles of the buffers of pkpm_hm_project per distinct coefficient of a cell: its node values
// and 3/5 of them.
GKYL_CU_DH static inline int
pkpm_hm_stage_len(const struct gkyl_dg_pkpm_harm_vol *up)
{
  return up->num_nodes + 3 * up->num_nodes / PKPM_HM_NQ;
}

// Projection onto the modes of the stored operator of the node values of num_outer distinct
// coefficients (of one or more cells), a[o][node] with node = i0 + 5 i1 + 25 i2 (direction 0
// fastest), one direction at a time (sum factorization): each direction takes the lines [X][i] of
// its nodes i (the fastest index) to [m][X], m its mode (0 to 2), so that after the last direction
// the projections are proj[mode][o], the modes in the order m0 + 3 m1 + 9 m2 of the stored
// operator. The directions alternate between a and b (a holds the num_outer num_nodes node values,
// b at least 3/5 of that). The threads of a block share the lines of each direction (tid of
// num_threads; on the host one "thread"), synchronized between directions. Returns the buffer
// holding the projections.
GKYL_CU_DH static inline const double *
pkpm_hm_project(
  const struct gkyl_dg_pkpm_harm_vol *up, int tid, int num_threads, int num_outer, double *a,
  double *b
)
{
  double *in = a, *out = b;
  int num_lines = num_outer * (up->num_nodes / PKPM_HM_NQ);
  for (int d = 0; d < up->cdim; ++d) {
    for (int t = tid; t < num_lines; t += num_threads) {
      const double *v = &in[t * PKPM_HM_NQ];
      double s0 = 0.0, s1 = 0.0, s2 = 0.0;
      for (int i = 0; i < PKPM_HM_NQ; ++i) {
        s0 += up->wq[0][i] * v[i];
        s1 += up->wq[1][i] * v[i];
        s2 += up->wq[2][i] * v[i];
      }
      out[t] = s0;
      out[num_lines + t] = s1;
      out[2 * num_lines + t] = s2;
    }
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
    // the lines of the next direction: its nodes are the fastest index of [m][X]
    num_lines = 3 * num_lines / PKPM_HM_NQ;
    double *tmp = in;
    in = out;
    out = tmp;
  }
  return in;
}

// The entries of the stored operator ho of a cell that copy distinct coefficients k0 to
// k0 + num_k - 1, from their projections (pkpm_hm_project): the projection of mode m of
// coefficient k is proj[m num_outer + k - k0], proj pointing at that of coefficient k0 of the cell.
// The threads of a block share the entries (tid of num_threads; on the host one "thread").
GKYL_CU_DH static inline void
pkpm_hm_copy_entries(
  const struct gkyl_dg_pkpm_harm_vol *up, int tid, int num_threads, int k0, int num_k,
  int num_outer, const double *proj, double *GKYL_RESTRICT ho
)
{
  int n2 = up->n2;
  for (int e = tid; e < up->nop; e += num_threads) {
    int k = up->ent_uidx[e] - k0;
    if (k >= 0 && k < num_k) {
      for (int m = 0; m < n2; ++m) {
        ho[e * n2 + m] = proj[m * num_outer + k];
      }
    }
  }
}
