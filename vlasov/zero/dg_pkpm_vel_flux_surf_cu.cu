/* -*- c++ -*- */

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_pkpm_vel_flux_surf.h>
#include <gkyl_dg_pkpm_vel_flux_surf_priv.h>
#include <gkyl_pkpm_block_launch_priv.h>
#include <gkyl_pkpm_vel_flux_stages_1x1v_p1.h>
#include <gkyl_pkpm_vel_flux_stages_2x1v_p1.h>
#include <gkyl_pkpm_vel_flux_stages_3x1v_p1.h>
#include <gkyl_util.h>
}

// Threads of a block, and nodes per configuration direction (the rows of nodes in the first one).
#define PKPM_VF_NUM_THREADS 128
#define PKPM_VF_NUM_ROW 5
// Traces of a face: the eight blocks on both of its sides, [block][side] (side 0: the cell below).
#define PKPM_VF_NUM_TRACE 16

// Faces of a tile: as many as give a block one thread per node and face (at least one).
__host__ __device__ static constexpr int
vel_flux_surf_tile(int num_node)
{
  return num_node >= PKPM_VF_NUM_THREADS ? 1 : PKPM_VF_NUM_THREADS / num_node;
}

// The stages of the generated kernels (gkyl_pkpm_vel_flux_stages_<c>x1v_p1.h).
typedef void (*vel_flux_row_t)(int i, const double *f, double *GKYL_RESTRICT fn);
typedef void (*vel_flux_node_t)(int n, const double *fld, double *GKYL_RESTRICT nv);
typedef void (*vel_flux_trace_t)(
  double eta, double jac_inv, const double *f, double *GKYL_RESTRICT t
);
typedef double (*vel_flux_face_w_t)(const double *vmap);
typedef void (*vel_flux_prj_t)(int a, const double *v, double *GKYL_RESTRICT out);

// One block per configuration cell, which composes the generated stages (template arguments,
// called directly) as the host kernels pkpm_vel_flux_nodes_<c>x_ser_p1 and
// pkpm_vel_flux_vpar_<c>x1v_ser_p1 do, each stage over its own threads. The node values of the
// cell: the raw w-flux values copied and the p=1 fields expanded a row of nodes per thread, then a
// node per thread. The lower v_par faces of the velocity cells but the lowest (the velocity domain
// edge, set by the closure), a tile of faces at a time: a trace per thread, a row of the nodes of
// a trace per thread, the HLL flux at a node of a face per thread, and half the modes of the
// projection of a block per thread.
template <
  int num_node, vel_flux_row_t p1_row, vel_flux_node_t node_fields, vel_flux_trace_t trace,
  vel_flux_face_w_t face_w, vel_flux_prj_t prj_half>
__global__ static void
gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel(
  const struct gkyl_dg_pkpm_vel_flux_surf *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *bvar, const struct gkyl_array *alpha_0, const struct gkyl_array *c_h,
  const struct gkyl_array *fin, struct gkyl_array *vel_flux_surf
)
{
  const int tile = vel_flux_surf_tile(num_node);
  // The node values [node][PKPM_HS_NODE_NV], the work buffer (the fields [6][node], then the
  // traces at the nodes [face][block][side][node], the fluxes written over side 0) and the traces
  // [face][block][side][num_conf].
  extern __shared__ double vel_flux_buffer[];
  double *nv = vel_flux_buffer;
  double *work = &nv[num_node * PKPM_HS_NODE_NV];
  double *tr = &work[tile * PKPM_VF_NUM_TRACE * num_node];
  int cdim = up->cdim, num_conf = up->num_surf_basis, num_phase = fin->ncomp / 8;
  int vlower = phase_range.lower[cdim], num_face = phase_range.upper[cdim] - vlower;
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = blockIdx.x; linc < conf_range.volume; linc += gridDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long cidx = gkyl_range_idx(&conf_range, idx);
    const double *wn = (const double *)gkyl_array_cfetch(wnode, cidx);
    const double *th = (const double *)gkyl_array_cfetch(theta, cidx);
    const double *bv = (const double *)gkyl_array_cfetch(bvar, cidx);
    const double *a0 = (const double *)gkyl_array_cfetch(alpha_0, cidx);
    const double *ch = (const double *)gkyl_array_cfetch(c_h, cidx);
    for (int k = threadIdx.x; k < num_node * PKPM_HS_W_END; k += blockDim.x) {
      nv[(k / PKPM_HS_W_END) * PKPM_HS_NODE_NV + k % PKPM_HS_W_END] = wn[k];
    }
    // [theta, b_x, b_y, b_z, alpha_0, c] at the nodes
    for (int k = threadIdx.x; k < 6 * PKPM_VF_NUM_ROW; k += blockDim.x) {
      int fld = k / PKPM_VF_NUM_ROW;
      const double *src = fld == 0 ? th :
                                     (fld < 4 ? &bv[(fld - 1) * num_conf] : (fld == 4 ? a0 : ch));
      p1_row(k % PKPM_VF_NUM_ROW, src, &work[fld * num_node]);
    }
    __syncthreads();
    for (int n = threadIdx.x; n < num_node; n += blockDim.x) {
      node_fields(n, work, &nv[n * PKPM_HS_NODE_NV]);
    }
    __syncthreads();
    for (int face0 = 0; face0 < num_face; face0 += tile) {
      int nt = min(tile, num_face - face0);
      // trace k: face k/16, block (k/2)%8, side k%2 (0: the upper edge of the cell below the
      // face, 1: the lower edge of the cell above), divided by the Jacobian of its cell
      for (int k = threadIdx.x; k < nt * PKPM_VF_NUM_TRACE; k += blockDim.x) {
        int side = k % 2, blk = (k / 2) % 8, v = vlower + face0 + k / PKPM_VF_NUM_TRACE + side;
        idx[cdim] = v;
        const double *f = (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&phase_range, idx));
        trace(
          side == 0 ? 1.0 : -1.0, 1.0 / pkpm_vel_map_jacob(&up->vel_map, v)[0], &f[blk * num_phase],
          &tr[k * num_conf]
        );
      }
      __syncthreads();
      for (int k = threadIdx.x; k < nt * PKPM_VF_NUM_TRACE * PKPM_VF_NUM_ROW; k += blockDim.x) {
        int t = k / PKPM_VF_NUM_ROW;
        p1_row(k % PKPM_VF_NUM_ROW, &tr[t * num_conf], &work[t * num_node]);
      }
      __syncthreads();
      for (int k = threadIdx.x; k < nt * num_node; k += blockDim.x) {
        int face = k / num_node, n = k % num_node;
        double *u = &work[face * PKPM_VF_NUM_TRACE * num_node];
        double U_l[8], U_r[8], Fn[8];
        for (int c = 0; c < 8; ++c) {
          U_l[c] = u[2 * c * num_node + n];
          U_r[c] = u[(2 * c + 1) * num_node + n];
        }
        double v_face = face_w(pkpm_vel_map_vmap(&up->vel_map, vlower + 1 + face0 + face));
        pkpm_harm_node_wflux(&nv[n * PKPM_HS_NODE_NV], v_face, U_l, U_r, Fn);
        for (int c = 0; c < 8; ++c) {
          u[2 * c * num_node + n] = Fn[c];
        }
      }
      __syncthreads();
      for (int k = threadIdx.x; k < nt * PKPM_VF_NUM_TRACE; k += blockDim.x) {
        int face = k / PKPM_VF_NUM_TRACE, blk = (k / 2) % 8;
        idx[cdim] = vlower + 1 + face0 + face;
        double *flux = (double *)gkyl_array_fetch(vel_flux_surf, gkyl_range_idx(&phase_range, idx));
        prj_half(
          k % 2, &work[(face * PKPM_VF_NUM_TRACE + 2 * blk) * num_node], &flux[blk * num_conf]
        );
      }
      // the buffers are not overwritten before every thread is done with them
      __syncthreads();
    }
  }
}

typedef void (*vel_flux_surf_cu_kernel_t)(
  const struct gkyl_dg_pkpm_vel_flux_surf *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *bvar, const struct gkyl_array *alpha_0, const struct gkyl_array *c_h,
  const struct gkyl_array *fin, struct gkyl_array *vel_flux_surf
);

// The kernels of each configuration-space dimension (p=1 serendipity and tensor, which coincide;
// indexed by cdim-1).
static const vel_flux_surf_cu_kernel_t vel_flux_surf_cu_kernels[] =
  {gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel<
     5, pkpm_vel_flux_p1_row_1x, pkpm_vel_flux_node_fields_1x, pkpm_vel_flux_trace_1x1v,
     pkpm_vel_flux_face_w_1x1v, pkpm_vel_flux_prj_half_1x>,
   gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel<
     25, pkpm_vel_flux_p1_row_2x, pkpm_vel_flux_node_fields_2x, pkpm_vel_flux_trace_2x1v,
     pkpm_vel_flux_face_w_2x1v, pkpm_vel_flux_prj_half_2x>,
   gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel<
     125, pkpm_vel_flux_p1_row_3x, pkpm_vel_flux_node_fields_3x, pkpm_vel_flux_trace_3x1v,
     pkpm_vel_flux_face_w_3x1v, pkpm_vel_flux_prj_half_3x>};

// Bytes of the shared buffer of the kernel: the node values, the work buffer and the traces
// (5^cdim nodes).
static size_t
vel_flux_surf_buffer_bytes(int cdim, int num_conf)
{
  int num_node = 1;
  for (int d = 0; d < cdim; ++d) {
    num_node *= PKPM_VF_NUM_ROW;
  }
  int tile = vel_flux_surf_tile(num_node);
  return (num_node * PKPM_HS_NODE_NV + tile * PKPM_VF_NUM_TRACE * (num_node + num_conf)) *
         sizeof(double);
}

void
gkyl_dg_pkpm_vel_flux_surf_advance_cu(
  struct gkyl_dg_pkpm_vel_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *wnode,
  const struct gkyl_array *theta, const struct gkyl_array *bvar, const struct gkyl_array *alpha_0,
  const struct gkyl_array *c_h, const struct gkyl_array *fin, struct gkyl_array *vel_flux_surf
)
{
  vel_flux_surf_cu_kernels[up->cdim - 1]<<<
    conf_range->volume, PKPM_VF_NUM_THREADS,
    vel_flux_surf_buffer_bytes(up->cdim, up->num_surf_basis)>>>(
    up->on_dev, *conf_range, *phase_range, wnode->on_dev, theta->on_dev, bvar->on_dev,
    alpha_0->on_dev, c_h->on_dev, fin->on_dev, vel_flux_surf->on_dev
  );
}

struct gkyl_dg_pkpm_vel_flux_surf *
gkyl_dg_pkpm_vel_flux_surf_cu_dev_inew(const struct gkyl_dg_pkpm_vel_flux_surf_inp *inp)
{
  struct gkyl_dg_pkpm_vel_flux_surf *up =
    (struct gkyl_dg_pkpm_vel_flux_surf *)gkyl_malloc(sizeof(*up));
  gkyl_dg_pkpm_vel_flux_surf_setup(up, inp);
  // The device copy holds the device pointers of the velocity map; the host copy the object.
  up->vel_map = pkpm_vel_map_dev(inp->vel_range, inp->vel_map);

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  up->vel_nodes = 0;
  up->vel_flux = 0;
  pkpm_block_launch_set_shared(
    (const void *)vel_flux_surf_cu_kernels[up->cdim - 1],
    vel_flux_surf_buffer_bytes(up->cdim, up->num_surf_basis)
  );

  struct gkyl_dg_pkpm_vel_flux_surf *up_cu =
    (struct gkyl_dg_pkpm_vel_flux_surf *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);

  up->on_dev = up_cu;
  up->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);
  return up;
}
