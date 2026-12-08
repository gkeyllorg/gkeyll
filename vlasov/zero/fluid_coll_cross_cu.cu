/* -*- c++ -*- */

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fluid_coll_cross.h>
#include <gkyl_fluid_coll_cross_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
}

// The fluid states of the species, as one kernel argument.
struct fluid_coll_cross_fluid_list {
  struct gkyl_array *fluid[GKYL_MAX_SPECIES];
};

// The linear step (every pair of the Greene closure): one thread per configuration cell.
__global__ static void
gkyl_fluid_coll_cross_greene_cu_kernel(
  const struct gkyl_fluid_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct fluid_coll_cross_fluid_list list
)
{
  int idx[GKYL_MAX_DIM];
  double *fluid_d[GKYL_MAX_SPECIES];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = (double *)gkyl_array_fetch(list.fluid[s], loc);
    }
    fluid_coll_cross_advance_cell_greene(up, dt, jacob_d[0], fluid_d, loc);
  }
}

// The same with the pair matrices of given states.
__global__ static void
gkyl_fluid_coll_cross_greene_at_cu_kernel(
  const struct gkyl_fluid_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct fluid_coll_cross_fluid_list list_rate,
  struct fluid_coll_cross_fluid_list list
)
{
  int idx[GKYL_MAX_DIM];
  double *fluid_d[GKYL_MAX_SPECIES];
  const double *fluid_rate_d[GKYL_MAX_SPECIES];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = (double *)gkyl_array_fetch(list.fluid[s], loc);
      fluid_rate_d[s] = (const double *)gkyl_array_cfetch(list_rate.fluid[s], loc);
    }
    fluid_coll_cross_advance_cell_greene_at(up, dt, jacob_d[0], fluid_rate_d, fluid_d, loc);
  }
}

// Threads of a block of the Newton kernel (whole cells: a multiple of the number of nodes).
static int
fluid_coll_cross_newton_threads(int num_nodes)
{
  return (GKYL_DEFAULT_NUM_THREADS / 2 / num_nodes) * num_nodes;
}

// The Newton step (fluid_coll_cross_advance_cell_newton_at), one thread per node of a
// configuration cell: the node solves are independent. The nodes of a cell are consecutive
// threads of a block; each thread converts the expansions of the states of its cell (cheap next to
// its solve) and solves its node, and the threads of a cell gather the increments of its nodes in
// shared memory and convert them back onto the expansions, one (species, component) at a time.
// The pair matrices are those of the states list_rate (list itself for the states before the
// step: they are read before the step changes them).
__global__ static void
gkyl_fluid_coll_cross_newton_cu_kernel(
  const struct gkyl_fluid_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct fluid_coll_cross_fluid_list list_rate,
  struct fluid_coll_cross_fluid_list list
)
{
  extern __shared__ double fluid_coll_cross_incr_sh[]; // [cell][species][component][node]
  int nn = up->num_nodes, ns = up->num_species;
  int cells_per_block = blockDim.x / nn;
  int q = threadIdx.x % nn, cb = threadIdx.x / nn; // node and cell of the thread in the block
  double *incr = &fluid_coll_cross_incr_sh[cb * ns * 4 * nn];
  int idx[GKYL_MAX_DIM];
  // every thread of the block takes the same number of turns (it synchronizes in each)
  for (unsigned long first = (unsigned long)blockIdx.x * cells_per_block; first < conf_range.volume;
       first += (unsigned long)gridDim.x * cells_per_block) {
    unsigned long linc = first + cb;
    bool active = cb < cells_per_block && linc < conf_range.volume;
    long loc = 0;
    double jac = 1.0;
    if (active) {
      gkyl_sub_range_inv_idx(&conf_range, linc, idx);
      loc = gkyl_range_idx(&conf_range, idx);
      jac = ((const double *)gkyl_array_cfetch(jacob, loc))[0];
      double rjacob = 1.0 / jac;
      double state[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][5];
      double state_rate[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][5];
      double state0[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][4];
      for (int s = 0; s < ns; ++s) {
        const double *fluid_d = (const double *)gkyl_array_cfetch(list.fluid[s], loc);
        const double *fluid_rate_d = (const double *)gkyl_array_cfetch(list_rate.fluid[s], loc);
        for (int c = 0; c < 5; ++c) {
          double nodal[FLUID_COLL_CROSS_MAX_NODES];
          up->conf_to_nodal(&fluid_d[c * nn], nodal);
          state[s][c] = nodal[q] * rjacob;
          up->conf_to_nodal(&fluid_rate_d[c * nn], nodal);
          state_rate[s][c] = nodal[q] * rjacob;
        }
        for (int c = 0; c < 4; ++c) {
          state0[s][c] = state[s][c + 1];
        }
      }
      fluid_coll_cross_node_newton(up, dt, loc, q, state_rate, state);
      for (int s = 0; s < ns; ++s) {
        for (int c = 0; c < 4; ++c) {
          incr[(s * 4 + c) * nn + q] = jac * (state[s][c + 1] - state0[s][c]);
        }
      }
    }
    // the increments of every node of the cell, and every thread done reading the states
    __syncthreads();
    if (active) {
      for (int i = q; i < ns * 4; i += nn) {
        int s = i / 4, c = i % 4;
        double incr_modal[FLUID_COLL_CROSS_MAX_NODES];
        up->conf_to_modal(&incr[i * nn], incr_modal);
        double *fluid_d = (double *)gkyl_array_fetch(list.fluid[s], loc);
        for (int k = 0; k < nn; ++k) {
          fluid_d[(c + 1) * nn + k] += incr_modal[k];
        }
      }
    }
    // the next cells overwrite the shared memory
    __syncthreads();
  }
}

// Launch the Newton kernel on the cells of conf_range.
static void
fluid_coll_cross_newton_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct fluid_coll_cross_fluid_list list_rate,
  struct fluid_coll_cross_fluid_list list
)
{
  int nthreads = fluid_coll_cross_newton_threads(up->num_nodes);
  int cells_per_block = nthreads / up->num_nodes;
  long nblocks = (conf_range->volume + cells_per_block - 1) / cells_per_block;
  size_t shared = (size_t)cells_per_block * up->num_species * 4 * up->num_nodes * sizeof(double);
  gkyl_fluid_coll_cross_newton_cu_kernel<<<nblocks, nthreads, shared>>>(
    up->on_dev, *conf_range, dt, jacob->on_dev, list_rate, list
  );
}

void
gkyl_fluid_coll_cross_advance_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
  struct fluid_coll_cross_fluid_list list = {};
  for (int s = 0; s < up->num_species; ++s) {
    list.fluid[s] = fluid[s]->on_dev;
  }
  if (up->all_greene) {
    gkyl_fluid_coll_cross_greene_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
      up->on_dev, *conf_range, dt, jacob->on_dev, list
    );
  } else {
    fluid_coll_cross_newton_cu(up, conf_range, dt, jacob, list, list);
  }
}

void
gkyl_fluid_coll_cross_advance_at_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid_rate[],
  struct gkyl_array *const fluid[]
)
{
  struct fluid_coll_cross_fluid_list list = {}, list_rate = {};
  for (int s = 0; s < up->num_species; ++s) {
    list.fluid[s] = fluid[s]->on_dev;
    list_rate.fluid[s] = fluid_rate[s]->on_dev;
  }
  if (up->all_greene) {
    gkyl_fluid_coll_cross_greene_at_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
      up->on_dev, *conf_range, dt, jacob->on_dev, list_rate, list
    );
  } else {
    fluid_coll_cross_newton_cu(up, conf_range, dt, jacob, list_rate, list);
  }
}

// One thread per configuration cell.
__global__ static void
gkyl_fluid_coll_cross_transfer_cu_kernel(
  const struct gkyl_fluid_coll_cross *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *jacob, struct fluid_coll_cross_fluid_list list_prim,
  struct fluid_coll_cross_fluid_list list_transfer
)
{
  int idx[GKYL_MAX_DIM];
  const double *prim_d[GKYL_MAX_SPECIES];
  double *transfer_d[GKYL_MAX_SPECIES];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *jacob_d = (const double *)gkyl_array_cfetch(jacob, loc);
    for (int s = 0; s < up->num_species; ++s) {
      prim_d[s] = (const double *)gkyl_array_cfetch(list_prim.fluid[s], loc);
      transfer_d[s] = (double *)gkyl_array_fetch(list_transfer.fluid[s], loc);
    }
    fluid_coll_cross_transfer_cell(up, dt, jacob_d[0], prim_d, transfer_d, loc);
  }
}

void
gkyl_fluid_coll_cross_transfer_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *const prim[],
  struct gkyl_array *const transfer[]
)
{
  struct fluid_coll_cross_fluid_list list_prim = {}, list_transfer = {};
  for (int s = 0; s < up->num_species; ++s) {
    list_prim.fluid[s] = prim[s]->on_dev;
    list_transfer.fluid[s] = transfer[s]->on_dev;
  }
  gkyl_fluid_coll_cross_transfer_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, jacob->on_dev, list_prim, list_transfer
  );
}

// The methods of the species and of the pairs, on the device.
__global__ static void
fluid_coll_cross_set_cu_dev_ptrs(struct gkyl_fluid_coll_cross *up, int cdim)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
  up->greene_solve = fluid_coll_cross_greene_solve(up->num_species);
  for (int s = 0; s < up->num_species; ++s) {
    up->prim[s] = up->is_sr[s] ? fluid_coll_cross_prim_sr : fluid_coll_cross_prim_newtonian;
    up->state[s] = up->is_sr[s] ? fluid_coll_cross_state_sr : fluid_coll_cross_state_newtonian;
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    up->matrix[p] = up->model[p] == GKYL_FLUID_COLL_CROSS_GREENE ? fluid_coll_cross_matrix_greene :
                                                                   fluid_coll_cross_matrix_coulomb;
  }
}

struct gkyl_fluid_coll_cross *
gkyl_fluid_coll_cross_cu_dev_inew(const struct gkyl_fluid_coll_cross_inp *inp)
{
  struct gkyl_fluid_coll_cross *up = (struct gkyl_fluid_coll_cross *)gkyl_malloc(sizeof(*up));
  fluid_coll_cross_setup(up, inp);
  up->conf_to_nodal = 0;
  up->conf_to_modal = 0;
  up->advance_cell = 0;
  up->advance_cell_at = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointers of the arrays and the equations of state of the
  // device objects of the relativistic species, whose tables are in device memory; the host object
  // keeps the handles it acquired and the equations of state of the host.
  struct gkyl_fluid_coll_cross up_dev = *up;
  for (int s = 0; s < up->num_species; ++s) {
    up_dev.temp_ratio[s] = up->temp_ratio[s]->on_dev;
    if (up->prim_nodal[s]) {
      up_dev.prim_nodal[s] = up->prim_nodal[s]->on_dev;
    }
    if (up->is_sr[s]) {
      const struct gkyl_wv_eqn *eqn = inp->species[s].sr_eqn;
      assert(gkyl_wv_eqn_is_cu_dev(eqn));
      up_dev.eos[s] = container_of(eqn, struct wv_sr_euler, eqn)->eos_dev;
    }
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    up_dev.coef[p] = up->coef[p]->on_dev;
  }
  struct gkyl_fluid_coll_cross *up_cu =
    (struct gkyl_fluid_coll_cross *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  fluid_coll_cross_set_cu_dev_ptrs<<<1, 1>>>(up_cu, inp->conf_basis->ndim);

  up->on_dev = up_cu;
  return up;
}
