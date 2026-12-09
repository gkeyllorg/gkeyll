#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_basis.h>
#include <gkyl_calc_bmag.h>
#include <gkyl_calc_derived_geo.h>
#include <gkyl_calc_metric.h>
#include <gkyl_comm.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_math.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_dg_bin_ops.h>
#include <assert.h>
#include <pthread.h>
#include <unistd.h>

// Inputs of a node-evaluation loop (corner, interior or surface nodes, or deltats), split
// over the alpha (AL_IDX) node index across threads when the user's mapc2p and bfield
// functions are safe to call concurrently (gkyl_gk_geometry_inp.mapc2p_thread_safe). Each
// node is written by the one iteration that evaluates it, so threaded and serial loops
// give identical results.
struct mapc2p_nodes {
  struct gk_geometry *up;
  struct gkyl_range *nrange;
  int dir; // Surface direction (surface nodes).
  evalf_t mapc2p_func;
  void *mapc2p_ctx;
  evalf_t bfield_func;
  void *bfield_ctx;
  struct gkyl_position_map *position_map;
  int num_threads;
};

typedef void (*mapc2p_nodes_t)(const struct mapc2p_nodes *nd, int ia_lo, int ia_hi);

struct mapc2p_nodes_job {
  const struct mapc2p_nodes *nd;
  mapc2p_nodes_t func;
  int ia_lo, ia_hi;
};

static void *
mapc2p_nodes_job_run(void *arg)
{
  const struct mapc2p_nodes_job *job = arg;
  job->func(job->nd, job->ia_lo, job->ia_hi);
  return 0;
}

// Run func over the alpha nodes of nd->nrange, in nd->num_threads contiguous chunks.
static void
mapc2p_nodes_run(const struct mapc2p_nodes *nd, mapc2p_nodes_t func)
{
  enum { AL_IDX = 1 };
  int lo = nd->nrange->lower[AL_IDX], hi = nd->nrange->upper[AL_IDX];
  int num_nodes = hi - lo + 1;
  int nthr = GKYL_MIN2(nd->num_threads, num_nodes);
  if (nthr <= 1) {
    func(nd, lo, hi);
    return;
  }

  pthread_t threads[nthr];
  struct mapc2p_nodes_job jobs[nthr];
  bool started[nthr];
  for (int t = 0; t < nthr; ++t) {
    jobs[t] = (struct mapc2p_nodes_job){
      .nd = nd,
      .func = func,
      .ia_lo = lo + (int)((long)num_nodes * t / nthr),
      .ia_hi = lo + (int)((long)num_nodes * (t + 1) / nthr) - 1,
    };
    started[t] = t > 0 && 0 == pthread_create(&threads[t], 0, mapc2p_nodes_job_run, &jobs[t]);
  }
  // This thread takes the first chunk, and any chunk whose thread could not start.
  mapc2p_nodes_job_run(&jobs[0]);
  for (int t = 1; t < nthr; ++t) {
    if (started[t]) {
      pthread_join(threads[t], 0);
    } else {
      mapc2p_nodes_job_run(&jobs[t]);
    }
  }
}

// Threads for the node loops: one unless the user functions are declared thread safe.
// The position maps are evaluated in the loops too: only user-supplied ones are covered
// by that declaration (the constant-dB and X-point maps are built by the code), so the
// others run serially.
static int
mapc2p_num_threads(const struct gkyl_gk_geometry_inp *geometry_inp)
{
  const struct gkyl_position_map *pmap = geometry_inp->position_map;
  bool user_pmap = pmap->id == GKYL_PMAP_USER_INPUT ||
                   pmap->id == GKYL_PMAP_USER_INPUT_W_DERIVATIVE;
  if (!geometry_inp->mapc2p_thread_safe || !user_pmap) {
    return 1;
  }
  int num = geometry_inp->mapc2p_num_threads;
  if (num <= 0) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    num = ncpu > 0 ? (int)GKYL_MIN2(ncpu, 16) : 1;
  }
  return num;
}

static void
gk_geometry_mapc2p_corner_nodes(const struct mapc2p_nodes *nd, int ia_lo, int ia_hi)
{
  struct gk_geometry *up = nd->up;
  struct gkyl_range *nrange = nd->nrange;
  evalf_t mapc2p_func = nd->mapc2p_func, bfield_func = nd->bfield_func;
  void *mapc2p_ctx = nd->mapc2p_ctx, *bfield_ctx = nd->bfield_ctx;
  struct gkyl_position_map *position_map = nd->position_map;

  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  enum { X_IDX, Y_IDX, Z_IDX }; // arrangement of cartesian coordinates

  int cidx[3] = {0};
  for (int ia = ia_lo; ia <= ia_hi; ++ia) {
    cidx[AL_IDX] = ia;
    double alpha_curr = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia, up->basis.poly_order, false
    );
    double alpha_curr_mapped;
    position_map->maps[1](0.0, &alpha_curr, &alpha_curr_mapped, position_map->ctxs[1]);
    alpha_curr = alpha_curr_mapped;
    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      double psi_curr = gk_geometry_node_coord_world(
        up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip, up->basis.poly_order,
        false
      );
      double psi_curr_mapped;
      position_map->maps[0](0.0, &psi_curr, &psi_curr_mapped, position_map->ctxs[0]);
      psi_curr = psi_curr_mapped;
      cidx[PSI_IDX] = ip;
      // set node coordinates
      for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
        double theta_curr = gk_geometry_node_coord_world(
          up->world_dim, &up->grid, &up->local, &up->global, nrange, 2, it, up->basis.poly_order,
          false
        );
        double theta_curr_mapped;
        position_map->maps[2](0.0, &theta_curr, &theta_curr_mapped, position_map->ctxs[2]);
        theta_curr = theta_curr_mapped;
        cidx[TH_IDX] = it;

        double *mc2p_n =
          (double *)gkyl_array_fetch(up->geo_corn.mc2p_nodal, gkyl_range_idx(nrange, cidx));
        double *bmag_n =
          (double *)gkyl_array_fetch(up->geo_corn.bmag_nodal, gkyl_range_idx(nrange, cidx));
        double xyz[3] = {psi_curr, alpha_curr, theta_curr};
        double XYZ[3] = {0.};
        double B[3] = {0.};
        mapc2p_func(0.0, xyz, XYZ, mapc2p_ctx);
        bfield_func(0.0, xyz, B, bfield_ctx);

        mc2p_n[X_IDX] = XYZ[X_IDX];
        mc2p_n[Y_IDX] = XYZ[Y_IDX];
        mc2p_n[Z_IDX] = XYZ[Z_IDX];
        bmag_n[0] = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);

        double *mc2nu_n =
          gkyl_array_fetch(up->geo_corn.mc2nu_pos_nodal, gkyl_range_idx(nrange, cidx));
        mc2nu_n[X_IDX] = psi_curr;
        mc2nu_n[Y_IDX] = alpha_curr;
        mc2nu_n[Z_IDX] = theta_curr;
      }
    }
  }
}

static void
gk_geometry_mapc2p_advance(const struct mapc2p_nodes *nd)
{
  struct gk_geometry *up = nd->up;
  struct gkyl_range *nrange = nd->nrange;
  mapc2p_nodes_run(nd, gk_geometry_mapc2p_corner_nodes);

  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&up->basis, &up->grid, false);
  gkyl_nodal_ops_n2m(
    n2m, &up->basis, &up->grid, nrange, &up->local, 3, up->geo_corn.mc2p_nodal, up->geo_corn.mc2p,
    false
  );
  gkyl_nodal_ops_n2m(
    n2m, &up->basis, &up->grid, nrange, &up->local, 3, up->geo_corn.mc2nu_pos_nodal,
    up->geo_corn.mc2nu_pos, false
  );
  gkyl_nodal_ops_n2m(
    n2m, &up->basis, &up->grid, nrange, &up->local, 1, up->geo_corn.bmag_nodal, up->geo_corn.bmag,
    false
  );
  gkyl_nodal_ops_release(n2m);

  // Need 1/B for LBO collisions, computed weakly.
  gkyl_dg_inv_op_range(&up->basis, 0, up->geo_corn.bmag_inv, 0, up->geo_corn.bmag, &up->local);
}

// Finite-difference displacements of the computational coordinates (psi, alpha, theta).
static void
gk_geometry_mapc2p_fd_deltas(const struct gk_geometry *up, double delta[3])
{
  for (int d = 0; d < 3; ++d) {
    delta[d] = up->grid.dx[d] * 1e-2;
  }
}

static void
gk_geometry_mapc2p_interior_nodes(const struct mapc2p_nodes *nd, int ia_lo, int ia_hi)
{
  struct gk_geometry *up = nd->up;
  struct gkyl_range *nrange = nd->nrange;
  evalf_t mapc2p_func = nd->mapc2p_func, bfield_func = nd->bfield_func;
  void *mapc2p_ctx = nd->mapc2p_ctx, *bfield_ctx = nd->bfield_ctx;
  struct gkyl_position_map *position_map = nd->position_map;

  //Now project mapc2p and the FD array
  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  enum { X_IDX, Y_IDX, Z_IDX }; // arrangement of cartesian coordinates

  // used for finite differences
  double delta[3];
  gk_geometry_mapc2p_fd_deltas(up, delta);
  double delta_psi = delta[PSI_IDX], delta_alpha = delta[AL_IDX], delta_theta = delta[TH_IDX];
  int modifiers[5] = {0, -1, 1, -2, 2};

  int cidx[3] = {0};
  for (int ia = ia_lo; ia <= ia_hi; ++ia) {
    cidx[AL_IDX] = ia;
    for (int ia_delta = 0; ia_delta < 3; ia_delta++) { // interior stencil
      double alpha_curr = gk_geometry_node_coord_world(
                            up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia,
                            up->basis.poly_order + 1, true
                          ) +
                          modifiers[ia_delta] * delta_alpha;
      double alpha_curr_mapped;
      position_map->maps[1](0.0, &alpha_curr, &alpha_curr_mapped, position_map->ctxs[1]);
      alpha_curr = alpha_curr_mapped;

      for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
        int ip_delta_max = 3; // interior
        if (ia_delta != 0) {
          ip_delta_max = 1;
        }
        for (int ip_delta = 0; ip_delta < ip_delta_max; ip_delta++) {
          double psi_curr = gk_geometry_node_coord_world(
                              up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip,
                              up->basis.poly_order + 1, true
                            ) +
                            modifiers[ip_delta] * delta_psi;
          double psi_curr_mapped;
          position_map->maps[0](0.0, &psi_curr, &psi_curr_mapped, position_map->ctxs[0]);
          psi_curr = psi_curr_mapped;
          cidx[PSI_IDX] = ip;
          // set node coordinates
          for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
            int it_delta_max = 3; // interior
            if (ia_delta != 0 || ip_delta != 0) {
              it_delta_max = 1;
            }
            for (int it_delta = 0; it_delta < it_delta_max; it_delta++) {
              double theta_curr = gk_geometry_node_coord_world(
                                    up->world_dim, &up->grid, &up->local, &up->global, nrange, 2,
                                    it, up->basis.poly_order + 1, true
                                  ) +
                                  modifiers[it_delta] * delta_theta;
              double theta_curr_mapped;
              position_map->maps[2](0.0, &theta_curr, &theta_curr_mapped, position_map->ctxs[2]);
              theta_curr = theta_curr_mapped;

              cidx[TH_IDX] = it;
              int lidx = 0;
              if (ip_delta != 0) {
                lidx = 3 + 3 * (ip_delta - 1);
              }
              if (ia_delta != 0) {
                lidx = 15 + 3 * (ia_delta - 1);
              }
              if (it_delta != 0) {
                lidx = 27 + 3 * (it_delta - 1);
              }

              double *mc2p_quad_fd_n =
                (double *)gkyl_array_fetch(up->geo_int.mc2p_nodal_fd, gkyl_range_idx(nrange, cidx));
              double *mc2p_quad_n =
                (double *)gkyl_array_fetch(up->geo_int.mc2p_nodal, gkyl_range_idx(nrange, cidx));
              double *bmag_n =
                (double *)gkyl_array_fetch(up->geo_int.bmag_nodal, gkyl_range_idx(nrange, cidx));
              double *bhat_quad_fd_n =
                (double *)gkyl_array_fetch(up->geo_int.b_i_nodal_fd, gkyl_range_idx(nrange, cidx));

              double xyz[3] = {psi_curr, alpha_curr, theta_curr};
              double XYZ[3] = {0.};
              double B[3] = {0.};
              mapc2p_func(0.0, xyz, XYZ, mapc2p_ctx);
              bfield_func(0.0, xyz, B, bfield_ctx);

              mc2p_quad_fd_n[lidx + X_IDX] = XYZ[X_IDX];
              mc2p_quad_fd_n[lidx + Y_IDX] = XYZ[Y_IDX];
              mc2p_quad_fd_n[lidx + Z_IDX] = XYZ[Z_IDX];

              double bmag = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
              bhat_quad_fd_n[lidx + X_IDX] = B[X_IDX] / bmag;
              bhat_quad_fd_n[lidx + Y_IDX] = B[Y_IDX] / bmag;
              bhat_quad_fd_n[lidx + Z_IDX] = B[Z_IDX] / bmag;

              if (ip_delta == 0 && ia_delta == 0 && it_delta == 0) {
                mc2p_quad_n[X_IDX] = XYZ[X_IDX];
                mc2p_quad_n[Y_IDX] = XYZ[Y_IDX];
                mc2p_quad_n[Z_IDX] = XYZ[Z_IDX];
                bmag_n[0] = bmag;
              }
            }
          }
        }
      }
    }
  }
}

static void
gk_geometry_mapc2p_advance_interior(const struct mapc2p_nodes *nd, double dzc[3])
{
  struct gk_geometry *up = nd->up;
  struct gkyl_range *nrange = nd->nrange;
  gk_geometry_mapc2p_fd_deltas(up, dzc);
  mapc2p_nodes_run(nd, gk_geometry_mapc2p_interior_nodes);

  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&up->basis, &up->grid, false);
  gkyl_nodal_ops_n2m(
    n2m, &up->basis, &up->grid, nrange, &up->local, 3, up->geo_int.mc2p_nodal, up->geo_int.mc2p,
    true
  );
  gkyl_nodal_ops_n2m(
    n2m, &up->basis, &up->grid, nrange, &up->local, 1, up->geo_int.bmag_nodal, up->geo_int.bmag,
    true
  );
  gkyl_nodal_ops_release(n2m);

  // Now calculate the metrics.
  struct gkyl_calc_metric *mcalc = gkyl_calc_metric_new(
    &up->basis, &up->grid, &up->global, &up->global_ext, &up->local, &up->local_ext, false, false
  );
  gkyl_calc_metric_advance_interior(mcalc, up);
  gkyl_array_copy(up->geo_int.g_ij_neut, up->geo_int.g_ij);

  // Calculate the derived geometric quantities.
  struct gkyl_calc_derived_geo *jcalculator =
    gkyl_calc_derived_geo_new(&up->basis, &up->grid, 1, false);
  gkyl_calc_derived_geo_advance(
    jcalculator, &up->local, up->geo_int.g_ij, up->geo_int.bmag, up->geo_int.jacobgeo,
    up->geo_int.jacobgeo_inv, up->geo_int.gij, up->geo_int.b_i, up->geo_int.cmag,
    up->geo_int.jacobtot, up->geo_int.jacobtot_inv, up->geo_int.gxxj, up->geo_int.gxyj,
    up->geo_int.gyyj, up->geo_int.gxzj, up->geo_int.eps2
  );
  gkyl_array_copy(up->geo_int.gij_neut, up->geo_int.gij);
  gkyl_calc_derived_geo_release(jcalculator);
  gkyl_calc_metric_advance_bcart(
    mcalc, nrange, up->geo_int.b_i, up->geo_int.dzdx, up->geo_int.bcart, &up->local
  );
  gkyl_calc_metric_release(mcalc);
}

// Cartesian position of the point with computational coordinates (x, y, z).
static void
gk_geometry_mapc2p_eval(
  evalf_t mapc2p_func, void *mapc2p_ctx, struct gkyl_position_map *position_map, double x, double y,
  double z, double xp[3]
)
{
  double xc[3] = {x, y, z}, xn[3];
  for (int d = 0; d < 3; d++) {
    position_map->maps[d](0.0, &xc[d], &xn[d], position_map->ctxs[d]);
  }
  mapc2p_func(0.0, xn, xp, mapc2p_ctx);
}

// Toroidal angle, about the Cartesian Z axis, of the point at (x, y, z).
static double
gk_geometry_mapc2p_toroidal_angle(
  evalf_t mapc2p_func, void *mapc2p_ctx, struct gkyl_position_map *position_map, double x, double y,
  double z
)
{
  double xp[3];
  gk_geometry_mapc2p_eval(mapc2p_func, mapc2p_ctx, position_map, x, y, z, xp);
  return atan2(xp[1], xp[0]);
}

// Wrap val to [-period/2, period/2).
static inline double
gk_geometry_mapc2p_wrap(double val, double period)
{
  return val - period * floor(val / period + 0.5);
}

bool
gkyl_gk_geometry_mapc2p_z_ends_match(const struct gkyl_gk_geometry_inp *geometry_inp)
{
  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  const struct gkyl_rect_grid *grid = &geometry_inp->geo_grid;

  // Compare R,Z at (x,y,z_lo) and (x,y,z_up) at the center of the first cell in x and y.
  double x0 = grid->lower[PSI_IDX] + 0.5 * grid->dx[PSI_IDX];
  double y0 = grid->lower[AL_IDX] + 0.5 * grid->dx[AL_IDX];
  double xp_lo[3], xp_up[3];
  gk_geometry_mapc2p_eval(
    geometry_inp->mapc2p, geometry_inp->c2p_ctx, geometry_inp->position_map, x0, y0,
    grid->lower[TH_IDX], xp_lo
  );
  gk_geometry_mapc2p_eval(
    geometry_inp->mapc2p, geometry_inp->c2p_ctx, geometry_inp->position_map, x0, y0,
    grid->upper[TH_IDX], xp_up
  );
  double R_lo = hypot(xp_lo[0], xp_lo[1]), R_up = hypot(xp_up[0], xp_up[1]);
  return hypot(R_up - R_lo, xp_up[2] - xp_lo[2]) <= 1.0e-6 * hypot(R_lo, xp_lo[2]);
}

// Compute the shift in the toroidal angle between the lower and upper z boundaries by
// following the field line from the lower to the upper boundary at a given (x,y) location.
// The shift in the y direction is obtained by converting the toroidal shift into units of y
// using the local dphi/dy at the lower boundary (should be continuous in y).
static void
gk_geometry_mapc2p_deltats_nodes(const struct mapc2p_nodes *nd, int ia_lo, int ia_hi)
{
  struct gk_geometry *up = nd->up;
  struct gkyl_range *nrange = nd->nrange;
  evalf_t mapc2p_func = nd->mapc2p_func;
  void *mapc2p_ctx = nd->mapc2p_ctx;
  struct gkyl_position_map *position_map = nd->position_map;

  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  const int num_steps = 256; // Steps across the z domain used to follow phi.

  double z_lo = up->grid.lower[TH_IDX], z_up = up->grid.upper[TH_IDX];
  double dz_max = (z_up - z_lo) / num_steps;

  // Node coordinates as in gk_geometry_mapc2p_advance_surface (dir = 2): Gauss nodes in x
  // and y, cell faces in z.
  int num_quad = up->basis.poly_order + 1;

  int cidx[3] = {0};
  for (int ia = ia_lo; ia <= ia_hi; ++ia) {
    cidx[AL_IDX] = ia;
    double y = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, AL_IDX, ia, num_quad, true
    );
    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      cidx[PSI_IDX] = ip;
      double x = gk_geometry_node_coord_world(
        up->world_dim, &up->grid, &up->local, &up->global, nrange, PSI_IDX, ip, num_quad, true
      );

      // Toroidal angle per unit y (dphi/dy) using centered finite differences at the lower z boundary.
      double hy = 0.1 * up->grid.dx[AL_IDX];
      double dphidy =
        gk_geometry_mapc2p_wrap(
          gk_geometry_mapc2p_toroidal_angle(mapc2p_func, mapc2p_ctx, position_map, x, y + hy, z_lo) -
            gk_geometry_mapc2p_toroidal_angle(
              mapc2p_func, mapc2p_ctx, position_map, x, y - hy, z_lo
            ),
          2.0 * M_PI
        ) /
        (2.0 * hy);

      // phi at z_lo, made continuous in y by removing the 2*pi jumps of atan2.
      double phi_raw =
        gk_geometry_mapc2p_toroidal_angle(mapc2p_func, mapc2p_ctx, position_map, x, y, z_lo);
      double phi = dphidy * y + gk_geometry_mapc2p_wrap(phi_raw - dphidy * y, 2.0 * M_PI);

      // Follow phi along the field line to each local z face. Evaluate mapc2p only inside
      // [z_lo, z_up]: inputs may wrap theta at the ends of the domain, so a point a round-off
      // above z_up could jump phi by a non-multiple of 2*pi.
      double z = z_lo;
      for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
        cidx[TH_IDX] = it;
        // Face nodes; the last global face is exactly z_up (avoids the Lz == 2pi case).
        double z_face = gk_geometry_node_coord_world(
          up->world_dim, &up->grid, &up->local, &up->global, nrange, TH_IDX, it, 1, false
        );
        int num_sub = (int)ceil((z_face - z) / dz_max);
        double z_start = z;
        for (int k = 1; k <= num_sub; k++) {
          z = k < num_sub ? z_start + k * (z_face - z_start) / num_sub : z_face;
          double phi_new =
            gk_geometry_mapc2p_toroidal_angle(mapc2p_func, mapc2p_ctx, position_map, x, y, z);
          phi += gk_geometry_mapc2p_wrap(phi_new - phi_raw, 2.0 * M_PI);
          phi_raw = phi_new;
        }
        z = z_face;

        double *deltats_n = (double *)gkyl_array_fetch(
          up->geo_surf[TH_IDX].deltats_nodal, gkyl_range_idx(nrange, cidx)
        );
        deltats_n[0] = phi / dphidy - y;
      }
    }
  }
}

static void
gk_geometry_mapc2p_surface_nodes(const struct mapc2p_nodes *nd, int ia_lo, int ia_hi)
{
  struct gk_geometry *up = nd->up;
  struct gkyl_range *nrange = nd->nrange;
  int dir = nd->dir;
  evalf_t mapc2p_func = nd->mapc2p_func, bfield_func = nd->bfield_func;
  void *mapc2p_ctx = nd->mapc2p_ctx, *bfield_ctx = nd->bfield_ctx;
  struct gkyl_position_map *position_map = nd->position_map;

  //Now project mapc2p and the FD array
  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  enum { X_IDX, Y_IDX, Z_IDX }; // arrangement of cartesian coordinates

  // used for finite differences
  double delta[3];
  gk_geometry_mapc2p_fd_deltas(up, delta);
  double delta_psi = delta[PSI_IDX], delta_alpha = delta[AL_IDX], delta_theta = delta[TH_IDX];
  int modifiers[5] = {0, -1, 1, -2, 2};

  int cidx[3] = {0};
  for (int ia = ia_lo; ia <= ia_hi; ++ia) {
    cidx[AL_IDX] = ia;
    for (int ia_delta = 0; ia_delta < 5; ia_delta++) { // should be <5
      if ((ia == nrange->lower[AL_IDX]) && (up->local.lower[AL_IDX] == up->global.lower[AL_IDX]) &&
          dir == 1 && !up->is_periodic[AL_IDX]) {
        if (ia_delta == 1 || ia_delta == 3) {
          continue; // Want to use one sided stencils at edge.
        }
      } else if ((ia == nrange->upper[AL_IDX]) &&
                 (up->local.upper[AL_IDX] == up->global.upper[AL_IDX]) && dir == 1 &&
                 !up->is_periodic[AL_IDX]) {
        if (ia_delta == 2 || ia_delta == 4) {
          continue; // Want to use one sided stencils at edge.
        }
      } else { // Interior and periodic boundaries.
        if (ia_delta == 3 || ia_delta == 4) {
          continue; //dont do two away
        }
      }
      double alpha_curr = gk_geometry_node_coord_world(
        up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia,
        dir == 1 ? 1 : up->basis.poly_order + 1, dir != 1
      );
      alpha_curr += modifiers[ia_delta] * delta_alpha;
      double alpha_curr_mapped;
      position_map->maps[1](0.0, &alpha_curr, &alpha_curr_mapped, position_map->ctxs[1]);
      alpha_curr = alpha_curr_mapped;

      for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
        int ip_delta_max = 5; // should be 5
        if (ia_delta != 0) {
          ip_delta_max = 1;
        }
        for (int ip_delta = 0; ip_delta < ip_delta_max; ip_delta++) {
          if ((ip == nrange->lower[PSI_IDX]) &&
              (up->local.lower[PSI_IDX] == up->global.lower[PSI_IDX]) && dir == 0 &&
              !up->is_periodic[PSI_IDX]) {
            if (ip_delta == 1 || ip_delta == 3) {
              continue; // Want to use one sided stencils at edge.
            }
          } else if ((ip == nrange->upper[PSI_IDX]) &&
                     (up->local.upper[PSI_IDX] == up->global.upper[PSI_IDX]) && dir == 0 &&
                     !up->is_periodic[PSI_IDX]) {
            if (ip_delta == 2 || ip_delta == 4) {
              continue; // Want to use one sided stencils at edge.
            }
          } else { // Interior and periodic boundaries.
            if (ip_delta == 3 || ip_delta == 4) {
              continue; // Don't do two away.
            }
          }
          double psi_curr = gk_geometry_node_coord_world(
            up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip,
            dir == 0 ? 1 : up->basis.poly_order + 1, dir != 0
          );
          psi_curr += modifiers[ip_delta] * delta_psi;
          double psi_curr_mapped;
          position_map->maps[0](0.0, &psi_curr, &psi_curr_mapped, position_map->ctxs[0]);
          psi_curr = psi_curr_mapped;
          cidx[PSI_IDX] = ip;
          // set node coordinates
          for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
            int it_delta_max = 5; // should be 5
            if (ia_delta != 0 || ip_delta != 0) {
              it_delta_max = 1;
            }
            for (int it_delta = 0; it_delta < it_delta_max; it_delta++) {
              if ((it == nrange->lower[TH_IDX]) &&
                  (up->local.lower[TH_IDX] == up->global.lower[TH_IDX]) && dir == 2 &&
                  !up->is_periodic[TH_IDX]) {
                if (it_delta == 1 || it_delta == 3) {
                  continue; // Want to use one sided stencils at edge.
                }
              } else if ((it == nrange->upper[TH_IDX]) &&
                         (up->local.upper[TH_IDX] == up->global.upper[TH_IDX]) && dir == 2 &&
                         !up->is_periodic[TH_IDX]) {
                if (it_delta == 2 || it_delta == 4) {
                  continue; // Want to use one sided stencils at edge.
                }
              } else { // Interior and periodic boundaries.
                if (it_delta == 3 || it_delta == 4) {
                  continue; // Don't do two away.
                }
              }
              double theta_curr = gk_geometry_node_coord_world(
                up->world_dim, &up->grid, &up->local, &up->global, nrange, 2, it,
                dir == 2 ? 1 : up->basis.poly_order + 1, dir != 2
              );
              theta_curr += modifiers[it_delta] * delta_theta;
              double theta_curr_mapped;
              position_map->maps[2](0.0, &theta_curr, &theta_curr_mapped, position_map->ctxs[2]);
              theta_curr = theta_curr_mapped;

              cidx[TH_IDX] = it;
              int lidx = 0;
              if (ip_delta != 0) {
                lidx = 3 + 3 * (ip_delta - 1);
              }
              if (ia_delta != 0) {
                lidx = 15 + 3 * (ia_delta - 1);
              }
              if (it_delta != 0) {
                lidx = 27 + 3 * (it_delta - 1);
              }

              double *mc2p_fd_n = (double *)gkyl_array_fetch(
                up->geo_surf[dir].mc2p_nodal_fd, gkyl_range_idx(nrange, cidx)
              );
              double *mc2p_n = (double *)gkyl_array_fetch(
                up->geo_surf[dir].mc2p_nodal, gkyl_range_idx(nrange, cidx)
              );
              double *bmag_n = (double *)gkyl_array_fetch(
                up->geo_surf[dir].bmag_nodal, gkyl_range_idx(nrange, cidx)
              );
              double *bhat_fd_n = (double *)gkyl_array_fetch(
                up->geo_surf[dir].b_i_nodal_fd, gkyl_range_idx(nrange, cidx)
              );

              double xyz[3] = {psi_curr, alpha_curr, theta_curr};
              double XYZ[3] = {0.};
              double B[3] = {0.};
              mapc2p_func(0.0, xyz, XYZ, mapc2p_ctx);
              bfield_func(0.0, xyz, B, bfield_ctx);

              mc2p_fd_n[lidx + X_IDX] = XYZ[X_IDX];
              mc2p_fd_n[lidx + Y_IDX] = XYZ[Y_IDX];
              mc2p_fd_n[lidx + Z_IDX] = XYZ[Z_IDX];

              double bmag = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
              bhat_fd_n[lidx + X_IDX] = B[X_IDX] / bmag;
              bhat_fd_n[lidx + Y_IDX] = B[Y_IDX] / bmag;
              bhat_fd_n[lidx + Z_IDX] = B[Z_IDX] / bmag;

              if (ip_delta == 0 && ia_delta == 0 && it_delta == 0) {
                mc2p_n[X_IDX] = XYZ[X_IDX];
                mc2p_n[Y_IDX] = XYZ[Y_IDX];
                mc2p_n[Z_IDX] = XYZ[Z_IDX];
                bmag_n[0] = bmag;
              }
            }
          }
        }
      }
    }
  }
}

static void
gk_geometry_mapc2p_advance_surface(const struct mapc2p_nodes *nd, double dzc[3], bool calc_deltats)
{
  struct gk_geometry *up = nd->up;
  struct gkyl_range *nrange = nd->nrange;
  int dir = nd->dir;
  gk_geometry_mapc2p_fd_deltas(up, dzc);
  mapc2p_nodes_run(nd, gk_geometry_mapc2p_surface_nodes);

  if (calc_deltats) {
    mapc2p_nodes_run(nd, gk_geometry_mapc2p_deltats_nodes);
  }

  // Now calculate the metrics.
  struct gkyl_calc_metric *mcalc = gkyl_calc_metric_new(
    &up->basis, &up->grid, &up->global, &up->global_ext, &up->local, &up->local_ext, false, false
  );
  gkyl_calc_metric_advance_surface(mcalc, dir, up);
  gkyl_calc_metric_release(mcalc);
  gk_geometry_surf_calc_expansions(up, dir, *nrange);
}

struct gk_geometry *
gk_geometry_mapc2p_init(struct gkyl_gk_geometry_inp *geometry_inp, bool optimize_map)
{
  struct gk_geometry *up = gkyl_malloc(sizeof(struct gk_geometry));
  up->has_dxdz_grad = false;
  up->world_dim = geometry_inp->grid.ndim;
  up->geometry_id = geometry_inp->geometry_id;
  up->basis = geometry_inp->geo_basis;
  up->local = geometry_inp->geo_local;
  up->local_ext = geometry_inp->geo_local_ext;
  up->global = geometry_inp->geo_global;
  up->global_ext = geometry_inp->geo_global_ext;
  up->grid = geometry_inp->geo_grid;

  up->geqdsk_sign_convention = 0;
  up->half_domain = 0;

  for (int d = 0; d < 3; d++) {
    up->is_periodic[d] = geometry_inp->geo_is_periodic[d];
  }
  up->has_LCFS = geometry_inp->has_LCFS;
  if (up->has_LCFS) {
    up->x_LCFS = geometry_inp->x_LCFS;
    // Check that the split happens within the domain.
    assert((up->grid.lower[0] <= up->x_LCFS) && (up->x_LCFS <= up->grid.upper[0]));
    // Check that the split happens at a cell boundary;
    double needint = (up->x_LCFS - up->grid.lower[0]) / up->grid.dx[0];
    double rem_floor = fabs(needint - floor(needint));
    double rem_ceil = fabs(needint - ceil(needint));
    if (rem_floor < 1.0e-12) {
      up->idx_LCFS_lo = (int)floor(needint);
    } else if (rem_ceil < 1.0e-12) {
      up->idx_LCFS_lo = (int)ceil(needint);
    } else {
      fprintf(stderr, "x_LCFS = %.9e must be at a cell boundary.\n", up->x_LCFS);
      assert(false);
    }
  }

  gk_geometry_set_nodal_ranges(up);

  // Initialize surface basis abd allocate surface geo
  gkyl_cart_modal_serendip(&up->surf_basis, up->grid.ndim - 1, up->basis.poly_order);
  up->num_surf_basis = up->surf_basis.num_basis;

  // Allocate nodal and modal arrays for corner, interior, and surface geo
  gk_geometry_corn_alloc_nodal(up);
  gk_geometry_corn_alloc_expansions(up);
  gk_geometry_int_alloc_nodal(up);
  gk_geometry_int_alloc_expansions(up);
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    gk_geometry_surf_alloc_nodal(up, dir);
    gk_geometry_surf_alloc_expansions(up, dir);
  }

  if (optimize_map) {
    gkyl_position_map_optimize(geometry_inp->position_map, up->grid, up->global);
  }

  struct mapc2p_nodes nd = {
    .up = up,
    .mapc2p_func = geometry_inp->mapc2p,
    .mapc2p_ctx = geometry_inp->c2p_ctx,
    .bfield_func = geometry_inp->bfield_func,
    .bfield_ctx = geometry_inp->bfield_ctx,
    .position_map = geometry_inp->position_map,
    .num_threads = mapc2p_num_threads(geometry_inp),
  };
  // calculate mapc2p in cartesian coords at corner nodes for
  // getting cell coordinates (used only for plotting)
  nd.nrange = &up->nrange_corn;
  gk_geometry_mapc2p_advance(&nd);
  // calculate mapc2p in cartesian coords at interior nodes for
  // calculating geo quantity volume expansions
  nd.nrange = &up->nrange_int;
  gk_geometry_mapc2p_advance_interior(&nd, up->dzc);
  // calculate mapc2p in cartesian coords at surfaces
  for (int dir = 0; dir < up->grid.ndim; dir++) {
    nd.nrange = &up->nrange_surf[dir];
    nd.dir = dir;
    gk_geometry_mapc2p_advance_surface(&nd, up->dzc, dir == 2 && geometry_inp->calc_deltats_mapc2p);
  }

  // Store metadata for I/O.
  struct gkyl_msgpack_map_elem io_meta_basic[] = {
    {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->geometry_id},
  };
  up->io_meta_basic_len = sizeof(io_meta_basic) / sizeof(io_meta_basic[0]);
  up->io_meta_basic = gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, io_meta_basic);

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->ref_count = gkyl_ref_count_init(gkyl_gk_geometry_free);
  up->on_dev = up; // CPU eqn obj points to itself

  return up;
}

struct gk_geometry *
gkyl_gk_geometry_mapc2p_new(struct gkyl_gk_geometry_inp *geometry_inp)
{
  struct gk_geometry *gk_geom_3d;
  struct gk_geometry *gk_geom;

  // First construct the uniform 3d geometry
  gk_geom_3d = gk_geometry_mapc2p_init(geometry_inp, true);
  if (geometry_inp->position_map->id == GKYL_PMAP_CONSTANT_DB_POLYNOMIAL ||
      geometry_inp->position_map->id == GKYL_PMAP_CONSTANT_DB_NUMERIC) {
    // The array mc2nu is computed using the uniform geometry, so we need to deflate it
    // Must deflate the 3D uniform geometry in order for the allgather to work
    if (geometry_inp->grid.ndim < 3) {
      gk_geom = gkyl_gk_geometry_deflate(gk_geom_3d, geometry_inp);
    } else {
      gk_geom = gkyl_gk_geometry_acquire(gk_geom_3d);
    }

    gkyl_position_map_set_bmag(
      geometry_inp->position_map, geometry_inp->comm, gk_geom->geo_int.bmag
    );

    gkyl_gk_geometry_release(gk_geom_3d); // release temporary 3d geometry
    gkyl_gk_geometry_release(gk_geom); // release 3d geometry

    // Construct the non-uniform grid
    gk_geom_3d = gk_geometry_mapc2p_init(geometry_inp, true);
  }
  return gk_geom_3d;
}
