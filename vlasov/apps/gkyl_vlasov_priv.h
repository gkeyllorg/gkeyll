// Private header for use in Vlasov app: do not include in user-facing
// header files!
#pragma once

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

#include <stc/cstr.h>

// App-level dependencies; the field and species private headers below carry
// the dependencies of their own layers.
#include <gkyl_dg_array_mask.h>
#include <gkyl_alloc.h>
#include <gkyl_app_priv.h>
#include <gkyl_app_topology.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_resistive_layer.h>
#include <gkyl_eval_on_quad_nodes.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_dynvec.h>
#include <gkyl_elem_type.h>
#include <gkyl_eqn_type.h>
#include <gkyl_evalf_def.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_gr_stationary_cons.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_wave_geom.h>

// The field and species objects and their private APIs.
#include <gkyl_vlasov_field_priv.h>
#include <gkyl_vlasov_species_priv.h>

// Definitions of private structs and APIs attached to these objects
// for use in Vlasov app.

// Version of the layout of the restart files of the staggered split: 3, the acceleration form of
// the force of the last transport step (gkyl_dg_calc_fluid_em_coupling_transport_force) and the
// share its stages took back with its change over the step, [P (3), W, D (3)]
// (GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE). Layout 2 held [P (3), W] and three energy books;
// earlier files (no version) the change of momentum over that step and the share the source step
// predicted. The next step can use neither.
#define VLASOV_OP_SPLIT_LAYOUT 3

// Number of energy books of the staggered split (vm_fluid_em_coupling energy_books).
#define VLASOV_OP_SPLIT_NUM_BOOKS 5

// Meta-data for IO
struct vlasov_output_meta {
  int frame; // frame number
  double stime; // output time
  int poly_order; // polynomial order
  const char *basis_type; // name of basis functions (write)
  char basis_type_nm[64]; // name of basis functions (read)
  // Step of the last update of the staggered operator split, and the step the last update
  // suggested, so a restart continues as the uninterrupted run. Each is written when nonzero.
  double dt_prev, dt_suggested;
  // Energy books of the split (written when has_split_energy): what the source steps, the step
  // changes, the limiters and the share in the transport and in the source steps added to the
  // energy of the staggered state since t = 0 (vm_fluid_em_coupling energy_books).
  bool has_split_energy;
  double split_energy[VLASOV_OP_SPLIT_NUM_BOOKS];
  // Layout of the restart files of the staggered split (written with them; 0 when absent): the
  // version VLASOV_OP_SPLIT_LAYOUT of the meaning of their force and share.
  int split_layout;
  // The fluids and field of the frame are the staggered state, not the time-centred one: the
  // source step of its output found no solution at a node (written when true).
  bool is_staggered;
  // Phase-space split of a hybrid basis (written when num_vdim > 0): the distribution file of a
  // PKPM species holds PKPM_DIST_NUM_BLOCKS blocks, whose component count alone does not determine it.
  int num_cdim, num_vdim;
};

// Largest numbers of node sets of the geometry of the map and of node geometries that the DG
// solvers of an app ask for (a node geometry for each species, the field and the field direction
// of the PKPM species at most).
#define VM_GEOM_MAX_DG_GEOM 8
#define VM_GEOM_MAX_NODE_GEOM (GKYL_MAX_SPECIES + 2)

// What a DG solver asks of the geometry of the app (vm_geom_node_geom_acquire): its nodes, the
// source of the map, and the options of gkyl_dg_node_geom_inp that depend on the solver.
struct vm_geom_node_geom_inp {
  int nquad; // Gauss-Legendre nodes per direction in the volume.
  int nquad_surf; // Gauss-Legendre nodes per direction of a face (0: nquad).
  // Gauss-Lobatto nodes per direction of the curl form of J e^i of the geometry of the map.
  int ncurl;
  // Whether the geometry is that of the map of the app (gkyl_dg_geom: the mapping mapc2p, or the
  // identity without one); otherwise it is that of the position map.
  bool use_map_geom;
  // Without the geometry of the map: whether the terms of the map carry the Jacobian of the
  // position map (otherwise the kernels of the solver take it themselves).
  bool with_pos_jacob;
  // The members of the same name of gkyl_dg_node_geom_inp.
  evalf_t metric_func;
  void *metric_ctx;
  struct gkyl_dg_array_mask *mask;
  bool with_center;
  bool map_with_sqrt_det;
  bool with_fluid_terms;
};

// geometry data
struct vm_geom {
  // Geometry of the grid for the DG solvers of the app, built when a solver first asks for it and
  // shared by the solvers that ask for the same one (each holds a reference): the geometry of the
  // map of the app at a set of nodes (vm_geom_dg_geom_acquire), and the node geometry the kernels
  // read, with the input each was made from (vm_geom_node_geom_acquire).
  int num_dg_geom;
  struct gkyl_dg_geom *dg_geom[VM_GEOM_MAX_DG_GEOM];
  int dg_geom_nodes[VM_GEOM_MAX_DG_GEOM][3]; // [nquad, nquad_surf, ncurl] of each.
  int num_node_geom;
  struct gkyl_dg_node_geom *node_geom[VM_GEOM_MAX_NODE_GEOM];
  struct vm_geom_node_geom_inp node_geom_inp[VM_GEOM_MAX_NODE_GEOM];
  const struct gkyl_gr_spacetime *spacetime; // Spacetime of the app (0 for none).
  // With spacetime.use_excision (0 without): the mask of the live cells over the extended
  // range, and the same as a host array, 1 in a live cell and 0 in an excised one. A cell of the
  // grid is excised when its center lies in the excision region of the spacetime; the ghost
  // cells beyond the edges of the grid are live, so that an edge keeps its boundary condition.
  struct gkyl_dg_array_mask *excision_mask;
  struct gkyl_array *excision_live;
  // excision_live on the device of the app (the host array itself without a device): the weight
  // of a cell in the integrated diagnostics.
  struct gkyl_array *excision_live_dev;
  // The rim of the excised cells, those with a live cell of the grid across one of their faces: a
  // host array, 1 in a cell of the rim and 0 elsewhere. The surface of the excised cells is a
  // boundary, and the cells of the rim are its ghost cells: they keep the geometry of the
  // spacetime, and with a fixed-function boundary condition the state they start with.
  struct gkyl_array *excision_rim;
  // Mask of the cells with the geometry of the spacetime: the live cells and those of the rim.
  struct gkyl_dg_array_mask *excision_geom_mask;
  // The chart of the app in flat space: context of the geometry at the nodes of the excised
  // cells beyond the rim.
  struct gkyl_chart_metric_ctx chart_ctx_excised;
  enum gkyl_chart_kind chart; // Chart of the app.
  double chart_param; // Parameter of the chart of the app.
  int theta_pole_lo[GKYL_MAX_CDIM]; // (lower bound) Determines if the theta pole BC is being used
  int theta_pole_up[GKYL_MAX_CDIM]; // (upper bound) Determines if the theta pole BC is being used

  // Geometry needed for GR-DG-Maxwells
  bool has_gr_fields; // Boolean for determining if we have fields for GR-DG-Maxwells
  bool has_gr_em_triad_coupling; // Boolean for GR-DG-Maxwell coupled to triad species
  struct gkyl_surf_and_vol_node_arrays *lapse; // lapse scalar (ADM \alpha)
  struct gkyl_surf_and_vol_node_arrays
    *shift; // shift vector - contravariant radial component (ADM \beta^r)
  struct gkyl_surf_and_vol_node_arrays *geom_factor_con; // contravariant geometric source factors
  struct gkyl_surf_and_vol_node_arrays *h_ij; // Spatial metric, covariant components, h_ij
  struct gkyl_surf_and_vol_node_arrays *h_ij_inv; // Spatial metric, contravariant components, h^ij
  struct gkyl_surf_and_vol_node_arrays
    *det_h; // Square root of the spatial determinant from Jc = sqrt(det(h_ij))
  struct gkyl_surf_and_vol_node_arrays *vierb_cov; // Covariant vierbein components
  struct gkyl_surf_and_vol_node_arrays *vierb_con; // Contravariant vierbein components

  // Metric of the GR geometry at a physical position, in the values of struct
  // gkyl_gr_metric_point, and its context (the metric_func of gkyl_dg_node_geom): that of the
  // spacetime of the app in its chart (flat space without a spacetime), with a spacetime or GR
  // fields; 0 otherwise.
  evalf_t metric_func;
  void *metric_ctx;
  struct gkyl_gr_spacetime_eval_ctx spacetime_ctx; // Context of the metric of the spacetime.
  // Chart and spacetime of the app: context of the metric of the spacetime in the chart.
  struct gkyl_chart_metric_ctx chart_ctx;
  // The chart of the app in flat space, without a rotation of the frame: context of the metric of
  // a Newtonian fluid in the chart.
  struct gkyl_chart_metric_ctx chart_ctx_flat;

  // Geometry copy for initialization (for GPU only)
  struct gkyl_surf_and_vol_node_arrays *lapse_init; // lapse scalar (ADM \alpha)
  struct gkyl_surf_and_vol_node_arrays
    *shift_init; // shift vector - contravariant radial component (ADM \beta^r)
  struct gkyl_surf_and_vol_node_arrays
    *geom_factor_con_init; // contravariant geometric source factors
  struct gkyl_surf_and_vol_node_arrays *h_ij_init; // Spatial metric, covariant components, h_ij
  struct gkyl_surf_and_vol_node_arrays
    *h_ij_inv_init; // Spatial metric, contravariant components, h^ij
  struct gkyl_surf_and_vol_node_arrays
    *det_h_init; // Square root of the spatial determinant from Jc = sqrt(det(h_ij))
  struct gkyl_surf_and_vol_node_arrays *vierb_cov_init; // Covariant vierbein components
  struct gkyl_surf_and_vol_node_arrays *vierb_con_init; // Contravariant vierbein components
};

// Species whose densities couple explicitly to a field, and the square of the rate each sets per
// unit density: omega^2 is the sum over them of the weight times the cell average of the physical
// density (see vlasov_species_accumulate_omega_sq), and the time-step resolves it.
struct vlasov_rate_list {
  int num; // number of species
  int idx[GKYL_MAX_SPECIES]; // their indices in app->species
  double weight[GKYL_MAX_SPECIES]; // per unit number density (kinetic) or mass density (fluid)
};

// Implicit fluid-EM coupling data: the fluid-bearing species, gathered in
// declaration order at construction.
struct vm_fluid_em_coupling {
  // The source step of the split that update_func takes (vm_fluid_em_coupling_update): from the
  // midpoint of the transport step before, step_dt_old (0 at the start of a run), to that of the
  // one after, step_dt_new; step_is_sync for the step of the output.
  double step_dt_old, step_dt_new;
  bool step_is_sync;
  // Nodes whose solve did not take the whole step, over the source steps of the run (collisions
  // among relativistic species).
  long num_solve_failed;
  // Energy books of the split (vlasov_op_split_calc_energy), kept when every species of the solve
  // has an energy (energy_local_func). The energy E_s of the solve is that of the fluids of the
  // solve and of the evolved Maxwell field, as their integrated diagnostics compute it.
  // energy_books: what the updates since t = 0 added to E_s of the staggered state, [source steps
  // (without the work of the share), the kicks of the source steps (the change of the energy of the
  // offsets of the staggered state when the step changes, and that of the isentropic kicks of
  // relativistic species, rep), limiters after the source steps, the work the stages of the
  // transport steps took with the share (-dt int W), the work of the impulse of the share in the
  // source steps at their flows (wshare)]: the last two differ by the change of the flows over a
  // step, the work of the share that the split does not match. energy_stag and energy_osc: E_s of
  // the staggered state and its excess over that of the synchronized state, at the last
  // synchronization. rep: the work of the kicks of the last source step less that of the offsets
  // at the time-centred flows (gkyl_dg_calc_fluid_em_coupling_step); wshare: the work of the share
  // in its solve; rep_avg: the cell averages of the integral of either (NULL without the books).
  bool has_energy;
  double energy_books[VLASOV_OP_SPLIT_NUM_BOOKS];
  struct gkyl_array *rep, *wshare, *rep_avg;
  double energy_stag, energy_osc;
  // [E_s staggered, E_s oscillation, energy_books (VLASOV_OP_SPLIT_NUM_BOOKS)]
  gkyl_dynvec energy_diag;
  bool is_first_energy_write_call;
  int num_fluid; // number of gathered fluid-bearing species
  struct vlasov_species *species[GKYL_MAX_SPECIES]; // gathered species, in declaration order
  double qbym[GKYL_MAX_SPECIES]; // charge/mass ratio for each gathered species
  // heat capacity per particle c of each gathered species, e = c n T: 1/(gas_gamma - 1) of an Euler
  // fluid, 3/2 for the others (the solve takes the temperatures of the equations of state)
  double cv[GKYL_MAX_SPECIES];
  // The solver. It holds the arrays of the solve that are the same in every step: the applied
  // acceleration of each species (Maxwell: accel_zero; Poisson: the gravitational acceleration
  // of the field), the external fields and the applied current at the nodes, curl_current, the
  // resistive layer and the Jacobian of the grid at the nodes, which the fluid states carry, and
  // the Maxwell field and curl_current.
  struct gkyl_dg_calc_fluid_em_coupling *slvr;

  // Currents of the solve besides the species': the applied current and the effective current
  // -eps0 c^2 curl B of Ampere's law, whose E advances only in the source step.
  struct gkyl_array *curl_rhs; // Maxwell right-hand side of the field at the start of the source step
  struct gkyl_array *curl_current; // -eps0 * (E rows of curl_rhs)
  // With the energy books: the part of curl_current of the Maxwell right-hand side (the curl of B
  // and the upwind flux, without the kinetic currents), whose work is the exchange of E with B
  // that the transport step completes (vm_fluid_em_coupling_curl_work_local), the time mean of E
  // over the solve at which it does that work (gkyl_dg_calc_fluid_em_coupling_step), and a
  // scratch array shaped as the field (NULL otherwise).
  struct gkyl_array *curl_em, *em_mean, *em_work;

  // The functions of position and time of the solve at its nodes (the Gauss-Legendre nodes of
  // each cell), sampled and not projected: the external fields [E, B] and the applied current of
  // the field, zero where the field has none (the Poisson and the static Maxwell field take no
  // applied current). A time-dependent function is sampled at the time of every source step, any
  // other once, at t = 0. The host arrays are those of the sampling (the same arrays on CPUs).
  struct gkyl_array *ext_em_nodal, *ext_em_nodal_host;
  struct gkyl_array *app_current_nodal, *app_current_nodal_host;
  struct gkyl_eval_on_quad_nodes *ext_em_eval; // NULL without external fields
  struct gkyl_eval_on_quad_nodes *app_current_eval; // NULL without an applied current
  struct gkyl_array *em_solve; // field the solve advances: the evolved Maxwell field (NULL otherwise)
  // Resistive layer of the solve, the damping rate of E at the nodes (the field's; NULL without a
  // layer and for a static field).
  const struct gkyl_array *sigma;
  // The solve applies no body force: the applied acceleration of a species is in the RHS of the
  // transport step, with the pressure gradient it may balance (in the solve it would be unbalanced
  // and drive the plasma oscillation). The zero acceleration the solver reads for every species.
  struct gkyl_array *accel_zero;
  // Collisions with static species in the solve: for the species without static partners, an
  // array of zeros for the coefficients and a scratch array for the time averages (NULL if no
  // species of the solve has static partners).
  struct gkyl_array *fric_zero, *fric_avg_scratch;
  // the zero field of the solve of a run without a field (NULL otherwise)
  struct gkyl_array *em_null;

  // Staggered states (fluids, field): those at the start of an update while it runs (for a
  // transport step that takes less than planned), and those kept while the app holds the
  // synchronized ones.
  struct gkyl_array *fluid_stag[GKYL_MAX_SPECIES];
  struct gkyl_array *em_stag;

  // The force of the transport step, which the source step of the split takes in its solve and
  // gives back as the offsets of the staggered state (gkyl_dg_calc_fluid_em_coupling_step): the
  // mean force of the last transport step on each species (expansions [Fx, Fy, Fz]) without what
  // it gave back, of the trial step for the start of a run; has_force once it is set (after a
  // transport step, or read with the staggered state). fluid_old: the fluids at the start of a
  // transport step.
  bool has_force;
  struct gkyl_array *transport_force[GKYL_MAX_SPECIES];
  struct gkyl_array *fluid_old[GKYL_MAX_SPECIES];
  // Collisions among the species in the solve (vm_coll_exchange.is_in_source), or with static
  // species (has_share either way): the friction then meets the pressure gradient, which is in the
  // transport step, through a share of the force of the transport step that the solve takes and
  // the transport step gives back (gkyl_fluid_em_coupling_coll_node.h).
  bool has_coll, has_share;
  // The share the last transport step took back and its work per unit time (expansions [Px, Py, Pz,
  // W], W = P . u at the velocities of its stages), the input of the source step after it, and that
  // share at the start of an update (the input of a repeated source step). coll_proj: the projector
  // of the share of the last source step at the nodes (num_fluid values per node), which the stages
  // of the transport step after it apply to their acceleration force (is_stage_share during that
  // step; gkyl_dg_calc_fluid_em_coupling_stage_share).
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES];
  struct gkyl_array *coll_share_old[GKYL_MAX_SPECIES];
  struct gkyl_array *coll_proj[GKYL_MAX_SPECIES];
  bool is_stage_share;

  // Ten-moment species: the state at the start of the solve of a source step, from which the
  // sources of the pressure tensor at the nodes complete the step of the second moment after the
  // solve (gkyl_dg_calc_ten_moment_vars_pressure_source); NULL for the other species.
  struct gkyl_array *ten_moment_old[GKYL_MAX_SPECIES];

  // Further iterations of the collisions in the source step, among the species and with static
  // species (source_iters of the exchange where the source step takes them, else 1), with the
  // rates of the time-centred state: the fluids and the field at the start of its solve
  // (allocated for num_iters > 1).
  int num_iters;
  struct gkyl_array *fluid_iter[GKYL_MAX_SPECIES];
  struct gkyl_array *em_iter;

  // Ghost current (1x periodic; allocated with it): the fluids and the field at the start of a
  // source step, and the solve of the step (with or without the ghost current of the fluids).
  struct gkyl_array *fluid_ghost[GKYL_MAX_SPECIES];
  struct gkyl_array *em_ghost;
  // the uniform current along x of unit strength, as the field carries it (with the position-map
  // Jacobian)
  struct gkyl_array *ghost_unit;
  void (*advance_func)(
    struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt,
    struct gkyl_array *fluids[GKYL_MAX_SPECIES]
  );

  // Kinetic species of a hybrid run: with the Maxwell field their current at the start of a
  // source step is a known current of the step (a leapfrog with the transport step, which moves
  // them with the E of the source step). Static fluid species that carry a momentum are in the
  // list too: the current of their fixed state is a known one.
  int num_kinetic; // number of kinetic species and static fluid species
  struct vlasov_species *kinetic[GKYL_MAX_SPECIES]; // those species, in declaration order

  // Step bound of the densities that couple explicitly to the field, omega dt <= cfl_frac with
  // omega^2 the largest over the cells. Maxwell: the charged kinetic species with q^2/(epsilon0 m),
  // the plasma frequency (the fluids are implicit in the source step; a static field takes no
  // current, so none). Poisson: every species with a nonzero rate_sq_weight of the potentials, the
  // plasma frequency and the Jeans rate (see fluid_em_coupling_dt_rate).
  struct vlasov_rate_list rates;
  struct gkyl_array *omega_sq; // per cell: the sum of the squares of the rates
  struct gkyl_array *dens_avg; // per cell: the average density of a species (buffer)
  double *omega_sq_max; // maximum of omega_sq over the local range
  // Largest step of the explicit coupling (DBL_MAX without such species).
  double (*src_dt_func)(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em);

  // The source step and the field part of the staggered state, by field type. Maxwell: the solve
  // advances the fluids and E, and the staggered state holds the field. Poisson: the kick, in
  // which the fluids take the forces of the potentials solved from the present densities (which
  // the kick does not change), so the staggered state holds no field.
  void (*update_func)(
    struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double tcurr, double dt
  );
  void (*save_field_func)(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em);
  void (*restore_field_func)(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em);
};

// Vlasov object: used as opaque pointer in user code
struct gkyl_vlasov_app {
  char name[128]; // name of app
  struct gkyl_job_pool *job_pool; // Job pool

  int cdim, vdim; // conf, velocity space dimensions
  int poly_order; // polynomial order
  double tcurr; // current time
  double cfl; // CFL number

  bool use_gpu; // should we use GPU (if present)

  int num_periodic_dir; // number of periodic directions
  int periodic_dirs[3]; // list of periodic directions
  struct gkyl_topology_dir topology[GKYL_MAX_CDIM]; // Kind of each edge of the grid.
  // Boundary condition of the field on each edge: that of the input on a physical edge, the one
  // the topology sets elsewhere.
  enum gkyl_field_bc_type field_bc[GKYL_MAX_CDIM][2];

  struct gkyl_rect_grid grid; // config-space grid
  struct gkyl_range local, local_ext; // local, local-ext conf-space ranges
  struct gkyl_range global, global_ext; // global, global-ext conf-space ranges
  // To simplify BC application, store local skin and ghost ranges
  struct gkyl_range lower_skin[GKYL_MAX_DIM];
  struct gkyl_range lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range upper_skin[GKYL_MAX_DIM];
  struct gkyl_range upper_ghost[GKYL_MAX_DIM];

  struct gkyl_basis basis; // Configuration-space basis.
  struct gkyl_basis *basis_on_dev; // Pointer to configuration-space basis on device.

  struct gkyl_rect_decomp *decomp; // decomposition object
  struct gkyl_comm *comm; // communicator object for conf-space arrays

  bool has_mapc2p; // flag to indicate if we have mapc2p
  void *c2p_ctx; // context for mapc2p function
  // pointer to mapc2p function
  void (*mapc2p)(double t, const double *xc, double *xp, void *ctx);

  struct gkyl_wave_geom *geom; // geometry for the species and field solvers (p=1 only)
  struct gkyl_wave_geom *geom_ho; // host copy of geom, read by the setup on the host

  struct gkyl_vlasov_position_map *
    pos_map; // Configuration-space mapping object (owns all position map arrays); shared by all species.
  // The Jacobian of the grid at the (p + 1)^cdim Gauss-Legendre nodes of each cell (in the order
  // of gkyl_dg_conf_nodal), which the fluid states, the states of the PKPM species and the Maxwell
  // field carry: that of the position map, or on the mapping mapc2p the node values of the
  // projection of the Jacobian of the map of the geometry of the app at those nodes
  // (gkyl_dg_geom_proj_jac_nodal; NULL without fluid or PKPM species). jacob_inv_nodes: its
  // reciprocal at the nodes (a state over the Jacobian is the expansion through the node values
  // of the state times it). The _host arrays are their host copies (the arrays themselves
  // without a device). jacob_inv_avg: the reciprocal of its cell average, one value per cell.
  struct gkyl_array *jacob_nodes;
  struct gkyl_array *jacob_nodes_host;
  struct gkyl_array *jacob_inv_nodes;
  struct gkyl_array *jacob_inv_nodes_host;
  struct gkyl_array *jacob_inv_avg;

  bool has_field; // has field
  struct vm_field *field; // pointer to field object (its dispatch methods are
    // set by vlasov_field_new; callers use vlasov_field_*).

  // geometry data
  struct vm_geom *vm_geom;

  // Species data: one array of species containers in input order.
  int num_species; // Total number of species (kinetic + fluid).
  struct vlasov_species *species; // Species containers.

  // Momentum-carrying fluids with the Maxwell field: fully explicit coupling in the SSP-RK3
  // stages instead of the implicit fluid-EM coupling of the staggered operator split.
  bool use_explicit_sources;

  bool has_fluid_em_coupling; // Boolean for if there is implicit fluid-EM coupling
  struct vm_fluid_em_coupling *fl_em; // fluid-EM coupling data

  // Staggered operator split: between updates the source-updated state (fluids, E) lags tcurr by
  // half the last step. Output and diagnostics synchronize it (vlasov_op_split_sync) and the next
  // update restores the staggered state.
  double op_split_dt_prev; // step taken by the previous operator-split update (0: none yet)
  bool op_split_synced; // the fluids and the field hold the synchronized state
  // the source step of the synchronization found no solution: the fluids and the field hold the
  // staggered state in place of the synchronized one (frames flag it, is_staggered)
  bool op_split_sync_failed;

  // Step suggested by the previous update (0: none yet). Every frame stores it and a restart
  // reads it back, and gkyl_vlasov_update takes no larger step, so that a restart continues as
  // the uninterrupted run.
  double dt_suggested;

  // Boolean for implicit operators of the species in the RK3 stages (BGK collisions,
  // temperature sources)
  bool has_implicit_species_ops;

  // Sources of a Maxwell field that are explicit in the stages (every current and the resistive
  // layer, without the implicit fluid-EM coupling): the plasma frequency squared of all species in
  // each cell, for the rate of the source in the time-step of each fluid, and the time-step that
  // resolves it and the layer, computed every stage by src_dt_func. A static field does not
  // respond: src_omega_p_sq stays zero, there is no bound and the other members are unset. With
  // the coupling or another field all are unset.
  double (*src_dt_func)(
    gkyl_vlasov_app *app, int stage, const struct gkyl_array *fin[],
    const struct gkyl_array *fluidin[]
  );
  struct gkyl_array *src_omega_p_sq; // per cell: sum over the species of q^2 n / (eps0 m)
  struct gkyl_array *src_omega_p_sq_kin; // its part of the kinetic species, from the first stage
  struct gkyl_array *src_rho_avg; // per cell: average density of a species (buffer)
  double *src_omega_p_sq_max; // maximum of src_omega_p_sq over the local range
  // the charged kinetic species (weight q^2/(eps0 m)) and charged momentum-carrying fluid aspects
  // (weight (q/m)^2/eps0 per unit mass density)
  struct vlasov_rate_list src_rate_kinetic, src_rate_fluid;

  // Held backgrounds (captured in gkyl_vlasov_app_apply_ic).
  bool has_background; // some species is held about a background

  // PKPM species.
  bool has_pkpm; // some species is a PKPM species
  int num_pkpm_species; // number of PKPM species
  struct vlasov_species *pkpm_species[GKYL_MAX_SPECIES]; // the PKPM species, in the order of the app
  struct gkyl_dg_conf_nodal
    *conf_nodal; // conversions to and from the configuration-nodal, velocity-modal form
  // Cross-species momentum and energy exchange of the species with a fluid aspect.
  struct vm_coll_exchange coll_exchange;
  // Fluid species with an implicit temperature source, in the order of the app.
  int num_fluid_temp_source_implicit;
  struct vlasov_species *fluid_temp_source_implicit[GKYL_MAX_SPECIES];
  // PKPM species, an exchange or an implicit fluid temperature source: vm_coll_stage_advance runs
  // in every stage
  bool has_coll_stage;

  // pointer to function that takes a single-step of simulation
  struct gkyl_update_status (*update_func)(gkyl_vlasov_app *app, double dt0);

  struct gkyl_vlasov_stat stat; // statistics
};

// Take a single forward Euler step of the Vlasov-Maxwell system
// with the suggested time-step dt. Also supports just Maxwell's equations
// and fluid equations (Euler's) with potential Vlasov-fluid coupling.
// 'stage' is the SSP-RK3 stage (1, 2 or 3) the step belongs to. The stage
// distributions fin[] are not const (the signature of calc_self_moms_func): a
// PKPM species projects its first-harmonic blocks onto the plane perpendicular
// to the stage's b in place; no other species modifies them.
void vlasov_forward_euler(
  gkyl_vlasov_app *app, int stage, double tcurr, double dt, struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *fout[],
  struct gkyl_array *fluidout[], struct gkyl_array *emout, struct gkyl_update_status *st
);

// The right-hand sides of a forward-Euler stage before the sources: the
// time-dependent inputs at tcurr, the field update (the Maxwell right-hand side into emout, or the
// potentials), the staging phases of the species and their right-hand sides into fout and
// fluidout. Returns the smallest stable time-step of the field, its explicit sources and the
// species.
double vlasov_stage_rhs(
  gkyl_vlasov_app *app, int stage, double tcurr, struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *fout[],
  struct gkyl_array *fluidout[], struct gkyl_array *emout
);

// No explicit source of a Maxwell field: no bound on the time-step (assigned to the app's
// src_dt_func).
double vlasov_src_dt_none(
  gkyl_vlasov_app *app, int stage, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[]
);

// Explicit sources of a Maxwell field: the plasma frequency squared of all species in each cell,
// the sum of q^2 n / (eps0 m) with the cell averages of the densities, into app->src_omega_p_sq.
// Kinetic species enter with their densities at the start of the step (computed at stage 1),
// fluid and PKPM species with those of the stage. With the cyclotron frequency of a fluid it
// bounds the frequencies of its source (see gkyl_dg_calc_fluid_vars_em_source), which enters the
// time-step of the fluid. Returns the time-step of the field's own sources: the eigenvalues of
// dE/dt = -sigma E - J/eps0, dJ/dt = eps0 omega_p^2 E are no larger than max(omega_p, sigma), so
// dt = cfl / max(omega_p, sigma) over the local range (sigma: the resistive layer).
double vlasov_src_dt_explicit(
  gkyl_vlasov_app *app, int stage, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[]
);

// The implicit operators of SSP-RK3 stage 'stage' (1, 2 or 3), applied to the
// stage state after the explicit part of the stage, its BCs and the stage
// combination: implicit BGK collisions and implicit temperature sources, one
// backward-Euler step of both over the share of dt the stage adds to its state
// (dt, dt/4, 2 dt/3); for the species with a fluid aspect also the momentum and energy exchange
// between them. The boundary conditions after the implicit step are those of the stage, at time
// tstage. A no-op without implicit operators, PKPM species and such an exchange.
void vlasov_stage_implicit(gkyl_vlasov_app *app, int stage, double tstage, double dt);

// Take a single time-step of the staggered operator split: one implicit fluid-EM source step over
// the interval between the midpoints of consecutive transport steps, and the SSP-RK3 transport step.
struct gkyl_update_status vlasov_update_op_split(gkyl_vlasov_app *app, double dt0);

// Staggered split: advance the source-updated state (fluids, E) by the half source step it lags
// tcurr, with the limiters as after the source step of an update, keeping the staggered state
// for the next update. A no-op when there is no implicit
// fluid-EM coupling, when already synchronized, and before the first update.
void vlasov_op_split_sync(gkyl_vlasov_app *app);

// Staggered split: restore the staggered state saved by vlasov_op_split_sync (no-op if not
// synchronized).
void vlasov_op_split_unsync(gkyl_vlasov_app *app);

// Staggered split: write the staggered field of a frame (<app>-field_restart_<frame>.gkyl), as the
// stepper holds it, for a restart. A no-op when there is no implicit fluid-EM coupling.
void vlasov_op_split_write_field(gkyl_vlasov_app *app, double tm, int frame);

// Staggered split: write the staggered fluid state of a species of a frame
// (<app>-<species>_restart_<frame>.gkyl). A no-op for a species the source step does not advance.
void vlasov_op_split_write_species(
  gkyl_vlasov_app *app, const struct vlasov_species *sp, double tm, int frame
);

// Staggered split: after the frames of a restart are read, replace the synchronized fluids and
// field by the staggered ones of the frame and restore the steps of the split.
struct gkyl_app_restart_status vlasov_op_split_restart(gkyl_vlasov_app *app, int frame);

// Staggered split: append the energy books of the split at time tm (after a synchronization):
// E_s of the staggered state, its excess over that of the synchronized state (the energy of the
// oscillation the source step does not resolve), and what the source steps, the step changes and
// the limiters added to it since t = 0. A no-op without implicit fluid-EM coupling or without an
// energy of the solve.
void vlasov_op_split_calc_energy(gkyl_vlasov_app *app, double tm);

// Staggered split: write the energy books (<app>-op_split_energy.gkyl).
void vlasov_op_split_write_energy(gkyl_vlasov_app *app);

// Take a single time-step using a SSP-RK3 stepper
struct gkyl_update_status vlasov_update_ssp_rk3(gkyl_vlasov_app *app, double dt0);

// Attempt a single SSP-RK3 step of size dt0: as vlasov_update_ssp_rk3, but when a stage allows
// only a smaller step it returns with the solution untouched and dt_actual < dt0 in the status,
// for the caller to prepare the smaller step (the staggered operator split repeats its source
// step).
struct gkyl_update_status vlasov_update_ssp_rk3_attempt(gkyl_vlasov_app *app, double dt0);

/** gkyl_vlasov_app private API */

/**
 * Create a new array metadata object. It must be freed using
 * vlasov_array_meta_release.
 *
 * @param meta Vlasov metadata object.
 * @return Array metadata object.
 */
struct gkyl_msgpack_data *vlasov_array_meta_new(struct vlasov_output_meta meta);

/**
 * Read the grid/array header of a restart file.
 *
 * @param app App object.
 * @param fname File to read the header from.
 * @return Restart status: IO status plus the frame number and simulation time
 *   from the file's embedded metadata.
 */
struct gkyl_app_restart_status vlasov_header_from_file(gkyl_vlasov_app *app, const char *fname);

/**
 * Read the metadata of an output file.
 *
 * @param fname File to read the metadata from.
 * @return Metadata of the file (zeros if the file cannot be read or has none).
 */
struct vlasov_output_meta vlasov_meta_from_file(const char *fname);

/**
 * Free memory for array metadata object.
 *
 * @param mt Array metadata object.
 */
void vlasov_array_meta_release(struct gkyl_msgpack_data *mt);

/**
 * Return the metadata for outputing vlasov data.
 *
 * @param mt Array metadata object.
 * @return A vlasov metadata object.
 */
struct vlasov_output_meta vlasov_meta_from_mpack(struct gkyl_msgpack_data *mt);

/**
 * Apply BCs to kinetic species, fluid species and EM fields.
 *
 * @param app Top-level Vlasov app.
 * @param tcurr Current simulation time.
 * @param distf Array of distribution functions (for each species).
 * @param fluid Array of moments (for each species).
 * @param emfield Electromagnetic fields.
 */
void vm_apply_bc(
  gkyl_vlasov_app *app, double tcurr, struct gkyl_array *distf[], struct gkyl_array *fluid[],
  struct gkyl_array *emfield
);

/**
 * Find the species with the given name.
 *
 * @param app Top-level app to look into
 * @param nm Name of species
 * @return Index of the species in app->species, -1 if not found
 */
int vlasov_find_species_idx(const gkyl_vlasov_app *app, const char *nm);

/**
 * Find the species (kinetic, fluid or PKPM) with the given name.
 *
 * @param app Top-level app to look into
 * @param nm Name of species
 * @return Pointer to the species container with the given name. NULL if not found.
 */
struct vlasov_species *vlasov_find_species(const gkyl_vlasov_app *app, const char *nm);

/**
 * Find the kinetic species with the given name.
 *
 * @param app Top-level app to look into
 * @param nm Name of species
 * @return Pointer to the kinetic aspect of the species. NULL if not found.
 */
struct vm_species *vm_find_species(const gkyl_vlasov_app *app, const char *nm);

/**
 * Find the kinetic species with the given name.
 *
 * @param app Top-level app to look into
 * @param nm Name of species
 * @return Index of the species in app->species, -1 if not found
 */
int vm_find_species_idx(const gkyl_vlasov_app *app, const char *nm);

/**
 * Configuration-space computational-to-physical map for projections
 * (proj_on_basis_c2p_t / eval_on_nodes_c2p_t): maps the computational
 * coordinates of the projection's nodes to physical ones with the position map,
 * so user functions of physical coordinates mean the same thing with and without
 * a map (the identity map returns xcomp unchanged). Phase-space projections use
 * vm_proj_c2p_phase.
 *
 * @param xcomp Computational coordinates
 * @param xphys On output, physical coordinates
 * @param ctx Position map (const struct gkyl_vlasov_position_map *)
 */
void vm_pos_c2p(const double *xcomp, double *xphys, void *ctx);

/**
 * Multiply configuration-space expansions by the Jacobian of the grid, or divide them by it: the
 * expansion through the node values of the input times the Jacobian at the nodes of the cell
 * (jacob_nodes of the app) or times its reciprocal there (jacob_inv_nodes), by
 * gkyl_dg_conf_nodal_conf_scale. The arrays are on the device of the app or on the host.
 *
 * @param app Vlasov app object
 * @param conf_range Configuration-space range (a sub-range of the extended range)
 * @param fin Input expansions (any number of blocks)
 * @param fout Output expansions (may be the input array)
 */
void vlasov_conf_mul_jacob(
  const struct gkyl_vlasov_app *app, const struct gkyl_range *conf_range,
  const struct gkyl_array *fin, struct gkyl_array *fout
);
void vlasov_conf_div_jacob(
  const struct gkyl_vlasov_app *app, const struct gkyl_range *conf_range,
  const struct gkyl_array *fin, struct gkyl_array *fout
);

/**
 * Multiply phase-space expansions of the PKPM species by the Jacobian of the grid, or divide them
 * by it, at the nodes of the configuration cell (gkyl_dg_conf_nodal_phase_scale). The arrays are
 * on the device of the app or on the host.
 *
 * @param app Vlasov app object
 * @param conf_range Configuration-space range (a sub-range of the extended range) whose cells are
 *   those of the phase-space range
 * @param phase_range Phase-space range
 * @param fin Input expansions (any number of blocks)
 * @param fout Output expansions (may be the input array)
 */
void vlasov_phase_mul_jacob(
  const struct gkyl_vlasov_app *app, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *fin, struct gkyl_array *fout
);
void vlasov_phase_div_jacob(
  const struct gkyl_vlasov_app *app, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *fin, struct gkyl_array *fout
);

/**
 * Whether the mapping mapc2p repeats up to a translation over the period of a direction: the
 * difference of the map at the centers of the cells of the local range and at the same points one
 * period further along the direction is the same vector, to 1e-10 of the extent of the mapped
 * cell centers. The geometry of the ghost cells of a periodic direction is that of the map
 * beyond the domain, which is then that of the periodic image.
 *
 * @param app Vlasov app (with a mapping mapc2p)
 * @param dir Direction
 * @return Whether the map repeats up to a translation over the period of dir
 */
bool vlasov_mapc2p_is_periodic(const struct gkyl_vlasov_app *app, int dir);

/**
 * Boundary conditions of a species on every edge of the grid: those the species gives on the
 * physical edges, checked against the topology of the app, and those the topology sets on the
 * other edges (gkyl_app_topology_species_bc).
 *
 * @param app Vlasov app.
 * @param name Name of the species.
 * @param bcx Boundary conditions of the x edges; on output, those of both edges.
 * @param bcy Boundary conditions of the y edges; on output, those of both edges.
 * @param bcz Boundary conditions of the z edges; on output, those of both edges.
 */
void vlasov_species_edge_bcs(
  const struct gkyl_vlasov_app *app, const char *name, struct gkyl_vlasov_bcs *bcx,
  struct gkyl_vlasov_bcs *bcy, struct gkyl_vlasov_bcs *bcz
);

/**
 * Whether the mapping mapc2p repeats up to a rotation over the extent of a direction (a wedge),
 * x(xi + L e_dir) = R x(xi) + t, and the rotation R. R takes the orthonormal frame of the
 * differences of the map along the directions from the lower corner of the grid to that of the
 * same differences one extent further along the direction; the map repeats when the positions of
 * the centers of the cells of the local range one extent further are their rotated positions, to
 * 1e-10 of the extent of the mapped cell centers. The geometry of the ghost cells of such a
 * direction is that of the map beyond the domain, which is then the geometry of the cells of the
 * opposite edge rotated by R (upper ghost cells) or by its transpose (lower ghost cells).
 *
 * @param app Vlasov app (with a mapping mapc2p, in 2x or 3x)
 * @param dir Direction
 * @param rot On output, the rotation R (the identity in the components beyond cdim)
 * @return Whether the map repeats up to the rotation over the extent of dir
 */
bool vlasov_mapc2p_wedge_rotation(const struct gkyl_vlasov_app *app, int dir, double rot[3][3]);

/** vm_fluid_em_coupling API */

/**
 * Create new fluid-EM coupling updater
 *
 * @param app Vlasov app object
 * @return Newly created fluid-EM coupling updater
 */
struct vm_fluid_em_coupling *vm_fluid_em_coupling_new(struct gkyl_vlasov_app *app);

/**
 * Set the force of a transport step on the species of the solve (transport_force): the acceleration
 * force of the change from fluid_old over dt (the change of the momenta less what the change of the
 * densities carries at the velocities of fluid_old; gkyl_dg_calc_fluid_em_coupling_transport_force),
 * and the share the step gave back.
 *
 * @param app Vlasov app object.
 * @param fl_em Fluid-EM coupling object.
 * @param dt Time of the change.
 * @param fluid_old Fluids at its start, in the order of the species of the solve.
 * @param fluid_new Fluids at its end.
 * @param has_share Whether the step gave the share of the last source step back.
 */
void vm_fluid_em_coupling_set_transport_force(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt,
  struct gkyl_array *const fluid_old[], struct gkyl_array *const fluid_new[], bool has_share
);

/**
 * Start (is_on) or end a transport step of the split: at its start the fluids are kept
 * (fluid_old, for the force of the step), and with a share in the source step its stages give the
 * share of their force back (vm_fluid_em_coupling_stage_share) until it ends.
 *
 * @param app Vlasov app object.
 * @param fl_em Fluid-EM coupling object.
 * @param is_on Whether the step starts.
 */
void vm_fluid_em_coupling_transport(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, bool is_on
);

/**
 * The share of a stage of the transport step of the split (between vm_fluid_em_coupling_transport
 * on and off; nothing otherwise, or without a coupling): with the right-hand sides of the stage, the
 * fluids take back the share of its acceleration force that the source step before the step put in
 * its solve, with the projector of that step (coll_proj), and coll_share accumulates it over the
 * stages (gkyl_dg_calc_fluid_em_coupling_stage_share).
 *
 * @param app Vlasov app object.
 * @param fl_em Fluid-EM coupling object (NULL: none).
 * @param stage Stage of SSP-RK3 (1, 2 or 3).
 * @param dt Step of the stage.
 * @param fluidin States at the start of the stage, indexed by the species of the app.
 * @param fluidout Right-hand sides of the stage, indexed as fluidin, less the share out.
 */
void vm_fluid_em_coupling_stage_share(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, int stage, double dt,
  const struct gkyl_array *const fluidin[], struct gkyl_array *const fluidout[]
);

/**
 * Keep the share the last transport step took back (coll_share_old), the input of the source step
 * of the next update, which may be repeated; nothing without a share.
 *
 * @param app Vlasov app object.
 * @param fl_em Fluid-EM coupling object.
 */
void vm_fluid_em_coupling_save_share(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
);

/**
 * Restore the share the last transport step took back (coll_share from coll_share_old), which the
 * stages of a transport step of a try that is not kept overwrite; nothing without a share.
 *
 * @param app Vlasov app object.
 * @param fl_em Fluid-EM coupling object.
 */
void vm_fluid_em_coupling_restore_share(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
);

/**
 * Whether the fluid aspect of a species takes part in the fluid-EM coupling: only
 * those that carry a momentum do (a PKPM species; a fluid species with the Euler
 * or isothermal Euler equations). May be called before the aspects are initialized.
 *
 * @param sp Species container
 * @return True if the fluid aspect of the species couples to the EM field
 */
bool vm_fluid_em_coupling_supported(const struct vlasov_species *sp);

/**
 * Whether the fluid-EM coupling advances the fluid aspect of a species: one that carries a
 * momentum (vm_fluid_em_coupling_supported) and is not a static fluid species, whose fixed state
 * is a source of the field alone. May be called before the aspects are initialized.
 *
 * @param sp Species container
 * @return True if the coupling advances the fluid aspect of the species
 */
bool vm_fluid_em_coupling_advanced(const struct vlasov_species *sp);

/**
 * Source step of the staggered split of the fluid-EM coupling, in place: from the midpoint of the
 * transport step before, dt_old (0 at the start of a run), to that of the one after, dt_new, the
 * momenta give back the offset of the step before, the implicit solve over
 * tau = (dt_old + dt_new)/2 (implicit midpoint at the nodes, with the resistive layer integrated
 * exactly) takes all of the force of the transport step, and the momenta take the offset of the
 * step after (gkyl_dg_calc_fluid_em_coupling_step). E advances only here, with c^2 curl B of the
 * field and the current of the kinetic species at the start of the step as known currents
 * (Stormer-Verlet in the curl terms and a leapfrog in the kinetic currents; the transport step
 * drifts B and moves the kinetic species with this E). With the Poisson field it is the kick of a
 * kick-drift-kick scheme: the potentials are solved from the present densities (which the step
 * does not change) and the fluids take their forces, -q/m grad(phi + phi_ext) and -grad(phi_g),
 * with the external field (the solve with a static field). The species record the gains of the
 * collisions over tau.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @param tcurr Time at which time-dependent applied fields, currents and accelerations are
 *   evaluated (that of the time-centred state of the solve)
 * @param dt_old Transport step before (0: the start of a run)
 * @param dt_new Transport step after
 * @param is_sync The step of the output (dt_old = dt_new; the share of the last transport step is
 *   kept)
 */
void vm_fluid_em_coupling_update(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double tcurr, double dt_old,
  double dt_new, bool is_sync
);

/**
 * Integral over the cells of this rank of the work of the kicks of the last source step less that
 * of the offsets at the time-centred flows (rep), the change of the energy of the offsets of the
 * staggered state in an equilibrium. Needs fl_em->has_energy.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @return The integral over the local range
 */
double vm_fluid_em_coupling_rep_local(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
);

/**
 * Integral over the cells of this rank of the work the stages of the last transport step took from
 * the energies of the fluids with the share of their force, -dt int W (W the SSP-RK3 mean of the
 * work per unit time of the shares of the stages at their velocities,
 * gkyl_dg_calc_fluid_em_coupling_stage_share). 0 without a share. Needs fl_em->has_energy.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @param dt The transport step
 * @return The integral over the local range
 */
double vm_fluid_em_coupling_share_work_local(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt
);

/**
 * Integral over the cells of this rank of the work of the impulse of the share in the solve of the
 * last source step at its time-centred flows (wshare, gkyl_dg_calc_fluid_em_coupling_step), part
 * of what that step adds to the energy. 0 without a share. Needs fl_em->has_energy.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @return The integral over the local range
 */
double vm_fluid_em_coupling_wshare_local(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
);

/**
 * A blend of the states before and after a source step: the fluids and the field hold the state
 * after the step and the staggered state (fluid_stag, em_stag) the state before it; the fluids and
 * the field take (1 - w) X_stag + w X, with that of the internal energies
 * (gkyl_dg_calc_fluid_em_coupling_blend), and the relaxation of the pressure tensor of ten-moment
 * species over w dt (gkyl_dg_calc_ten_moment_vars_pressure_blend): w = 1/2 is the time-centred
 * state of the step (output).
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @param dt Step of the source step blended.
 * @param w Weight of the state after the step.
 */
void vm_fluid_em_coupling_blend(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt, double w
);

/**
 * Largest step the leapfrog of the kinetic currents allows: cfl_frac / omega_p, with omega_p^2
 * the largest sum over the kinetic species of the plasma frequency squared of the cell-average
 * density (the leapfrog is stable for omega_p dt < 2 at a fixed step). DBL_MAX when the run has
 * no kinetic species. With the Poisson field every species couples explicitly, and omega^2 is the
 * largest sum over all species of q^2 n/(eps0 m) + alpha_g m n.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @return Largest step of the source update
 */
double vm_fluid_em_coupling_dt(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em);

/**
 * Energy of the solve over the cells of this rank (no reduction across ranks): that of its fluid
 * species and of the evolved Maxwell field (E and B), as their integrated diagnostics compute it.
 * Needs fl_em->has_energy.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @return Energy over the local range
 */
double vm_fluid_em_coupling_energy_local(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
);

/**
 * Work over the cells of this rank of the part of curl_current that comes from the Maxwell
 * right-hand side (c^2 curl B and the upwind flux) in a change of E from the staggered field
 * (fl_em->em_stag) to the present one: what that change of E over a source interval dt
 * (the effective current over dt) adds to the field energy, -dt int Ebar . curl_em in the form of
 * the field energy, Ebar the time mean of E over the last solve (fl_em->em_mean: the mean of the
 * two fields, or over the parts of a solve in parts). This exchange of E with B is completed by
 * the transport step, which drifts B with E, so the energy books leave it out. 0 without the
 * books or a Maxwell field that evolves.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 * @param dt Source interval of the change of E (that of the solve, or the blended one)
 * @return Work over the local range
 */
double vm_fluid_em_coupling_curl_work_local(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt
);

/**
 * Keep the field part of the staggered state of the split (the Maxwell field; nothing for the
 * Poisson field, whose potentials follow the densities), for a transport step that takes less
 * than planned and for the output synchronization.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 */
void vm_fluid_em_coupling_save_field(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
);

/**
 * Restore the field part of the staggered state kept by vm_fluid_em_coupling_save_field.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 */
void vm_fluid_em_coupling_restore_field(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
);

/**
 * Limiters after a source step of an update: the vertex positivity limiter of the fluids and
 * the slope limiter of the field. Not part of the source step itself: the synchronization for
 * output applies the source step alone.
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater
 */
void vm_fluid_em_coupling_limit(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em);

/**
 * Release resources allocated by fluid-EM coupling object
 *
 * @param app Vlasov app object
 * @param fl_em fluid-EM coupling updater to release
 */
void vm_fluid_em_coupling_release(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em);

/** vm_geom API */

/**
 * Initialize geom.
 *
 * @param vm Input VM data
 * @param app Vlasov app object
 * @param s On output, initialized geom object
 */
void vm_geom_init(struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_geom *s);

/**
 * Coordinates of the chart of a point of the grid: those the mapping mapc2p gives, or those of the
 * position map.
 *
 * @param app Vlasov app.
 * @param xc Computational coordinates (cdim of them).
 * @param xp On output, the coordinates of the chart (cdim of them).
 */
void vm_geom_chart_point(const struct gkyl_vlasov_app *app, const double *xc, double *xp);

/**
 * Check that the metric of a spacetime in a chart does not depend on the coordinates that the grid
 * does not carry and that are not held, along the first num_dirs directions of a state
 * (gkyl_chart_symmetry_error_dirs), at the cell centers of the local range
 * (vm_geom_chart_point): the solvers drop the derivatives of the metric along those coordinates.
 * Exits with a message otherwise.
 *
 * @param app Vlasov app.
 * @param chart_ctx Chart, spacetime, coordinates of the directions, held coordinates and number of
 *   coordinates of the grid.
 * @param num_dirs Number of directions of the state (3 for the fluids and the field, vdim for a
 *   kinetic species).
 */
void vm_geom_check_chart_symmetry(
  const struct gkyl_vlasov_app *app, const struct gkyl_chart_metric_ctx *chart_ctx, int num_dirs
);

/**
 * Check an edge of the grid against the metric of a spacetime in a chart: an axis edge of the
 * topology is an edge on which the volume element of the chart vanishes, at the centers of the
 * faces of the edge this rank holds, and no other edge is. Exits with a message otherwise.
 *
 * @param app Vlasov app.
 * @param chart_ctx Chart, spacetime and number of coordinates of the grid.
 * @param dir Direction of the edge.
 * @param edge Edge: 0 lower, 1 upper.
 * @param is_axis Whether the topology lists the edge as an axis.
 */
void vm_geom_check_chart_axis_edge(
  const struct gkyl_vlasov_app *app, const struct gkyl_chart_metric_ctx *chart_ctx, int dir,
  int edge, bool is_axis
);

/**
 * How far the normal of an edge of the grid is from being orthogonal to the shift and to the
 * other directions, at the centers of the faces of the edge this rank holds: the largest
 * gkyl_vlasov_chart_geom_wall_mixing.
 *
 * @param app Vlasov app.
 * @param geom_ctx Chart, spacetime, mapping and number of directions of the state (3 for the
 *   field, vdim for a kinetic species).
 * @param dir Direction of the edge.
 * @param edge Edge: 0 lower, 1 upper.
 * @return Largest measure (0: the shift and the other directions are tangent to the edge, or
 *   this rank does not hold the edge).
 */
double vm_geom_wall_mixing(
  const struct gkyl_vlasov_app *app, const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir,
  int edge
);

/**
 * How far the leg of the triad of the direction of an edge of the grid is from the normal of the
 * edge, at the centers of the faces of the edge this rank holds: the largest
 * gkyl_vlasov_chart_geom_triad_wall_mixing.
 *
 * @param app Vlasov app.
 * @param geom_ctx Chart, spacetime, mapping and number of velocity directions of the species.
 * @param dir Direction of the edge.
 * @param edge Edge: 0 lower, 1 upper.
 * @return Largest measure (0: the leg is the normal, or this rank does not hold the edge).
 */
double vm_geom_triad_wall_mixing(
  const struct gkyl_vlasov_app *app, const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir,
  int edge
);

/**
 * Geometry of the map of the app (the mapping mapc2p, or the identity without one) at a set of
 * nodes, over the extended range (a host object). Built at the first call for a set of nodes; the
 * calls for the same set share it.
 *
 * @param app Vlasov app object
 * @param nquad Gauss-Legendre nodes per direction in the volume
 * @param nquad_surf Gauss-Legendre nodes per direction of a face (0: nquad)
 * @param ncurl Gauss-Lobatto nodes per direction of the curl form of J e^i in 3D
 * @return Acquired pointer to the geometry (release it with gkyl_dg_geom_release)
 */
struct gkyl_dg_geom *vm_geom_dg_geom_acquire(
  struct gkyl_vlasov_app *app, int nquad, int nquad_surf, int ncurl
);

/**
 * Node geometry of the grid of the app over the extended range, at the nodes and with the options
 * a solver asks for: that of the geometry of the map of the app (vm_geom_dg_geom_acquire) or of
 * the position map, on the device of the app. Built at the first call with an input; the calls
 * with the same input share it.
 *
 * @param app Vlasov app object
 * @param inp Nodes, source of the map and options
 * @return Acquired pointer to the node geometry (release it with gkyl_dg_node_geom_release)
 */
struct gkyl_dg_node_geom *vm_geom_node_geom_acquire(
  struct gkyl_vlasov_app *app, const struct vm_geom_node_geom_inp *inp
);

/**
 * Delete resources used in geom.
 *
 * @param app Vlasov app object
 * @param s Geom object to delete
 */
void vm_geom_release(const gkyl_vlasov_app *app, const struct vm_geom *s);

/** vm_excision API */

/**
 * Create the masks of the app with spacetime.use_excision (excision_mask, excision_geom_mask,
 * excision_live and excision_rim of the geometry; 0 without excision).
 *
 * @param vm_app_inp Input of the app.
 * @param app Vlasov app object.
 * @param vmg Geometry of the app, with its spacetime and chart set.
 */
void vm_excision_init(struct gkyl_vm *vm_app_inp, struct gkyl_vlasov_app *app, struct vm_geom *vmg);

/**
 * Set an array to zero in the excised cells of the app (an initial condition: the state of a
 * stationary solution need not be finite there). On the device the array goes through a host copy.
 *
 * @param app Vlasov app object.
 * @param vmg Geometry of the app, with excision.
 * @param keep_rim Whether the cells of the rim of the excised cells keep their values (the ghost
 *   cells of a fixed-function boundary condition on the surface of the excised cells).
 * @param arr Array over the extended range (host or device, as the app); modified in place.
 */
void vm_excision_empty(
  const struct gkyl_vlasov_app *app, const struct vm_geom *vmg, bool keep_rim,
  struct gkyl_array *arr
);

/**
 * Release the mask of the live cells.
 *
 * @param vmg Geometry of the app.
 */
void vm_excision_release(const struct vm_geom *vmg);
