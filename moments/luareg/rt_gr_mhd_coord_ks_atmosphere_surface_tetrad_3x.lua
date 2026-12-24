-- Static atmosphere held up by a perfectly conducting reflecting surface around a Schwarzschild
-- black hole of mass M = 1, in three dimensions, for general relativistic ideal MHD of an ideal
-- gas, gas_gamma = 5/3, with the finite-volume solver (3x, 48^3 cells), HLL in the locally flat
-- frame of each face and GLM cleaning (c_h set each step, no damping). The gas is at rest with
-- respect to the static observers with uniform specific entropy, without field: h sqrt(-g_tt) is
-- uniform, h the specific enthalpy, with rho = 1 and p = 0.1 at r = 6 on the x axis, the
-- hydrostatic state of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC). The faces of the
-- surface move at up to 2 M / r = 0.67 of the speed of light with respect to the Eulerian observers
-- (the shift), and the gas at rest with the surface moves with them. The hole is at the centre of
-- the box [-6, 6]^3 in Cartesian Kerr-Schild coordinates; the cells whose centre lies within the
-- Kerr-Schild radius r = 3, the surface, are excised (spacetime.use_excision): they stay empty, and
-- their surface, the faces between a live cell and an excised one, is a reflecting wall at rest in
-- the coordinates (excision_bc of the equation object). The edges of the box hold the exact state
-- (fixed function); to t = 10. The state is sqrt(gamma)
-- [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down, field index up. Variant of
-- rt_gr_mhd_coord_ks_atmosphere_surface_3x with the other Riemann solver; GR MHD twin of
-- rt_gr_euler_coord_ks_atmosphere_surface_tetrad_3x, from which it differs by the Riemann solver
-- (HLL for HLLC), the mesh (48^3 cells for 64^3) and cfl_frac (0.7 for 0.9, see gkyl_wv_mhd.h).
-- Figures of merit (48 x 48 x 48 cells, 27 steps): the 7208 excised cells are zero at the end; at
-- t = 10 the L1 difference between the cell averages and those of the start, the exact state, over
-- the L1 norm of the latter, is 3.3e-2, 9.2e-2, 6.9e-2 (sqrt(gamma) D, the three components of
-- sqrt(gamma) S over the norm of sqrt(gamma) D, and sqrt(gamma) tau); the field and psi stay 0
-- (rt_gr_euler_coord_ks_atmosphere_surface_tetrad_3x: 2.2e-2, 7.2e-2, 5.8e-2 on 64^3 cells in 13
-- steps).

local Moments = G0.Moments
local GRMHD = G0.Moments.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.0 -- Black-hole spin parameter a = J / M.
r_surf = 3.0 -- Kerr-Schild radius of the reflecting surface.
x_up = 6.0 -- Half width of the box.
rho_up = 1.0 -- Rest-mass density at (x_up, 0, 0).
p_up = 0.1 -- Pressure at (x_up, 0, 0).

-- Simulation parameters.
Nx = 48 -- Cell count (x-direction).
Ny = 48 -- Cell count (y-direction).
Nz = 48 -- Cell count (z-direction).
cfl_frac = 0.7 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM cleaning (c_h set each step, no damping).
eqn = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "hll",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0,
  bcExcision = G0.SpeciesBc.bcReflect, -- Boundary condition of the surface of the excised cells.
}

momentApp = Moments.App.new {
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -x_up, -x_up, -x_up },
  upper = { x_up, x_up, x_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Spacetime: a black hole in Cartesian Kerr-Schild coordinates, excised within the surface.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh, excisionRadius = r_surf },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_mhd = Moments.Species.new {
    equation = eqn,
    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Hydrostatic,
      refPoint = { x_up, 0.0, 0.0 },
      refDensity = rho_up,
      refPressure = p_up,
    },
    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (z-direction).
  },
}

-- Run application.
momentApp:run()
