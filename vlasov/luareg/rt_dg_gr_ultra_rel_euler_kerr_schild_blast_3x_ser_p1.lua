-- Blast next to a black hole for the general relativistic Euler equations of an ultra-relativistic
-- gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (3x), the HLLC flux, the
-- characteristic slope limiter and the geometric source inside each stage: the problem of
-- rt_dg_gr_euler_kerr_schild_blast_3x for this gas. The hole has the mass M = 1 and no spin, in Cartesian
-- Kerr-Schild coordinates with the hole at the origin; the box [1.2, 5.2] x [-2, 2] x [-2, 2] cuts
-- into the horizon, the sphere of radius 2, and every edge copies. The gas at rest for the Eulerian
-- observers has the pressure 1000 in a sphere (of the coordinates) of radius 0.5 around (4, 0, 0)
-- and 0.01 around it; t_end = 2, when the blast has crossed the horizon. The state is sqrt(gamma)
-- [E, S_x, S_y, S_z], momentum index down; the slope limiter limits it divided by sqrt(gamma) at
-- the nodes, with the momentum in the orthonormal frames of the nodes. The problem has no closed
-- solution.
--
-- Figures of merit (serendipity p1, 32 x 32 x 32 cells, 129 steps): the cell averages of E, the
-- written one over sqrt(gamma) at the centre of the cell, lie in [0.0346, 131], and E reaches 43.7
-- in the cells inside the horizon, where it was 0.03 at t = 0; the cell averages of the state are
-- symmetric under the reflections of y and of z to round-off (below 1e-10 of the largest), and
-- those of E change by 2.0% of their mean (L1) under the exchange of y and z; they differ from
-- those of a run with 64 x 64 x 64 cells, averaged over its groups of eight cells, by 11.4% (E),
-- L1, relative to the L1 norm. This Lua input gives the same figures; the coefficients of its final
-- state differ from those of the C run by less than 1e-6 of the largest.
local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.0 -- Black-hole spin.
p_in = 1000.0 -- Pressure inside the sphere.
p_out = 0.01 -- Pressure outside the sphere.
x_blast = 4.0 -- Centre of the sphere on the x axis.
r_blast = 0.5 -- Radius of the sphere.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Nz = 32 -- Cell count (z-direction).
x_lo = 1.2 -- Lower edge (x-direction, inside the horizon).
x_up = 5.2 -- Upper edge (x-direction).
Ly = 4.0 -- Domain size (y-direction).
Lz = 4.0 -- Domain size (z-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 2.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Black hole in Cartesian Kerr-Schild coordinates.
blackHole = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh }

-- Fluid equations.
gr_ultra_rel_euler = GRUltraRelEuler.new { gasGamma = gas_gamma, rpType = "hllc" }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo, -0.5 * Ly, -0.5 * Lz },
  upper = { x_up, 0.5 * Ly, 0.5 * Lz },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  spacetime = Vlasov.Spacetime.new { metric = blackHole },

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y, z = xn[1], xn[2], xn[3]

      -- Square root of the determinant of the spatial metric.
      local r = math.sqrt(x * x + y * y + z * z)
      local sqrt_det = math.sqrt(1.0 + 2.0 * mass_bh / r)

      -- Gas at rest for the Eulerian observers with a sphere of high pressure on the x axis.
      local dist = math.sqrt((x - x_blast) * (x - x_blast) + y * y + z * z)
      local p = dist < r_blast and p_in or p_out

      -- Conserved state sqrt(gamma) [E, S_x, S_y, S_z], momentum index down.
      return sqrt_det * p / (gas_gamma - 1.0), 0.0, 0.0, 0.0
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcz = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
