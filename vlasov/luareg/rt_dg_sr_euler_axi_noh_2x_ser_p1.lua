-- Relativistic Noh implosion on a thin polar wedge with the DG special relativistic Euler solver
-- (2x), an ideal gas, the HLLC flux and the characteristic slope limiter: rt_dg_euler_axi_noh_2x.c
-- for the special relativistic Euler equations. The computational coordinates (r, theta) on
-- [0.01, 1.01] x [-0.05, 0.05] are mapped to x = r cos(theta), y = r sin(theta); the inner edge
-- reflects, the outer edge copies and the edges in theta are wedge boundaries, whose ghost cells
-- take the state of the opposite edge with the momentum rotated by 0.1. The evolved state is
-- J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in the Cartesian
-- components. A gas with rho = 1, p = 1e-6, rho the rest-frame mass density, and gas_gamma = 5/3
-- moves toward the axis at the speed v = 0.9 (W = 2.294), to t_end = 0.5. The limiter acts on the
-- state without the Jacobian, in the frames of the centers of the cells. Exact solution without the
-- inner wall, for p = 0 (the reflection of a cold flow from a wall, J. M. Marti & E. Muller (2003),
-- "Numerical hydrodynamics in special relativity", Living Rev. Relativ. 6, 7, with the density of
-- the converging flow): ahead of the shock the rest-frame density is rho_0 (1 + v t / r); the shock
-- moves at V_s = (gas_gamma - 1) W v / (W + 1) = 0.4179, to r = 0.2089, and meets the density
-- rho_1 = rho_0 (1 + v / V_s) = 3.154; behind it the gas is at rest with the density
-- rho_2 = rho_1 (gas_gamma W + 1) / (gas_gamma - 1) = 22.82 and the pressure
-- (gas_gamma - 1) rho_2 (W - 1) = 19.69. The wall at r = 0.01 makes it approximate behind the
-- shock; ahead of the shock rho_0 (1 + v t / r) stays exact in r < 0.55, which the copy edge has
-- not reached. The projection of the momentum of the radial inflow on the cells, which span 0.05 in
-- angle, lowers its kinetic energy in favor of its internal energy: the initial cell averages have
-- p = 2.97e-4 and v = 0.89986. Figures of merit (serendipity p1, 128 x 2 cells, 2154 steps), with
-- ring values the area-weighted means of the cell averages of the primitive variables over the
-- cells of a radius: the ring density rises through 12.99, the mean of the two sides of the shock,
-- at r = 0.2139; in 0.05 < r < 0.15 the ring densities average 22.14 and lie in [21.83, 22.28], and
-- the pressure averages 19.30; the ring at the wall has the density 17.07; the L1 error of the ring
-- densities in r < 0.35 against the exact solution is 6.2%, and in 0.25 < r < 0.35 they differ from
-- rho_0 (1 + v t / r) by at most 0.0136; the expansions of D and tau of the two cells at one radius
-- differ by less than 2e-8 of their largest value.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Rest-frame mass density.
v0 = 0.9 -- Inward radial fluid speed.
p0 = 1.0e-6 -- Fluid pressure.
theta = 0.1 -- Wedge angle.

-- Simulation parameters.
Nr = 128 -- Cell count (radial direction).
Ntheta = 2 -- Cell count (angular direction).
rmin = 0.01 -- Inner radius of the domain.
Lr = 1.0 -- Domain size (radial direction).
Ltheta = theta -- Domain size (angular direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 0.5 -- Final simulation time.
num_frames = 1 -- Number of output frames.

field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations (ideal gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { rmin, -0.5 * Ltheta },
  upper = { rmin + Lr, 0.5 * Ltheta },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Polar map: physical coordinates (x, y) from computational coordinates (r, theta).
    mapc2p = function (t, zc)
      local r, theta = zc[1], zc[2]

      return r * math.cos(theta), r * math.sin(theta)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Wedge, upper = G0.Topology.Wedge }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local r = math.sqrt(x * x + y * y)

      -- Uniform gas moving toward the axis.
      local W = 1.0 / math.sqrt(1.0 - v0 * v0) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau].
      return SrEuler.consVars(sr_euler, rho0, p0 / rho0, -W * v0 * x / r, -W * v0 * y / r, 0.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
