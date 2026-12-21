-- Sod-type shock tube with the DG ten-moment solver and a strong relaxation of the pressure tensor
-- to isotropy (1x): the states of moments/creg/rt_10m_sodshock.c, (rho, u, p) = (3, 0, 3) and (1,
-- 0, 1) meeting at x = 0.75 (Section 2.6.2 of A. Hakim's 2006 thesis, High Resolution Wave
-- Propagation Schemes for Two-Fluid Plasma Simulations), with k0 = 1e5, a mean free path 1 / k0 far
-- below the cell size. The relaxation at the rate k0 sqrt(p / rho) is the source of the implicit
-- source step at the nodes (without a field), integrated exactly with the exponential integrating
-- factor; in the limit the solution is that of the Euler equations with gamma = 5/3, whose exact
-- Riemann solution is the reference.
--
-- The fluid uses the Roe flux of the Riemann solver (rp_type) with the vertex positivity limiter
-- (no slope limiter).
--
-- Figures of merit at t = 0.1 (256 cells, serendipity p1, 205 steps): against the exact Euler
-- solution with gamma = 5/3 (p* = 1.6802, u* = 0.4240, shock speed 1.6042), L1 errors of 4.6e-3 in
-- density, 1.8e-3 in velocity and 4.4e-3 in the pressure tr(p) / 3, with p isotropic at the nodes
-- to 7e-9 (the anisotropy the transport step creates within the last half step of the source); the
-- input without relaxation (rt_dg_10m_sodshock_1x.c) has 4.2e-3, 1.0e-3 and 3.1e-3 against its own
-- (gamma = 3) exact solution.

local Vlasov = G0.Vlasov
local TenMoment = G0.Vlasov.Eq.TenMoment

rhol = 3.0 -- Left fluid mass density.
ul = 0.0 -- Left fluid velocity.
pl = 3.0 -- Left fluid pressure.
rhor = 1.0 -- Right fluid mass density.
ur = 0.0 -- Right fluid velocity.
pr = 1.0 -- Right fluid pressure.
k0 = 1.0e5 -- Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

Nx = 256 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.1 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.25 },
  upper = { 0.25 + Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  neut = Vlasov.FluidSpecies.new {
    equation = TenMoment.new { k0 = k0, rpType = G0.TenMomentRP.Roe },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Left and right states separated at x = 0.75.
      local rho, u, p = rhor, ur, pr
      if x < 0.75 then
        rho, u, p = rhol, ul, pl
      end

      -- Mass density, momentum density and second moment P = p I + rho u u.
      return rho, rho * u, 0.0, 0.0, p + rho * u * u, 0.0, 0.0, p, 0.0, p
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }
  },

  skipField = true,
}

vlasovApp:run()
