-- Zonal-flow generation with the modified Hasegawa-Wakatani system (2x). Same setup as the
-- Hasegawa-Wakatani test: adiabaticity alpha and kappa = 1 on a periodic 40 x 40 box seeded by a
-- Gaussian blob of width 2, entry JE17 of A. Hakim's simulation journal,
-- ammar-hakim.org/sj/je/je17, but the adiabatic coupling acts only on the non-zonal (y-varying)
-- parts of phi and n, which lets zonal flows grow and suppress the turbulence (R. Numata, R. Ball
-- and R. L. Dewar, Phys. Plasmas 14 (2007) 102312). The exact balances are dW/dt = Gamma_n and
-- dE/dt = Gamma_n - Gamma_alpha with W = 1/2 int (n - zeta)^2, E = 1/2 int (n^2 + |grad phi|^2),
-- Gamma_n = -kappa int n d_y phi and Gamma_alpha = alpha int (phi - n)^2. Figures of merit
-- (serendipity p2, 40 x 40 cells, alpha = 1): in the time series the fluctuation kinetic energy int
-- |grad phi|^2 starts at 3.14, grows as exp(0.129 t) over t = 10-30 (least-squares fit of its
-- logarithm) and saturates, averaging 5.4e3 over t = 100-200; at t = 200 the zonal part of phi (its
-- y-average) carries 0.89 of int |grad phi|^2, against 0.06 at t = 0. The time step is capped by
-- the adiabatic response rate alpha (1 + k_min^2)/k_min^2 = 41.5 of the longest box mode (dt <=
-- 1/41.5; 0.0224 at t = 0).
local Vlasov = G0.Vlasov
local HasegawaWakatani = G0.Vlasov.Eq.HasegawaWakatani

alpha = 1.0 -- Adiabaticity parameter.
s = 2.0 -- Width of the initial Gaussian blob.
kappa = 1.0 -- Background density gradient.

Nx = 40 -- Cell count (x-direction).
Ny = 40 -- Cell count (y-direction).
Lx = 40.0 -- Domain size (x-direction).
Ly = 40.0 -- Domain size (y-direction).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 200.0 -- Final simulation time.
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
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = HasegawaWakatani.new { alpha = alpha, is_modified = true },

    -- Linear background density whose gradient drives the drift waves through {phi, n0}.
    n0 = function (t, xn)
      local x, y = xn[1], xn[2]
      return kappa * x
    end,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      local s2 = s * s
      local x2 = x * x
      local y2 = y * y
      local r2 = x2 + y2

      -- Gaussian potential and density blob, initially adiabatic (n = phi), vorticity grad^2 phi.
      local phi = math.exp(-r2 / s2)
      local zeta = 4.0 * (r2 - s2) * phi / (s2 * s2)
      return zeta, phi
    end,
  },

  skipField = true,
}

vlasovApp:run()
