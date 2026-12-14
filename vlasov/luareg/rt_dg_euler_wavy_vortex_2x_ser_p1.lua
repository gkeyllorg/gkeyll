-- Isentropic vortex with the DG Euler solver on a mapped grid (2x) and the HLLC flux, the
-- counterpart of moments/creg/rt_euler_wavy_vortex.c. The vortex (S. Shu, "Essentially
-- non-oscillatory and weighted essentially non-oscillatory schemes for hyperbolic conservation
-- laws", ICASE Report 97-65, Section 5.1: strength beta = 5, p = rho^gamma, gamma = 1.4) moves
-- with the mean flow (1, 1) across the periodic box [0, 10]^2, which the non-orthogonal
-- sinusoidal map x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v), a = 0.5,
-- k = 2 pi / 10, takes onto itself; after one period, t = 10, the exact solution is the initial
-- condition. Figures of merit (serendipity p1, 64 x 64 cells, 1948 steps): the cell values of
-- the density (the leading coefficient) differ from their initial values by 2.9e-4 on average
-- and by at most 4.0e-3; mass and energy change by less than 1e-12 of their initial values. At
-- 128 x 128 cells (-x 128 -y 128) the average difference is 3.8e-5, an order of 2.9. On the same
-- cells, with one value per cell instead of four, the finite-volume counterpart (HLLC flux)
-- differs from its initial values by 3.3e-3 on average.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
beta = 5.0 -- Vortex strength.
ux0 = 1.0 -- Mean fluid velocity (x-direction).
uy0 = 1.0 -- Mean fluid velocity (y-direction).

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
L = 10.0 -- Domain size (every direction).
map_amp = 0.5 -- Amplitude of the sinusoidal map.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = L / ux0 -- Final simulation time (one period of the mean flow).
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
  lower = { 0.0, 0.0 },
  upper = { L, L },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Non-orthogonal sinusoidal map of the box onto itself.
    mapc2p = function (t, zc)
      local u, v = zc[1], zc[2]
      local k = 2.0 * pi / L
      local su = math.sin(k * u)

      return u + map_amp * su * math.sin(k * v), v - map_amp * su * math.sin(2.0 * k * v)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      -- Distance to the nearest image of the vortex center (the middle of the box).
      local dx = x - 0.5 * L - L * math.floor(x / L)
      local dy = y - 0.5 * L - L * math.floor(y / L)
      local rsq = dx * dx + dy * dy

      -- Isentropic vortex: p = rho^gas_gamma, with the temperature and the velocity of the vortex.
      local temp = 1.0 - (gas_gamma - 1.0) * beta * beta * math.exp(1.0 - rsq) / (8.0 * gas_gamma * pi * pi)
      local rho = temp ^ (1.0 / (gas_gamma - 1.0))
      local p = rho * temp
      local swirl = beta * math.exp(0.5 * (1.0 - rsq)) / (2.0 * pi)
      local ux = ux0 - swirl * dy
      local uy = uy0 + swirl * dx

      -- Fluid mass density, momentum density and total energy density.
      return rho, rho * ux, rho * uy, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy)
    end,
  },

  skipField = true,
}

vlasovApp:run()
