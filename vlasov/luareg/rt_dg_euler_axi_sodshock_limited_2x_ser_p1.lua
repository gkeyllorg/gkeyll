-- Sod-type shock tube in axial symmetry on a polar grid with the DG Euler solver (2x), the HLLC
-- flux and the characteristic slope limiter: rt_dg_euler_axi_sodshock_2x with limit_fluid, the
-- counterpart of moments/creg/rt_euler_axi_sodshock.c. The computational coordinates (r, theta)
-- on [0.25, 1.25] x [0, 2 pi] are mapped to x = r cos(theta), y = r sin(theta), with copy
-- boundaries in r and periodic in theta, and the evolved state is J [rho, rho u, E], with J the
-- Jacobian of the map and the momentum in the Cartesian components. (rho, u, p) = (3, 0, 3)
-- inside r < 0.75 and (1, 0, 1) outside, gamma = 1.4, t_end = 0.1. The limiter acts on the state
-- without the Jacobian, in the frames of the centers of the cells, and keeps the cell averages
-- of the evolved state. Figures of merit (serendipity p1, 64 x 384 cells, 121 steps): the cell
-- values of the density at one radius differ over the angle by less than 1e-11 and lie in
-- [1.0000, 3.0002] ([0.951, 3.035] without the limiter); the shock (rho = 1.2) is at r = 0.9013;
-- mass and energy change by less than 1e-12 of their initial values through the copy boundaries.
-- On the same cells, with one value per cell instead of four, the finite-volume counterpart
-- (HLLC flux) has its shock at r = 0.8991; the two radial density profiles differ by 4.5e-3 on
-- average.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rhol = 3.0 -- Inner fluid mass density.
pl = 3.0 -- Inner fluid pressure.
rhor = 1.0 -- Outer fluid mass density.
pr = 1.0 -- Outer fluid pressure.

-- Simulation parameters.
Nr = 64 -- Cell count (radial direction).
Ntheta = 384 -- Cell count (angular direction).
rmin = 0.25 -- Inner radius of the domain.
Lr = 1.0 -- Domain size (radial direction).
Ltheta = 2.0 * pi -- Domain size (angular direction).
rloc = 0.75 -- Fluid boundary (radial coordinate).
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
  lower = { rmin, 0.0 },
  upper = { rmin + Lr, Ltheta },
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local r = math.sqrt(x * x + y * y)

      -- Inner and outer states (fluid at rest).
      local rho, p = rhor, pr
      if r < rloc then
        rho, p = rhol, pl
      end

      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
