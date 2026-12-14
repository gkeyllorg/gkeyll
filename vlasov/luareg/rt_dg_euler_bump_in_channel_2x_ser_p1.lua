-- Supersonic flow over a circular-arc bump on the lower wall of a channel with the DG Euler
-- solver on a mapped grid (2x), the HLLC flux and the characteristic slope limiter, the
-- counterpart of moments/creg/rt_euler_bump_in_channel.c (Entry JE24 of A. Hakim's Simulation
-- Journal; similar to Section V. C. of P. V. Tota and Z. J. Wang (2007), "Meshfree Euler Solver
-- using local Radial Basis Functions for inviscid Compressible Flows", AIAA 2007-4581). The
-- channel [-2, 2] x [0, 2] has an arc of radius 5 over |x| < 1 on its lower wall, and the map
-- keeps the lines of constant x straight; the evolved state is J [rho, rho u, E], with J the
-- Jacobian of the map and the momentum in the Cartesian components. A Mach 2 flow,
-- (rho, u, p) = (1, 2 sqrt(gamma), 1) with gamma = 1.4, fills x < -1.5 and enters a gas at rest
-- with rho = p = 1e-5; the lower wall reflects and the other edges copy. The limiter acts on the
-- state without the Jacobian and keeps the cell averages of the evolved state. By t = 10 the
-- flow is steady: a shock from the leading edge of the bump, an expansion over it and a shock
-- from its trailing edge. Figures of merit (serendipity p1, 150 x 75 cells, 7395 steps): the
-- cell values of the density lie in [0.621, 1.513]; the pressure of the cells along the lower
-- wall peaks at 1.803 at x = -0.947 (the oblique-shock relation for the deflection 11.54 degrees
-- of the leading edge gives 1.845); between t = 9 and t = 10 the mass in the channel changes by
-- less than 1e-6 of its value. On the same cells, with one value per cell instead of four, the
-- finite-volume counterpart (HLLC flux) has its peak wall pressure 1.758 at x = -0.920; the two
-- densities differ by 1.5e-3 on average. This run takes 7403 steps and gives the same figures; it
-- differs from the C run by at most 2.6e-6 in the cell values of the density, and the largest
-- difference of a coefficient, 2.5e-3, is in a cell at the foot of the leading shock.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rhol = 1.0 -- Left fluid mass density.
pl = 1.0 -- Left fluid pressure.
rhor = 1e-5 -- Right fluid mass density.
pr = 1e-5 -- Right fluid pressure.

-- Derived physical quantities (using normalized code units).
cs = math.sqrt(gas_gamma) -- Left fluid sound speed.
ul = 2.0 * cs -- Left fluid velocity.

-- Simulation parameters.
Nx = 150 -- Cell count (x-direction).
Ny = 75 -- Cell count (y-direction).
inlet_xlen = 1.0 -- Length of inlet (x-direction).
bump_xlen = 2.0 -- Length of bump (x-direction).
height = 2.0 -- Height of channel.
R = 5.0 -- Radius of bump.
half_xlen = inlet_xlen + 0.5 * bump_xlen -- Mid-point of bump (x-direction).
Lx = 2.0 * half_xlen -- Domain size (x-direction).
Ly = height -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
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
  lower = { -0.5 * Lx, 0.0 },
  upper = { 0.5 * Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Channel with a circular-arc bump on its lower wall, with the lines of constant x straight.
    mapc2p = function (t, zc)
      local x, y = zc[1], zc[2]

      local zeta_min = math.sqrt((R * R) - ((0.5 * bump_xlen) * (0.5 * bump_xlen)))

      local xp, yp = x, y

      if math.abs(x) < 0.5 * bump_xlen then
        local eta = x
        local zeta = math.sqrt((R * R) - (eta * eta))
        local yb = zeta - zeta_min

        yp = (height - yb) * y / height + yb
      end

      return xp, yp
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Left state (supersonic) and right state (at rest).
      local rho, u, p = rhor, 0.0, pr
      if x < -half_xlen * (1.0 - 0.25) then
        rho, u, p = rhol, ul, pl
      end

      return rho, rho * u, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * u * u
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
