-- Supersonic relativistic flow over a circular-arc bump on the lower wall of a channel with the DG
-- special relativistic Euler solver on a mapped grid (2x), an ideal gas, the HLLC flux and the
-- characteristic slope limiter: rt_dg_euler_bump_in_channel_2x.c for the special relativistic Euler
-- equations. The channel [-2, 2] x [0, 2] has an arc of radius 5 over |x| < 1 on its lower wall,
-- and the map keeps the lines of constant x straight; the evolved state is
-- J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in the Cartesian
-- components. A flow with (rho, v, p) = (1, 0.8, 1), rho the rest-frame mass density,
-- gas_gamma = 1.4, fills x < -1.5 and enters a gas at rest with rho = p = 1e-5; the lower wall
-- reflects and the other edges copy. Its sound speed is c_s = 0.5578
-- (c_s^2 = gas_gamma p / (rho h), h = 1 + gas_gamma / (gas_gamma - 1) p / rho) and its relativistic
-- Mach number 1.98 (M = (W v) / (W_s c_s), W_s = 1 / sqrt(1 - c_s^2)). The limiter acts on the
-- state without the Jacobian and keeps the cell averages of the evolved state. By t = 15 the flow
-- is steady: a shock from the leading edge of the bump, an expansion over it and a shock from its
-- trailing edge. Figures of merit (serendipity p1, 120 x 60 cells, 2273 steps), from the cell
-- averages of the primitive variables: the density of the cells lies in [0.487, 1.832]; the
-- pressure of the cells along the lower wall peaks at 2.386 at x = -0.950, where the relativistic
-- Rankine-Hugoniot conditions of a stationary oblique shock (as in rt_dg_sr_euler_superwedge_2x.c)
-- for the deflection 11.537 degrees of the leading edge give 2.426; between t = 13.5 and t = 15 the
-- mass in the channel changes by less than 3e-8 of its value.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rhol = 1.0 -- Left rest-frame mass density.
pl = 1.0 -- Left fluid pressure.
rhor = 1e-5 -- Right rest-frame mass density.
pr = 1e-5 -- Right fluid pressure.

-- Derived physical quantities (using normalized code units).
vl = 0.8 -- Left fluid velocity.

-- Simulation parameters.
Nx = 120 -- Cell count (x-direction).
Ny = 60 -- Cell count (y-direction).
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
t_end = 15.0 -- Final simulation time.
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
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Left state (supersonic) and right state (at rest).
      local rho, v, p = rhor, 0.0, pr
      if x < -half_xlen * (1.0 - 0.25) then
        rho, v, p = rhol, vl, pl
      end

      local W = 1.0 / math.sqrt(1.0 - v * v) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau].
      return SrEuler.consVars(sr_euler, rho, p / rho, W * v, 0.0, 0.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
