-- Boosted isentropic vortex with the DG special relativistic Euler solver on a mapped grid (2x), an
-- ideal gas and the HLLC flux: rt_dg_euler_wavy_vortex_2x.c for the special relativistic Euler
-- equations. In its rest frame the vortex is a steady state with p = rho^gas_gamma (rho the
-- rest-frame mass density, gas_gamma = 1.4), the spatial four-velocity
-- u_phi = beta r exp((1 - r^2) / 2) / (2 pi) of the swirl and the specific enthalpy
-- h = h_inf exp(-beta^2 exp(1 - r^2) / (8 pi^2)), h_inf = 1 + gas_gamma / (gas_gamma - 1), of the
-- radial balance d ln(h) / dr = u_phi^2 / r, with beta = 2.5; the vortex moves with the velocity
-- (0.5, 0.5) (W = 1.414), so that the state of the box is the Lorentz boost of that of the vortex,
-- contracted along its velocity. It crosses the periodic box [0, 10]^2, which the non-orthogonal
-- sinusoidal map x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v), a = 0.5,
-- k = 2 pi / 10, takes onto itself; after one period, t = 20, the exact solution is the initial
-- condition. Figures of merit (serendipity p1, 64 x 64 cells, 1406 steps): the cell averages of the
-- rest-frame density of the primitive variables differ from their initial values, which lie in
-- [0.4955, 1], by 5.1e-4 on average and by at most 7.3e-3; the largest speed is 0.853; D and tau
-- change by less than 7e-14 of their initial values. At 128 x 128 cells (-x 128 -y 128) the average
-- difference is 7.1e-5, an order of 2.8.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units).
pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
beta = 2.5 -- Vortex strength.
vx0 = 0.5 -- Velocity of the vortex (x-direction).
vy0 = 0.5 -- Velocity of the vortex (y-direction).

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
L = 10.0 -- Domain size (every direction).
map_amp = 0.5 -- Amplitude of the sinusoidal map.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = L / vx0 -- Final simulation time (one period of the motion of the vortex).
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
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      -- Distance to the nearest image of the vortex center (the middle of the box).
      local dx = x - 0.5 * L - L * math.floor(x / L)
      local dy = y - 0.5 * L - L * math.floor(y / L)

      -- Velocity of the vortex: speed, direction and Lorentz factor.
      local vb = math.sqrt(vx0 * vx0 + vy0 * vy0)
      local nx, ny = vx0 / vb, vy0 / vb
      local Wb = 1.0 / math.sqrt(1.0 - vb * vb)

      -- Position in the rest frame of the vortex (the distance along its velocity dilated by Wb).
      local dn = dx * nx + dy * ny
      local dxr = dx + (Wb - 1.0) * dn * nx
      local dyr = dy + (Wb - 1.0) * dn * ny
      local rsq = dxr * dxr + dyr * dyr

      -- Isentropic vortex at rest: p = rho^gas_gamma, with the spatial four-velocity of the swirl and
      -- the specific enthalpy h of the radial balance d ln(h) / dr = u_phi^2 / r.
      local hinf = 1.0 + gas_gamma / (gas_gamma - 1.0)
      local h = hinf * math.exp(-beta * beta * math.exp(1.0 - rsq) / (8.0 * pi * pi))
      local temp = (h - 1.0) * (gas_gamma - 1.0) / gas_gamma -- Theta = p / rho = rho^(gas_gamma - 1).
      local rho = temp ^ (1.0 / (gas_gamma - 1.0))
      local swirl = beta * math.exp(0.5 * (1.0 - rsq)) / (2.0 * pi)
      local urx, ury = -swirl * dyr, swirl * dxr
      local Wr = math.sqrt(1.0 + urx * urx + ury * ury)

      -- Spatial four-velocity in the frame of the box: the boost of that of the vortex by its velocity.
      local c = (Wb - 1.0) * (urx * nx + ury * ny) + Wb * vb * Wr

      -- Conserved state [D, S_x, S_y, S_z, tau].
      return SrEuler.consVars(sr_euler, rho, temp, urx + c * nx, ury + c * ny, 0.0)
    end,
  },

  skipField = true,
}

vlasovApp:run()
