-- Standing mode in an annular waveguide with the Maxwell solver on a mapped grid (2x). The grid
-- (r, theta) on [2, 5] x [0, 2 pi] is mapped by mapc2p to the annulus in the plane, with perfectly
-- conducting walls at r = 2 and r = 5 and theta periodic, and carries the m = 2 TM mode
-- E_z = R(r) cos(2 theta), R a combination of Bessel functions of order 2 vanishing at both walls,
-- at frequency 1.19319; the fields are the Cartesian components (E_x, E_y, E_z, B_x, B_y, B_z). It
-- is advanced for two periods, after which the field must coincide with its initial state.
-- Discontinuous Galerkin counterpart of rt_maxwell_annular_wg (finite volume, same mode).
-- After two periods the field returns to its initial state to 5.2e-5 in the relative L2 norm (each
-- cell weighted by its area), with the energy conserved to 6.6e-6. The initial energy is that of
-- the mode, (pi/2) int_2^5 R^2 r dr, to 6.6e-11. On twice the cells in each direction the
-- finite-volume counterpart returns to its initial state to 3e-2. This Lua run matches C to
-- round-off.
local Vlasov = G0.Vlasov

pi = math.pi -- Pi.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.

w_mode = 1.19318673737701 -- Frequency of wave mode.
bessel_order = 2 -- Bessel function order.
a_coeff = 1.0 -- Bessel function coefficient (first kind).
b_coeff = 0.9904672582498093 -- Bessel function coefficient (second kind).
t_period = 2.0 * pi / w_mode -- Time period of wave mode.

-- Bessel functions of integer order from the C math library.
ffi = require "ffi"
ffi.cdef [[
  double jn(int, double);
  double yn(int, double);
]]

Nr = 16 -- Cell count (radial direction).
Ntheta = 96 -- Cell count (angular direction).
Lr = 3.0 -- Domain size (radial direction).
Ltheta = 2.0 * pi -- Domain size (angular direction).
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 2.0 * t_period -- Final simulation time.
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
  lower = { 2.0, 0.0 },
  upper = { 2.0 + Lr, Ltheta },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Computational coordinates (r, theta) to physical coordinates (x, y).
    mapc2p = function (t, zc)
      local r, theta = zc[1], zc[2]

      return r * math.cos(theta), r * math.sin(theta)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Field (Maxwell).
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    -- Initial conditions function (E, B, phi, psi).
    init = function (t, xn)
      -- Physical coordinates (x, y): cos(2 theta) = (x^2 - y^2)/r^2.
      local x, y = xn[1], xn[2]
      local r2 = x * x + y * y
      local r = math.sqrt(r2)

      local Ez_radial = (a_coeff * ffi.C.jn(bessel_order, r * w_mode)) +
        (b_coeff * ffi.C.yn(bessel_order, r * w_mode))
      local Ez = Ez_radial * (x * x - y * y) / r2

      return 0.0, 0.0, Ez, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
  }
}

vlasovApp:run()
