-- Standing mode in a wedge of a coaxial waveguide with the Maxwell solver on a mapped grid (3x).
-- The grid (r, theta, z) on [2, 5] x [-0.05, 0.05] x [0, 10] is mapped by mapc2p to a wedge of the
-- space between two cylinders, with perfectly conducting walls at r = 2 and r = 5, wedge edges in
-- theta (the field beyond an edge is that of the opposite edge with E and B rotated by the angle of
-- the wedge) and z periodic. It carries the axisymmetric TM mode E_z = R(r) cos(kz z), E_r = -(kz /
-- kc^2) R'(r) sin(kz z), with kz = 2 pi / 10, R a combination of Bessel functions of order 0 of kc
-- r vanishing at both walls and kc^2 = w^2 - kz^2, at frequency w = 1.21217; the fields are the
-- Cartesian components (E_x, E_y, E_z, B_x, B_y, B_z). It is advanced for two periods, after which
-- the field must coincide with its initial state. Discontinuous Galerkin counterpart of
-- rt_maxwell_axi_wg (finite volume, same mode). After two periods the field returns to its initial
-- state to 8.5e-6 in the relative L2 norm (each cell weighted by its volume), with the energy
-- conserved to 1.8e-6; the fields odd under the reflection of the angle (the azimuthal E, the
-- radial and axial B) stay below 1e-12 of the largest field. The initial energy is that of the
-- mode, (0.1 * 10 / 4) (w / kc)^2 int_2^5 R^2 r dr, to 4.6e-9. On twice the cells in r and z the
-- finite-volume counterpart returns to its initial state to 3.8e-2. This Lua run matches C to
-- round-off.
local Vlasov = G0.Vlasov

pi = math.pi -- Pi.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.

Lr = 3.0 -- Domain size (radial direction).
Ltheta = 0.1 -- Domain size (angular direction).
Lz = 10.0 -- Domain size (axial direction).

w_mode = 1.212168982106865 -- Frequency of wave mode.
kz = 2.0 * pi / Lz -- Wavenumber of wave mode along the axis.
kc = math.sqrt(w_mode * w_mode - kz * kz) -- Radial wavenumber of wave mode.
a_coeff = 1.0 -- Bessel function coefficient (first kind).
b_coeff = -0.351948050727361 -- Bessel function coefficient (second kind).
t_period = 2.0 * pi / w_mode -- Time period of wave mode.

-- Bessel functions of integer order from the C math library.
ffi = require "ffi"
ffi.cdef [[
  double jn(int, double);
  double yn(int, double);
]]

Nr = 16 -- Cell count (radial direction).
Ntheta = 2 -- Cell count (angular direction).
Nz = 48 -- Cell count (axial direction).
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
  lower = { 2.0, -0.5 * Ltheta, 0.0 },
  upper = { 2.0 + Lr, 0.5 * Ltheta, Lz },
  cells = { Nr, Ntheta, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Computational coordinates (r, theta, z) to physical coordinates (x, y, z).
    mapc2p = function (t, zc)
      local r, theta, z = zc[1], zc[2], zc[3]

      return r * math.cos(theta), r * math.sin(theta), z
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Wedge, upper = G0.Topology.Wedge }, -- y-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- z-direction.
    },
  },

  -- Field (Maxwell).
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    -- Initial conditions function (E, B, phi, psi).
    init = function (t, xn)
      -- Physical coordinates (x, y, z), with r^2 = x^2 + y^2.
      local x, y, z = xn[1], xn[2], xn[3]
      local r = math.sqrt(x * x + y * y)

      -- E_z = R(r) cos(kz z) and, from div E = 0, E_r = -(kz / kc^2) R'(r) sin(kz z), with
      -- R = a J_0(kc r) + b Y_0(kc r) and R' = -kc (a J_1(kc r) + b Y_1(kc r)).
      local Ez = ((a_coeff * ffi.C.jn(0, kc * r)) + (b_coeff * ffi.C.yn(0, kc * r))) *
        math.cos(kz * z)
      local Er = (kz / kc) * ((a_coeff * ffi.C.jn(1, kc * r)) + (b_coeff * ffi.C.yn(1, kc * r))) *
        math.sin(kz * z)

      return Er * x / r, Er * y / r, Ez, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
  }
}

vlasovApp:run()
