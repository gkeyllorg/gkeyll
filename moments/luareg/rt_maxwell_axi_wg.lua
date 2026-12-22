-- Standing mode in a wedge of a coaxial waveguide with the finite-volume Maxwell solver on a mapped
-- grid (3x). The grid (r, theta, z) on [2, 5] x [-0.1, 0.1] x [0, 10] is mapped by mapc2p to a
-- wedge of the space between two cylinders, with perfectly conducting walls at r = 2 and r = 5,
-- wedge edges in theta (the field beyond an edge is that of the opposite edge with E and B rotated
-- by the angle of the wedge) and z periodic. It carries the axisymmetric TM mode E_z = R(r) cos(kz
-- z), E_r = -(kz / kc^2) R'(r) sin(kz z), with kz = 2 pi / 10, R a combination of Bessel functions
-- of order 0 of kc r vanishing at both walls and kc^2 = w^2 - kz^2, at frequency w = 1.21217; the
-- fields are the Cartesian components (E_x, E_y, E_z, B_x, B_y, B_z). It is advanced for two
-- periods, after which the field must coincide with its initial state. Finite-volume counterpart of
-- vlasov/creg/rt_dg_maxwell_axi_wg_3x.c. After two periods the cell averages return to their
-- initial state to 4.6e-2 in the relative L2 norm (each cell weighted by its volume), with the
-- energy lower by 8.7e-2.

local Moments = G0.Moments

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.

w_mode = 1.212168982106865 -- Frequency of wave mode.
a_coeff = 1.0 -- Bessel function coefficient (first kind).
b_coeff = -0.351948050727361 -- Bessel function coefficient (second kind).

ffi = require "ffi"
ffi.cdef [[
  double jn(int, double);
  double yn(int, double);
]]

-- Simulation parameters.
Nr = 32 -- Cell count (radial direction).
Ntheta = 2 -- Cell count (angular direction).
Nz = 96 -- Cell count (axial direction).
Lr = 3.0 -- Domain size (radial direction).
Ltheta = 0.2 -- Domain size (angular direction).
Lz = 10.0 -- Domain size (axial direction).
cfl_frac = 0.9 -- CFL coefficient.

-- Derived physical quantities (using normalized code units).
kz = 2.0 * pi / Lz -- Wavenumber of wave mode along the axis.
kc = math.sqrt(w_mode * w_mode - kz * kz) -- Radial wavenumber of wave mode.
t_period = 2.0 * pi / w_mode -- Time period of wave mode.

t_end = 2.0 * t_period -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 1 -- Number of times to calculate field energy.
integrated_mom_calcs = 1 -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 2.0, -0.5 * Ltheta, 0.0 },
  upper = { 2.0 + Lr, 0.5 * Ltheta, Lz },
  cells = { Nr, Ntheta, Nz },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Moments.Geometry.new {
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

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y, z = xn[1], xn[2], xn[3]
      local r, theta = math.sqrt(x * x + y * y), math.atan2(y, x)

      -- E_z = R(r) cos(kz z) and, from div E = 0, E_r = -(kz / kc^2) R'(r) sin(kz z), with
      -- R = a J_0(kc r) + b Y_0(kc r) and R' = -kc (a J_1(kc r) + b Y_1(kc r)).
      local Er = (kz / kc) * ((a_coeff * ffi.C.jn(1, kc * r)) + (b_coeff * ffi.C.yn(1, kc * r))) *
        math.sin(kz * z)

      local Ex = Er * math.cos(theta) -- Total electric field (x-direction).
      local Ey = Er * math.sin(theta) -- Total electric field (y-direction).
      -- Total electric field (z-direction).
      local Ez = ((a_coeff * ffi.C.jn(0, kc * r)) + (b_coeff * ffi.C.yn(0, kc * r))) *
        math.cos(kz * z)

      local Bx = 0.0 -- Total magnetic field (x-direction).
      local By = 0.0 -- Total magnetic field (y-direction).
      local Bz = 0.0 -- Total magnetic field (z-direction).

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,

    evolve = true, -- Evolve field?
    limiter = G0.WaveLimiter.NoLimiter,
    bcx = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } }, -- PEC wall boundary conditions (radial direction).
  }
}

momentApp:run()
