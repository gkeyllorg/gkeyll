-- Circularly polarized Alfven wave with its wave vector at the angle alpha = atan(2) from x (the
-- guide field B_0 = 0.05 along it, the wave field across it), wavelength 1, for the 5-moment
-- equations (two Euler fluids and Maxwell's equations) with the DG solver of the Vlasov app
-- (serendipity p1): an exact nonlinear solution in which the wave field delta B = 0.1 B_0 rotates
-- about the guide field, each species moves along the wave field with u_s = -(omega / k) (delta B /
-- B_0) / (1 - omega / Omega_s), the electric field E = -(omega / k) delta B is a quarter of a turn
-- ahead of the wave field, and the densities and pressures are uniform. m_i / m_e = 1836.2, c = 1,
-- v_A / c = 0.05 and q_i / m_i = 100 (k d_i = 6.28e-2): the frequency on the ion-cyclotron branch,
-- the root of omega^2 [mu_0 sum_s rho_s / (B_0^2 (1 - omega / Omega_s)) + epsilon_0 mu_0] = k^2, is
-- 0.9680 k v_A (the ion inertia lowers it by 3.1e-2, the displacement current by 1.2e-3); it tends
-- to k v_A, the frequency of the MHD wave of vlasov/creg/rt_dg_mhd_cp_alfven_2x.c, as q_i / m_i
-- grows and v_A / c falls. Periodic box sqrt(5) x sqrt(5)/2 (one wavelength along x and along y),
-- 64 x 32 cells, one period, HLLC fluxes, for the field the central flux plus a quarter of the
-- upwind penalty of its Riemann solver (upwind_tau = 0.25), the implicit fluid-Maxwell source step,
-- cfl_frac 0.9, cleaning of the divergence of B (mgnErrorSpeedFactor = 1).
--
-- Figures of merit (3944 steps): after one period the exact solution is the initial condition. The
-- wave field of the cell averages (its component along (-sin(alpha), cos(alpha), 0) plus i B_z) has
-- the amplitude 0.99384 of the initial one and the phase error 2.5e-3 rad (leading); the L2
-- difference of the wave field from the initial one is 7.5e-3 of its norm, and the ion density
-- stays uniform to 1.0e-4. Finite-volume counterpart moments/creg/rt_5m_cp_alfven_2d.c: phase error
-- 1.6e-2 rad (lagging), L2 difference 1.7e-2. This Lua run matches the C twin
-- (vlasov/creg/rt_dg_5m_cp_alfven_2x.c) to round-off.

local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Ion mass.
charge_ion = 100.0 -- Ion charge.
mass_elc = 1.0 / 1836.2 -- Electron mass.
charge_elc = -charge_ion -- Electron charge.

n0 = 1.0 -- Number density.
p0 = 2.5e-5 -- Electron/ion pressure.
B0 = 0.05 -- Guide magnetic field (along the wave vector).
pert = 0.1 -- Amplitude of the wave field over the guide field.
wavelength = 1.0 -- Wavelength.
cos_alpha = 1.0 / math.sqrt(5.0) -- Cosine of the angle of the wave vector from the x-direction.
sin_alpha = 2.0 / math.sqrt(5.0) -- Sine of the angle of the wave vector from the x-direction.

-- Derived physical quantities (using normalized code units).
k = 2.0 * pi / wavelength -- Wave number.
rho_elc = n0 * mass_elc -- Electron mass density.
rho_ion = n0 * mass_ion -- Ion mass density.
Omega_elc = charge_elc * B0 / mass_elc -- Electron cyclotron frequency (signed).
Omega_ion = charge_ion * B0 / mass_ion -- Ion cyclotron frequency (signed).
-- Frequency of the wave on the ion-cyclotron branch, the root of
-- omega^2 [mu0 sum_s rho_s / (B0^2 (1 - omega / Omega_s)) + epsilon0 mu0] = k^2
-- by Newton's method from the MHD frequency k v_A.
omega = k * B0 / math.sqrt(mu0 * (rho_elc + rho_ion))
for iter = 1, 50 do
  local res_elc, res_ion = 1.0 - omega / Omega_elc, 1.0 - omega / Omega_ion
  local sum = mu0 * (rho_elc / res_elc + rho_ion / res_ion) / (B0 * B0) + epsilon0 * mu0
  local dsum = mu0 * (rho_elc / (Omega_elc * res_elc * res_elc) + rho_ion / (Omega_ion * res_ion * res_ion)) / (B0 * B0)
  omega = omega - (omega * omega * sum - k * k) / (2.0 * omega * sum + omega * omega * dsum)
end
u_elc = -(omega / k) * pert / (1.0 - omega / Omega_elc) -- Amplitude of the electron velocity.
u_ion = -(omega / k) * pert / (1.0 - omega / Omega_ion) -- Amplitude of the ion velocity.
E0 = -(omega / k) * pert * B0 -- Amplitude of the electric field.

-- Simulation parameters.
Nx = 64 -- Cell count (configuration space: x-direction).
Ny = 32 -- Cell count (configuration space: y-direction).
Lx = wavelength / cos_alpha -- Domain size (configuration space: x-direction).
Ly = wavelength / sin_alpha -- Domain size (configuration space: y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 2.0 * pi / omega -- Final simulation time (one period).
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
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,
  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Electrons.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- The velocity is along the wave field.
      local rho = n0 * mass_elc -- Electron mass density.
      local ux = -u_elc * cos_ph * sin_alpha -- Electron velocity (x-direction).
      local uy = u_elc * cos_ph * cos_alpha -- Electron velocity (y-direction).
      local uz = u_elc * sin_ph -- Electron velocity (z-direction).
      local Etot = p0 / (gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy + uz * uz) -- Electron total energy density.

      return rho, rho * ux, rho * uy, rho * uz, Etot
    end,
  },

  -- Ions.
  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- The velocity is along the wave field.
      local rho = n0 * mass_ion -- Ion mass density.
      local ux = -u_ion * cos_ph * sin_alpha -- Ion velocity (x-direction).
      local uy = u_ion * cos_ph * cos_alpha -- Ion velocity (y-direction).
      local uz = u_ion * sin_ph -- Ion velocity (z-direction).
      local Etot = p0 / (gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy + uz * uz) -- Ion total energy density.

      return rho, rho * ux, rho * uy, rho * uz, Etot
    end,
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    upwindTau = 0.25,
    mgnErrorSpeedFactor = 1.0,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- Electric field (a quarter of a turn ahead of the wave field).
      local Ex = E0 * sin_ph * sin_alpha
      local Ey = -E0 * sin_ph * cos_alpha
      local Ez = E0 * cos_ph
      -- Magnetic field (the guide field and the wave field).
      local Bx = B0 * cos_alpha - pert * B0 * cos_ph * sin_alpha
      local By = B0 * sin_alpha + pert * B0 * cos_ph * cos_alpha
      local Bz = pert * B0 * sin_ph

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,
  }
}

-- Run application.
vlasovApp:run()
