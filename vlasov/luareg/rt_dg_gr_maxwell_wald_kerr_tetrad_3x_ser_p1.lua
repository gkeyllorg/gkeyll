-- Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
-- (3x). Cartesian Kerr-Schild geometry of a spacetime object with M = 1 and a = 0.95 M; the field
-- A = (B_0/2) (psi + 2 a eta) of the axial and time Killing vectors psi and eta, uniform with
-- B_0 = 1 along z at infinity, is an exact stationary vacuum solution (Wald 1974). The box lies off
-- the axis of the hole, outside the ring singularity, with its inner part inside the horizon, and
-- fixed-function conditions hold the solution on all faces. Advanced for five time units, the field
-- must remain stationary.
-- Upwind flux of the Riemann problem in the locally flat frame of each face; variant of
-- rt_dg_gr_maxwell_wald_kerr_3x with the other Riemann solver. Over five time units the field
-- changes by 2.3e-3 in the relative L2 norm and the field energy by 5.6e-4.
local Vlasov = G0.Vlasov

epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.95 -- Black-hole spin parameter a/M.
B_0 = 1.0 -- Asymptotic magnetic field strength.

Nx = 16 -- Cell count (x-direction).
Ny = 16 -- Cell count (y-direction).
Nz = 16 -- Cell count (z-direction).
x_lo = 1.5 * mass_bh -- Lower edge (x-direction).
x_up = 5.5 * mass_bh -- Upper edge (x-direction).
y_lo = -2.0 * mass_bh -- Lower edge (y-direction).
y_up = 2.0 * mass_bh -- Upper edge (y-direction).
z_lo = -2.0 * mass_bh -- Lower edge (z-direction).
z_up = 2.0 * mass_bh -- Upper edge (z-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Geometry: Kerr in Cartesian Kerr-Schild coordinates.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh } }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo, y_lo, z_lo },
  upper = { x_up, y_up, z_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  spacetime = spacetime,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Field (GR Maxwell, D and B).
  field = Vlasov.Field.new {
    fieldID = G0.FieldModel.GR,
    rpType = G0.MaxwellRP.Roe,
    upwindTau = 1.0,
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 1.0, -- chi = c*elcErrorSpeedFactor = 1.
    mgnErrorSpeedFactor = 1.0, -- gamma = c*mgnErrorSpeedFactor = 1.
    K_phi = 1.0, -- Damping constant (electric field).
    K_psi = 1.0, -- Damping constant (magnetic field).

    -- Initial conditions function (contravariant D^i, B^i, phi, psi).
    init = function (t, xn)
      local x, y, z = xn[1], xn[2], xn[3]
      local M = mass_bh
      local a = mass_bh * spin_bh
      local a2 = a * a

      -- Kerr-Schild radius, r^4 - (x^2 + y^2 + z^2 - a^2) r^2 - a^2 z^2 = 0, and its gradient.
      local R2 = x * x + y * y + z * z
      local r2 = 0.5 * (R2 - a2 + math.sqrt((R2 - a2) * (R2 - a2) + 4.0 * a2 * z * z))
      local r = math.sqrt(r2)
      local den = r2 * r2 + a2 * z * z
      local dr = { x * r2 * r / den, y * r2 * r / den, z * (r2 + a2) * r / den }

      -- Kerr-Schild metric g = eta + 2 H l l: H = M r^3/(r^4 + a^2 z^2) and the null vector
      -- l = (1, (r x + a y)/(r^2 + a^2), (r y - a x)/(r^2 + a^2), z/r), with their gradients
      -- (dl[j][i] = d_j l_i).
      local S = r2 + a2
      local H = M * r2 * r / den
      local l = { (r * x + a * y) / S, (r * y - a * x) / S, z / r }
      local dH, dS, dl = {}, {}, {}
      for j = 1, 3 do
        local dden = 4.0 * r2 * r * dr[j] + (j == 3 and 2.0 * a2 * z or 0.0)
        dH[j] = M * (3.0 * r2 * dr[j] * den - r2 * r * dden) / (den * den)
        dS[j] = 2.0 * r * dr[j]
        dl[j] = {
          (dr[j] * x + (j == 1 and r or 0.0) + (j == 2 and a or 0.0) - l[1] * dS[j]) / S,
          (dr[j] * y + (j == 2 and r or 0.0) - (j == 1 and a or 0.0) - l[2] * dS[j]) / S,
          ((j == 3 and 1.0 or 0.0) - l[3] * dr[j]) / r,
        }
      end

      -- Wald's potential A_mu = (B_0/2) (psi_mu + 2 a eta_mu)
      --   = (B_0/2) (-2 a, -y, x, 0) + Phi l_mu,
      -- with Phi = a B_0 H (2 - (x^2 + y^2)/(r^2 + a^2)).
      local rho2 = x * x + y * y
      local drho2 = { 2.0 * x, 2.0 * y, 0.0 }
      local q = 2.0 - rho2 / S
      local Phi = a * B_0 * H * q
      local dPhi = {}
      for j = 1, 3 do
        local dq = -(drho2[j] * S - rho2 * dS[j]) / (S * S)
        dPhi[j] = a * B_0 * (dH[j] * q + H * dq)
      end

      -- curl A = B_0 z + grad(Phi) x l + Phi curl(l).
      local curlA = {
        dPhi[2] * l[3] - dPhi[3] * l[2] + Phi * (dl[2][3] - dl[3][2]),
        dPhi[3] * l[1] - dPhi[1] * l[3] + Phi * (dl[3][1] - dl[1][3]),
        B_0 + dPhi[1] * l[2] - dPhi[2] * l[1] + Phi * (dl[1][2] - dl[2][1]),
      }

      -- 3+1 split (|l| = 1): sqrt(gamma) = 1/alpha = sqrt(1 + 2 H), beta^i = 2 H l_i/(1 + 2 H) and
      -- gamma^ij = delta_ij - 2 H l_i l_j/(1 + 2 H).
      local sqrt_gamma = math.sqrt(1.0 + 2.0 * H)
      local alpha = 1.0 / sqrt_gamma
      local beta = {
        2.0 * H * l[1] / (1.0 + 2.0 * H),
        2.0 * H * l[2] / (1.0 + 2.0 * H),
        2.0 * H * l[3] / (1.0 + 2.0 * H),
      }

      -- D_i = (F_it - F_ij beta^j)/alpha with F_it = d_i A_t = d_i Phi and
      -- F_ij beta^j = (beta x curl A)_i; B^i = (curl A)^i/sqrt(gamma).
      local D_cov = {
        (dPhi[1] - (beta[2] * curlA[3] - beta[3] * curlA[2])) / alpha,
        (dPhi[2] - (beta[3] * curlA[1] - beta[1] * curlA[3])) / alpha,
        (dPhi[3] - (beta[1] * curlA[2] - beta[2] * curlA[1])) / alpha,
      }
      local lD = l[1] * D_cov[1] + l[2] * D_cov[2] + l[3] * D_cov[3]
      local fac = 2.0 * H * lD / (1.0 + 2.0 * H)

      return D_cov[1] - fac * l[1], D_cov[2] - fac * l[2], D_cov[3] - fac * l[3],
        curlA[1] / sqrt_gamma, curlA[2] / sqrt_gamma, curlA[3] / sqrt_gamma, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
    bcy = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
    bcz = { lower = { type = G0.FieldBc.bcFixedFunc }, upper = { type = G0.FieldBc.bcFixedFunc } },
  }
}

vlasovApp:run()
