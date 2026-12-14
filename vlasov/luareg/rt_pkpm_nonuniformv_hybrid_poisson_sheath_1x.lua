-- Sheath formation with PKPM ions on a nonuniform velocity grid and a nonuniform position grid, an
-- Euler (5-moment, gas_gamma = 5/3) electron fluid and the Poisson field (1x):
-- rt_pkpm_hybrid_poisson_sheath_1x with the velocity map of
-- vlasov/creg/rt_vlasov_nonuniformv_neut_bgk_sodshock_1x1v.c for the ions.
-- Half domain: symmetry plane at x = 0 (reflecting ions and electrons, zero normal field),
-- absorbing grounded wall at x = Lx (phi = 0). The absorbing wall of the electron fluid is a
-- boundary flux: that of the electrons of the Maxwellian of the wall cell that move toward the wall
-- (none come back). A boundary-flux source of each species replaces the ions lost to the wall, and
-- a BGK-form temperature source (for the electrons its moments) at the source temperature acts
-- upstream (x < L_nu) to hold the pre-sheath plasma at that temperature. LBO self-collisions of the
-- ions act upstream as well (nu_ii = 0.02 omega_pe for x < L_nu), and the ions and the electron
-- fluid exchange momentum and energy with Spitzer frequencies computed from the local moments
-- (nu_ei = 0.043 omega_pe at the reference density and the source temperatures; one backward-Euler
-- step in each SSP-RK3 stage). The static guide field along x sets b of the ions. Run to t =
-- 1000/omega_pe.
-- Both maps act on the ions. The position map clusters the cells at the wall. The quadratic
-- velocity map w = vx_lin_ion z + (vx_max_ion - vx_lin_ion) z |z| of the computational grid z in
-- [-1, 1] clusters the cells at w = 0: the 16 cells are 0.35 wide at the origin and 0.90 wide at
-- |w| = 5 (0.625 on the uniform grid). It is continuous and linear in each cell, the distributions
-- are stored with its Jacobian (and with that of the position map), the reflection at the symmetry
-- plane pairs the mirrored cells of the map, and the LBO recovers across cells of unequal width.
-- Figures of merit at t = 1000 (16 x 16 cells): midplane-to-wall potential drop e*dphi/Te = 2.100,
-- ion wall flux / (n_mid c_s) = 0.500, ion speed at the wall / c_s = 1.757, with c_s = sqrt((Te +
-- Ti)/mi); the ion temperature at x = 0 is 0.918 Ti0.
-- rt_pkpm_hybrid_poisson_sheath_1x, on the uniform velocity grid with the same cell counts, gives
-- 2.098, 0.500, 1.757 and 0.918.

local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 100.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.

n0 = 1.0 -- Reference number density.
Te_over_Ti = 1.0 -- Electron temperature / ion temperature.
B0 = 1.0 -- Reference magnetic field strength.
gas_gamma = 5.0 / 3.0 -- Adiabatic index of the electron fluid.

-- Derived physical quantities (using normalized code units).
vte = 1.0 -- Electron thermal velocity.
vti = vte / math.sqrt(Te_over_Ti * mass_ion) -- Ion thermal velocity.

lambda_D = math.sqrt(epsilon0 * vte * vte * mass_elc / (n0 * charge_ion * charge_ion)) -- Electron Debye length.
omega_pe = math.sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)) -- Electron plasma frequency.
nu_ii = vti / (5.0 * lambda_D) -- Ion-ion collision frequency (upstream).
nu_Q_elc = vte / (5.0 * lambda_D) -- Rate of the electron temperature source (upstream).
nu_Q_ion = vti / (5.0 * lambda_D) -- Rate of the ion temperature source (upstream).

-- Simulation parameters.
Nx = 16 -- Cell count (configuration space: x-direction).
Nvx = 16 -- Cell count (velocity space: normalized parallel velocity w).
Lx = 64.0 * lambda_D -- Domain size (configuration space: x-direction).
Ls = 40.0 * lambda_D -- Extent of the source region.
L_nu = 32.0 * lambda_D -- Extent of the collisional and temperature-source region.
map_A = 0.8 -- Amplitude of the position map clustering the cells at the wall.
vx_max_ion = 5.0 -- Domain boundary (ion velocity space: w = v_par/xi).
vx_lin_ion = 2.5 -- Velocity map: slope at the origin.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 1000.0 / omega_pe -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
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
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },

  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coordinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Position map clustering the cells at the wall (x = Lx): the cell size goes from
    -- (1 + A) Lx/Nx at the symmetry boundary to (1 - A) Lx/Nx at the wall.
    mapc2pPos = {
      {
        pmap = function (t, xn)
          local xc = xn[1]

          return (1.0 + map_A) * xc - map_A * (xc * xc) / Lx
        end
      },
    },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Electrons: an Euler fluid with the HLLC flux.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions.
    init = function (t, xn)
      local rho = mass_elc * n0 -- Electron mass density.
      local E = rho * vte * vte / (gas_gamma - 1.0) -- Electron total energy density (no flow).

      return rho, 0.0, 0.0, 0.0, E
    end,

    -- Collisions with the ions through the exchange of the fluid states: the frequencies are
    -- computed from the local moments.
    collisions = {
      numCrossCollisions = 1,
      collideWith = { "ion" }
    },

    -- Source profile: a density 2 (Ls - x)/Ls inside the source region (it integrates to Ls,
    -- so the boundary-flux source replaces the wall losses exactly), at the plasma
    -- temperature and without drift.
    source = {
      sourceID = G0.Source.BoundaryFlux,
      sourceLength = Ls,
      sourceSpecies = "ion",
      writeSource = true,

      numSources = 1,
      projections = {
        {
          projectionID = G0.Projection.LTE,

          densityInit = function (t, xn)
            local x = xn[1]
            local n = 0.0

            if x < Ls then
              n = 2.0 * (Ls - x) / Ls -- Source number density (inside the source region).
            end

            return n
          end,

          temperatureInit = function (t, xn)
            return mass_elc * vte * vte -- Electron source temperature.
          end,

          driftVelocityInit = function (t, xn)
            return 0.0, 0.0, 0.0 -- Source drift velocity.
          end
        }
      }
    },

    -- Temperature source: rate nu_Q_elc upstream (x < L_nu), vanishing over 6 lambda_D towards
    -- the region next to the wall, at the source temperature.
    sourceBGK = {
      rateProfile = function (t, xn)
        local x = xn[1]

        return nu_Q_elc / (1.0 + math.exp((x - L_nu) / (6.0 * lambda_D)))
      end,

      tempShape = function (t, xn)
        return mass_elc * vte * vte -- Electron source temperature.
      end
    },

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcAbsorb } } -- Symmetry boundary and absorbing wall (x-direction).
  },

  -- Ions.
  ion = Vlasov.PKPMSpecies.new {
    charge = charge_ion, mass = mass_ion,

    kinetic = {
      -- Velocity space grid (computational).
      lower = { -1.0 },
      upper = { 1.0 },
      cells = { Nvx },

      -- Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
      mapc2pVel = {
        {
          vmap = function (t, xn)
            local wc = xn[1]
            return vx_lin_ion * wc + (vx_max_ion - vx_lin_ion) * wc * math.abs(wc)
          end
        }
      },

      -- Initial conditions.
      numInit = 1,
      projections = {
        {
          projectionID = G0.Projection.Func,

          init = function (t, xn)
            local w = xn[2] -- Normalized parallel velocity w = v_par/xi.

            -- Normalized isotropic Maxwellian: F = exp(-w^2/2)/sqrt(2 pi) (M0 = 1, M2 = 1) and
            -- G = (T_perp/T) F = F; the density and temperature enter through the fluid state.
            local F = math.exp(-0.5 * w * w) / math.sqrt(2.0 * math.pi)

            return F, F, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
          end
        }
      },

      -- Self collisions: frequency nu_ii upstream (x < L_nu), vanishing over 6 lambda_D towards the
      -- region next to the wall. The cross-species frequencies are computed from the local moments.
      collisions = {
        collisionID = G0.Collisions.LBO,

        selfNu = function (t, xn)
          local x = xn[1]

          return nu_ii / (1.0 + math.exp((x - L_nu) / (6.0 * lambda_D)))
        end,

        numCrossCollisions = 1,
        collideWith = { "elc" }
      },

      -- Temperature source: rate nu_Q_ion upstream (x < L_nu), vanishing over 6 lambda_D towards
      -- the region next to the wall, at the source temperature.
      sourceBGK = {
        rateProfile = function (t, xn)
          local x = xn[1]

          return nu_Q_ion / (1.0 + math.exp((x - L_nu) / (6.0 * lambda_D)))
        end,

        tempShape = function (t, xn)
          return mass_ion * vti * vti -- Ion source temperature.
        end
      },

      -- Source profile: the same density as the electrons' (the rate follows the ion wall
      -- losses), at the plasma temperature and without drift.
      source = {
        sourceID = G0.Source.BoundaryFlux,
        sourceLength = Ls,
        sourceSpecies = "ion",
        writeSource = true,

        numSources = 1,
        projections = {
          {
            projectionID = G0.Projection.LTE,

            densityInit = function (t, xn)
              local x = xn[1]
              local n = 0.0

              if x < Ls then
                n = 2.0 * (Ls - x) / Ls -- Source number density (inside the source region).
              end

              return n
            end,

            temperatureInit = function (t, xn)
              return mass_ion * vti * vti -- Ion source temperature.
            end,

            driftVelocityInit = function (t, xn)
              return 0.0, 0.0, 0.0 -- Source drift velocity.
            end
          }
        }
      },

      -- Symmetry boundary and absorbing wall (x-direction).
      bcx = {
        lower = {
          type = G0.SpeciesBc.bcReflect
        },
        upper = {
          type = G0.SpeciesBc.bcAbsorb
        }
      }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local rho = mass_ion * n0 -- Ion mass density.
        local E = 1.5 * rho * vti * vti -- Ion total energy density (no flow).

        return rho, 0.0, 0.0, 0.0, E
      end,

      bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcAbsorb } } -- Symmetry boundary and absorbing wall (x-direction).
    },

    evolve = true -- Evolve species?
  },

  -- Field: the electrostatic potential, symmetric at x = 0 and grounded at the wall.
  field = Vlasov.Field.new {
    fieldID = G0.FieldModel.Phi,
    epsilon0 = epsilon0,

    poissonBcs = {
      lowerType = {
        G0.PoissonBc.bcNeumann
      },
      upperType = {
        G0.PoissonBc.bcDirichlet
      },
      lowerValue = {
        0.0
      },
      upperValue = {
        0.0
      }
    },

    -- Static external guide field along x (b = x_hat).
    externalFieldInit = function (t, xn)
      return 0.0, 0.0, 0.0, B0, 0.0, 0.0
    end
  }
}

vlasovApp:run()
