/* -*- c++ -*- */

// Fused 1-warp-per-cell cooperative device advance of the 2x3v p2 serendipity LBO Vlasov operator
// (gkyl_dg_lbo_vlasov_2x3v_p2_priv.h): adds the drag and diffusion volume and velocity-surface
// terms of the generated lbo_vlasov_{drag,diff}_*_2x3v_ser_p2 kernels in one launch. Its stack
// frame and spills per architecture are listed at LBO2_MIN_CTAS below.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_vlasov_2x3v_p2_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace
{

constexpr int LBO2_WARP = 32;
constexpr int LBO2_WARPS_PER_BLOCK = 4;
constexpr int LBO2_THREADS = LBO2_WARP * LBO2_WARPS_PER_BLOCK;
// Per-architecture code generation of lbo2_p2_advance_ker: the CTAs per SM its launch bounds ask
// for (capping its registers at 65536 / (LBO2_THREADS * CTAs)) and whether the velocity-direction
// loops of the drag and diffusion terms are unrolled. Rolled, the code keeps the per-cell
// direction arrays (v_strides, edges, w_vel, dv_vel) in local memory; unrolled, it needs 168
// (sm_80) and 96 (sm_90) registers to stay out of local memory. ptxas -v with the per-node drag
// upwinding (bytes; nvcc 13.2, and 13.1 where it differs):
//   sm_80, 6 CTAs, rolled:    80 registers, 120 B stack, 54/32 B spill stores/loads (13.1: 62/40)
//   sm_90, 5 CTAs, unrolled:  96 registers,   0 B stack,  0 B spills (13.1)
//   sm_120, 6 CTAs, rolled:   80 registers,  88 B stack,  0 B spills
// sm_80 unrolled at 3 CTAs: 168 registers, 0 B stack, 0 B spills (13.1).
// sm_80 takes the generic setting (6 CTAs, rolled), which outperformed lower-CTA
// unrolled configurations on A100 across uniform and random 2x3v p=2 grids.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#define LBO2_DIR_UNROLL _Pragma("unroll")
constexpr int LBO2_MIN_CTAS = 5;
#else
#define LBO2_DIR_UNROLL
constexpr int LBO2_MIN_CTAS = 6;
#endif

constexpr double LBO2_SQRT2 = 1.41421356237309504880;
constexpr double LBO2_SQRT3 = 1.73205080756887729353;
constexpr double LBO2_SQRT5 = 2.23606797749978969641;
constexpr double LBO2_SQRT15 = 3.87298334620741688518;
constexpr double LBO2_C0 = 0.70710678118654752440;
constexpr double LBO2_C1 = 1.22474487139158894067;
constexpr double LBO2_C2 = 1.58113883008418976139;

__device__ __constant__ const int8_t LBO2_PHASE_IDX[20][8] = {
  {0, 1, 2, 6, 16, 17, 31, 32},        {4, 9, 10, 22, 37, 38, 59, 60},
  {5, 12, 13, 25, 43, 44, 68, 69},     {15, 28, 29, 53, 74, 75, 94, 95},
  {3, 7, 8, 21, 33, 34, 56, 57},       {11, 23, 24, 51, 61, 62, 87, 88},
  {14, 26, 27, 52, 70, 71, 91, 92},    {30, 54, 55, 86, 96, 97, 107, 108},
  {18, 35, 36, 58, -1, -1, -1, -1},    {39, 63, 64, 89, -1, -1, -1, -1},
  {45, 72, 73, 93, -1, -1, -1, -1},    {76, 98, 99, 109, -1, -1, -1, -1},
  {19, 40, 41, 65, -1, -1, -1, -1},    {20, 47, 48, 80, -1, -1, -1, -1},
  {46, 77, 78, 100, -1, -1, -1, -1},   {50, 83, 84, 104, -1, -1, -1, -1},
  {42, 66, 67, 90, -1, -1, -1, -1},    {49, 81, 82, 103, -1, -1, -1, -1},
  {79, 101, 102, 110, -1, -1, -1, -1}, {85, 105, 106, 111, -1, -1, -1, -1}
};

__device__ __constant__ const int8_t LBO2_U_FOR_DB[3][8][3] = {
  {{0, 4, 8},
   {1, 5, 9},
   {2, 6, 10},
   {3, 7, 11},
   {12, 16, -1},
   {13, 17, -1},
   {14, 18, -1},
   {15, 19, -1}},
  {{0, 1, 12},
   {4, 5, 16},
   {2, 3, 14},
   {6, 7, 18},
   {8, 9, -1},
   {13, 15, -1},
   {10, 11, -1},
   {17, 19, -1}},
  {{0, 2, 13},
   {4, 6, 17},
   {1, 3, 15},
   {5, 7, 19},
   {8, 10, -1},
   {12, 14, -1},
   {9, 11, -1},
   {16, 18, -1}}
};

__device__ __constant__ const uint8_t LBO2_KCONF_IDX[64][3] = {
  {0, 8, 8}, {1, 8, 8}, {2, 8, 8}, {3, 8, 8}, {4, 8, 8}, {5, 8, 8}, {6, 8, 8}, {7, 8, 8},
  {1, 8, 8}, {0, 4, 8}, {3, 8, 8}, {2, 6, 8}, {1, 8, 8}, {7, 8, 8}, {3, 8, 8}, {5, 8, 8},
  {2, 8, 8}, {3, 8, 8}, {0, 5, 8}, {1, 7, 8}, {6, 8, 8}, {2, 8, 8}, {4, 8, 8}, {3, 8, 8},
  {3, 8, 8}, {2, 6, 8}, {1, 7, 8}, {0, 4, 5}, {3, 8, 8}, {3, 8, 8}, {1, 7, 8}, {2, 6, 8},
  {4, 8, 8}, {1, 8, 8}, {6, 8, 8}, {3, 8, 8}, {0, 4, 8}, {8, 8, 8}, {2, 6, 8}, {7, 8, 8},
  {5, 8, 8}, {7, 8, 8}, {2, 8, 8}, {3, 8, 8}, {8, 8, 8}, {0, 5, 8}, {6, 8, 8}, {1, 7, 8},
  {6, 8, 8}, {3, 8, 8}, {4, 8, 8}, {1, 7, 8}, {2, 6, 8}, {6, 8, 8}, {0, 4, 5}, {3, 8, 8},
  {7, 8, 8}, {5, 8, 8}, {3, 8, 8}, {2, 6, 8}, {7, 8, 8}, {1, 7, 8}, {3, 8, 8}, {0, 4, 5}
};

__device__ __constant__ const double LBO2_KCONF_VAL[64][3] = {
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 4.47213595499957983e-01},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 4.00000000000000022e-01, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 4.00000000000000022e-01, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 3.19438282499970028e-01, 0.00000000000000000e+00},
  {0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 3.19438282499970028e-01, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 3.19438282499970028e-01, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 3.19438282499970028e-01, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 4.00000000000000022e-01, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 3.19438282499970028e-01, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 3.19438282499970028e-01, 4.47213595499957983e-01},
  {4.00000000000000022e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 4.00000000000000022e-01, 0.00000000000000000e+00},
  {4.47213595499957983e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000222e-01, 3.19438282499970028e-01, 0.00000000000000000e+00},
  {4.00000000000000022e-01, 0.00000000000000000e+00, 0.00000000000000000e+00},
  {5.00000000000000000e-01, 4.47213595499957983e-01, 3.19438282499970028e-01}
};

// Configuration quadrature nodes of the generated drag surface kernels' upwinding: the 3x3 Gauss
// points, node a = 3 ix + iy (ix, iy = 0, 1, 2 at -sqrt(3/5), 0, sqrt(3/5)), and all nodes' bits.
constexpr int LBO2_NNODES = 9;
constexpr uint32_t LBO2_ALL_NODES = (1u << LBO2_NNODES) - 1u;

// Signed coefficient of configuration mode m in the drag speed sum of each node's upwind test, as
// written in lbo_vlasov_drag_{surf,boundary_surf}v{x,y,z}_2x3v_ser_p2.c (the same for every
// direction and face); 0 where the test has no term. The tests sum their terms from mode 7 down.
// The literals are the generated kernels' digits; a regeneration that changes them must change
// this table, or the fused and generated upwind choices can differ at near-zero node speeds.
__device__ __constant__ const double LBO2_NODE_COEF[LBO2_NNODES][8] = {
  {0.25, -0.33541019662496785, -0.33541019662496785, 0.45, 0.22360679774997858, 0.22360679774997858,
   -0.3, -0.3},
  {0.25, -0.33541019662496785, 0.0, 0.0, 0.22360679774997858, -0.2795084971874732, 0.0, 0.375},
  {0.25, -0.33541019662496785, 0.33541019662496785, -0.45, 0.22360679774997858, 0.22360679774997858,
   0.3, -0.3},
  {0.25, 0.0, -0.33541019662496785, 0.0, -0.2795084971874732, 0.22360679774997858, 0.375, 0.0},
  {0.25, 0.0, 0.0, 0.0, -0.2795084971874732, -0.2795084971874732, 0.0, 0.0},
  {0.25, 0.0, 0.33541019662496785, 0.0, -0.2795084971874732, 0.22360679774997858, -0.375, 0.0},
  {0.25, 0.33541019662496785, -0.33541019662496785, -0.45, 0.22360679774997858, 0.22360679774997858,
   -0.3, 0.3},
  {0.25, 0.33541019662496785, 0.0, 0.0, 0.22360679774997858, -0.2795084971874732, 0.0, -0.375},
  {0.25, 0.33541019662496785, 0.33541019662496785, 0.45, 0.22360679774997858, 0.22360679774997858,
   0.3, 0.3}
};

// The configuration basis (eval_2d_ser_p2) at the nodes, LBO2_NODE_PSI[a][c] = psi_c(x_a), each
// value rounded once from its exact value.
__device__ __constant__ const double LBO2_NODE_PSI[LBO2_NNODES][8] = {
  {0.5, -0.67082039324993692, -0.67082039324993692, 0.90000000000000002, 0.44721359549995793,
   0.44721359549995793, -0.59999999999999998, -0.59999999999999998},
  {0.5, -0.67082039324993692, 0.0, 0.0, 0.44721359549995793, -0.55901699437494745, 0.0, 0.75},
  {0.5, -0.67082039324993692, 0.67082039324993692, -0.90000000000000002, 0.44721359549995793,
   0.44721359549995793, 0.59999999999999998, -0.59999999999999998},
  {0.5, 0.0, -0.67082039324993692, 0.0, -0.55901699437494745, 0.44721359549995793, 0.75, 0.0},
  {0.5, 0.0, 0.0, 0.0, -0.55901699437494745, -0.55901699437494745, 0.0, 0.0},
  {0.5, 0.0, 0.67082039324993692, 0.0, -0.55901699437494745, 0.44721359549995793, -0.75, 0.0},
  {0.5, 0.67082039324993692, -0.67082039324993692, -0.90000000000000002, 0.44721359549995793,
   0.44721359549995793, -0.59999999999999998, 0.59999999999999998},
  {0.5, 0.67082039324993692, 0.0, 0.0, 0.44721359549995793, -0.55901699437494745, 0.0, -0.75},
  {0.5, 0.67082039324993692, 0.67082039324993692, 0.90000000000000002, 0.44721359549995793,
   0.44721359549995793, 0.59999999999999998, 0.59999999999999998}
};

// Gauss weights of the nodes: w_ix w_iy with w = 5/9, 8/9, 5/9.
__host__ __device__ constexpr double
lbo2_node_weight(int a)
{
  return ((a / 3 == 1) ? 8.0 / 9.0 : 5.0 / 9.0) * ((a % 3 == 1) ? 8.0 / 9.0 : 5.0 / 9.0);
}

struct lbo2_p2_tables {
  double node_coef[LBO2_NNODES][8];
  double node_psi[LBO2_NNODES][8];
  double kconf_val[64][3];
  int8_t kconf_idx[64][3];
  int8_t phase_idx[20][8];
  int8_t u_for_db[3][8][3];
};

__device__ __forceinline__ void
lbo2_init_tables(int tid, lbo2_p2_tables &t)
{
  for (int i = tid; i < 64; i += LBO2_THREADS) {
    t.kconf_val[i][0] = LBO2_KCONF_VAL[i][0];
    t.kconf_val[i][1] = LBO2_KCONF_VAL[i][1];
    t.kconf_val[i][2] = LBO2_KCONF_VAL[i][2];
    t.kconf_idx[i][0] = LBO2_KCONF_IDX[i][0];
    t.kconf_idx[i][1] = LBO2_KCONF_IDX[i][1];
    t.kconf_idx[i][2] = LBO2_KCONF_IDX[i][2];
  }
  for (int i = tid; i < 72; i += LBO2_THREADS) {
    (&t.u_for_db[0][0][0])[i] = (&LBO2_U_FOR_DB[0][0][0])[i];
  }
  for (int i = tid; i < 160; i += LBO2_THREADS) {
    t.phase_idx[i >> 3][i & 7] = (&LBO2_PHASE_IDX[0][0])[i];
  }
  for (int i = tid; i < LBO2_NNODES * 8; i += LBO2_THREADS) {
    (&t.node_coef[0][0])[i] = (&LBO2_NODE_COEF[0][0])[i];
    (&t.node_psi[0][0])[i] = (&LBO2_NODE_PSI[0][0])[i];
  }
  __syncthreads();
}

struct lbo2_p2_warp_buf {
  double F_c[20][8];
  double Out_u[20][8];
  double S_u[20][8];
  double surf_m[8][8];
  double K[2][8][8];
  double alpha[4][9];
};

struct lbo2_p2_idx5 {
  int i0, i1, i2, i3, i4;
};

struct lbo2_p2_geom {
  long volume;
  long ia1, ia2, ia3, ia4, ia5;
  int lo0, lo1, lo2, lo3, lo4;
  int up2, up3, up4;
  long a0, a1, a2, a3, a4, a5;
  long c0, c1, c2;
  double glo2, glo3, glo4;
  double dx2, dx3, dx4;
  double vi0, vi1, vi2, vmax_sq;
  int same_inputs;
};

__device__ __forceinline__ lbo2_p2_idx5
lbo2_sub_inv5(const lbo2_p2_geom &geo, long loc)
{
  lbo2_p2_idx5 r;
  long n = loc;
  long q = n / geo.ia1;
  n -= q * geo.ia1;
  r.i0 = (int)q + geo.lo0;
  q = n / geo.ia2;
  n -= q * geo.ia2;
  r.i1 = (int)q + geo.lo1;
  q = n / geo.ia3;
  n -= q * geo.ia3;
  r.i2 = (int)q + geo.lo2;
  q = n / geo.ia4;
  n -= q * geo.ia4;
  r.i3 = (int)q + geo.lo3;
  q = n / geo.ia5;
  n -= q * geo.ia5;
  r.i4 = (int)q + geo.lo4;
  return r;
}

__device__ __forceinline__ double
lbo2_cell_center(double lower, double dx, int idx)
{
  return lower + ((double)idx - 0.5) * dx;
}

__device__ __forceinline__ int
lbo2_edge(int idx, int lo, int up)
{
  if (idx == lo) {
    return -1;
  }
  if (idx == up) {
    return 1;
  }
  return 0;
}

__device__ __forceinline__ bool
lbo2_prim_mom_ok(const double *nu, const double *prim, const lbo2_p2_geom &geo)
{
  bool ok = true;
  if (fabs(prim[0] / nu[0]) > geo.vi0) {
    ok = false;
  }
  if (fabs(prim[8] / nu[0]) > geo.vi1) {
    ok = false;
  }
  if (fabs(prim[16] / nu[0]) > geo.vi2) {
    ok = false;
  }
  return ok && (prim[24] > 0.0) && (prim[24] / nu[0] < geo.vmax_sq);
}

__device__ __forceinline__ void
lbo2_zero_20x8(int g, int c, double arr[20][8])
{
#pragma unroll
  for (int q = 0; q < 5; ++q) {
    arr[4 * q + g][c] = 0.0;
  }
}

__device__ __forceinline__ void
lbo2_build_K_conf_warp(
  int lane, const double *s_a, double s_K[8][8], const lbo2_p2_tables &t, double scale = 1.0
)
{
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = lane + 32 * pass;
    const double v = t.kconf_val[idx][0] * s_a[t.kconf_idx[idx][0]] +
                     t.kconf_val[idx][1] * s_a[t.kconf_idx[idx][1]] +
                     t.kconf_val[idx][2] * s_a[t.kconf_idx[idx][2]];
    s_K[idx >> 3][idx & 7] = scale * v;
  }
}

// Face trace of velocity face group b in configuration mode c of the cell column F (shared): degree
// 0, 1 and 2 along direction d, sgn = +1 at the upper face of the cell and -1 at its lower face.
__device__ __forceinline__ double
lbo2_trace_shared(int b, int c, int d, double sgn, const double F[20][8], const lbo2_p2_tables &t)
{
  const int u0 = t.u_for_db[d][b][0];
  const int u1 = t.u_for_db[d][b][1];
  const int u2 = t.u_for_db[d][b][2];
  double val = LBO2_C0 * F[u0][c] + sgn * LBO2_C1 * F[u1][c];
  if (u2 >= 0) {
    val += LBO2_C2 * F[u2][c];
  }
  return val;
}

// lbo2_trace_shared of a cell in global memory, for the entries of the basis (pass == 0 or c < 4,
// pass = b / 4).
__device__ __forceinline__ double
lbo2_trace_global(
  int b, int c, int d, double sgn, const double *__restrict__ f_global, const lbo2_p2_tables &t
)
{
  const int u0 = t.u_for_db[d][b][0];
  const int u1 = t.u_for_db[d][b][1];
  const int u2 = t.u_for_db[d][b][2];
  const int i0 = t.phase_idx[u0][c];
  const int i1 = t.phase_idx[u1][c];
  double val = LBO2_C0 * f_global[i0] + sgn * LBO2_C1 * f_global[i1];
  if (u2 >= 0 && c < 4) {
    const int i2 = t.phase_idx[u2][c];
    val += LBO2_C2 * f_global[i2];
  }
  return val;
}

// Trace of face group b in configuration mode c on a face of direction d, from the cell below the
// face (below: its upper trace, sign +1) or the cell above it (its lower trace, sign -1). side 0 is
// the lower face of the cell, whose neighbor f_nb (global) is below; side 1 the upper face, with
// f_nb above. The cell itself is the column F (shared).
__device__ __forceinline__ double
lbo2_face_trace(
  int b, int c, int d, int side, bool below, const double *__restrict__ f_nb, const double F[20][8],
  const lbo2_p2_tables &t
)
{
  const double sgn = below ? 1.0 : -1.0;
  return ((side == 0) == below) ? lbo2_trace_global(b, c, d, sgn, f_nb, t) :
                                  lbo2_trace_shared(b, c, d, sgn, F, t);
}

// Upwind trace of a drag face as the generated kernels choose it node by node: at the
// configuration nodes of neg the trace of the cell below the face, elsewhere the trace of the cell
// above it, projected on the configuration basis with the nodes' Gauss rule, which is exact for the
// traces. With sel the smaller of neg and its complement, the trace chosen off sel is the base: the
// whole trace when sel is empty (every node takes one side). Otherwise the trace is
// base + M (other - base), M[c][j] = sum over the nodes a of sel of w_a psi_c(x_a) psi_j(x_a): each
// lane (lane_grp, conf_mode = c) keeps its entries' base and difference in registers, gathers the
// differences of its face group's configuration modes by shuffles and forms its row of M as it
// goes. Writes tr[vel_grp][conf_mode] for the velocity face groups vel_grp = lane_grp + 4 pass along
// direction dir.
__device__ __forceinline__ void
lbo2_upwind_trace_warp(
  int lane_grp, int conf_mode, int dir, int side, uint32_t neg, const double *__restrict__ f_nb,
  const double F[20][8], double tr[8][8], const lbo2_p2_tables &tables
)
{
  const bool sel_neg = __popc(neg) <= LBO2_NNODES / 2;
  const uint32_t sel = sel_neg ? neg : (LBO2_ALL_NODES & ~neg);
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int vel_grp = lane_grp + 4 * pass;
    const bool entry = pass == 0 || conf_mode < 4;
    const double base =
      entry ? lbo2_face_trace(vel_grp, conf_mode, dir, side, !sel_neg, f_nb, F, tables) : 0.0;
    if (sel == 0u) {
      tr[vel_grp][conf_mode] = base;
    } else {
      const double diff =
        entry ? lbo2_face_trace(vel_grp, conf_mode, dir, side, sel_neg, f_nb, F, tables) - base :
                0.0;
      const int n_c = (pass == 0) ? 8 : 4;
      double acc = 0.0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const double diff_j = __shfl_sync(0xffffffffu, diff, (lane_grp << 3) | j);
        if (j < n_c) {
          double m = 0.0;
          for (uint32_t rest = sel; rest; rest &= rest - 1u) {
            const int a = __ffs(rest) - 1;
            m += lbo2_node_weight(a) * tables.node_psi[a][conf_mode] * tables.node_psi[a][j];
          }
          acc += m * diff_j;
        }
      }
      tr[vel_grp][conf_mode] = entry ? base + acc : 0.0;
    }
  }
}

// Exact modal face coefficient of the generated 2x3v_ser_p2 Drag surface kernels in their written
// operation order and IEEE round-to-nearest arithmetic (no FMA contraction or reassociation).
__device__ __forceinline__ double
lbo2_drag_face_alpha_mode(
  int d, int k, int side, bool boundary, double nu_k, double nuU_k, double w_d, double dv_d
)
{
  const int split = d + 2;
  const double two_nu = __dmul_rn(2.0, nu_k);
  const double two_nu_w = __dmul_rn(two_nu, w_d);
  const double two_u = __dmul_rn(2.0, nuU_k);
  const double two_w = __dmul_rn(2.0, w_d);

  if (boundary) {
    if (side == 1) {
      const double span = __dadd_rn(two_w, dv_d);
      if (k < split) {
        return __dsub_rn(__dmul_rn(nu_k, span), two_u);
      }
      if (k == split) {
        return __dadd_rn(__dsub_rn(two_nu_w, two_u), __dmul_rn(dv_d, nu_k));
      }
      return __dsub_rn(__dmul_rn(span, nu_k), two_u);
    }
    const double one_dv = __dmul_rn(1.0, dv_d);
    const double span = __dsub_rn(two_w, one_dv);
    if (k < split) {
      return __dsub_rn(__dmul_rn(nu_k, span), two_u);
    }
    if (k == split) {
      return __dsub_rn(__dsub_rn(two_nu_w, two_u), __dmul_rn(one_dv, nu_k));
    }
    return __dsub_rn(__dmul_rn(span, nu_k), two_u);
  }

  if (side == 1) {
    if (k < split) {
      return __dsub_rn(__dadd_rn(two_nu_w, __dmul_rn(nu_k, dv_d)), two_u);
    }
    if (k == split) {
      return __dadd_rn(__dsub_rn(two_nu_w, two_u), __dmul_rn(dv_d, nu_k));
    }
    const double neg_two_u = __dsub_rn(0.0, two_u);
    const double w_nu = __dmul_rn(two_w, nu_k);
    return __dadd_rn(__dadd_rn(neg_two_u, w_nu), __dmul_rn(dv_d, nu_k));
  }
  if (k < split) {
    const double one_nu_dv = __dmul_rn(__dmul_rn(1.0, nu_k), dv_d);
    return __dsub_rn(__dsub_rn(two_nu_w, one_nu_dv), two_u);
  }
  if (k == split) {
    return __dsub_rn(__dsub_rn(two_nu_w, two_u), __dmul_rn(__dmul_rn(1.0, dv_d), nu_k));
  }
  const double neg_two_u = __dsub_rn(0.0, two_u);
  const double w_nu = __dmul_rn(two_w, nu_k);
  const double dv_nu = __dmul_rn(__dmul_rn(1.0, dv_d), nu_k);
  return __dsub_rn(__dadd_rn(neg_two_u, w_nu), dv_nu);
}

// Bit a is set when the generated 2x3v_ser_p2 drag kernels' speed sum of the face with modal
// coefficients a_face (shared) is negative at configuration node a: lane a < LBO2_NNODES sums the
// node's terms (LBO2_NODE_COEF) in their written left-to-right order, from mode 7 down, each
// product and sum in IEEE round-to-nearest arithmetic. Warp-uniform.
__device__ __forceinline__ uint32_t
lbo2_drag_negative_nodes(int lane, const double *a_face, const lbo2_p2_tables &t)
{
  bool neg = false;
  if (lane < LBO2_NNODES) {
    double s = 0.0;
    bool first = true;
#pragma unroll
    for (int m = 7; m >= 0; --m) {
      const double coef = t.node_coef[lane][m];
      if (coef != 0.0) {
        const double term = __dmul_rn(coef, a_face[m]);
        s = first ? term : __dadd_rn(s, term);
        first = false;
      }
    }
    neg = s < 0.0;
  }
  return __ballot_sync(0xffffffffu, neg);
}

__device__ __forceinline__ void
lbo2_drag_cell(
  int lane, int g, int c, const double *__restrict__ fc, long f_nc, const long v_strides[3],
  const int edges[3], const double w_vel[3], const double dv_vel[3],
  const double *__restrict__ nu_g, const double *__restrict__ prim_g, lbo2_p2_warp_buf &ws,
  const lbo2_p2_tables &t, double &cfl_acc
)
{
  if (lane < 8) {
    ws.alpha[0][lane] = nu_g[lane];
  }
  if (lane < 4) {
    ws.alpha[lane][8] = 0.0;
  }
  lbo2_zero_20x8(g, c, ws.S_u);
  __syncwarp();

  lbo2_build_K_conf_warp(lane, ws.alpha[0], ws.K[0], t);
  __syncwarp();

  LBO2_DIR_UNROLL
  for (int d = 0; d < 3; ++d) {
    const double dv_d = dv_vel[d];
    const double rdv2 = 2.0 / dv_d;
    const double w_d = w_vel[d];
    const double *__restrict__ nuU_d = prim_g + 8 * d;
    const int edge_d = edges[d];
    const long stride_d = v_strides[d] * f_nc;

    if (lane < 8) {
      const double nu_k = ws.alpha[0][lane];
      const double nuU_k = nuU_d[lane];
      ws.alpha[1][lane] = rdv2 * (nuU_k - w_d * nu_k);
      ws.alpha[2][lane] =
        lbo2_drag_face_alpha_mode(d, lane, 0, edge_d == 1, nu_k, nuU_k, w_d, dv_d);
      ws.alpha[3][lane] =
        lbo2_drag_face_alpha_mode(d, lane, 1, edge_d == -1, nu_k, nuU_k, w_d, dv_d);
    }
    __syncwarp();

    if (lane == 0) {
      const double a0 = LBO2_SQRT2 * 2.0 * ws.alpha[1][0];
      const double a16 = LBO2_SQRT2 * 2.0 * ws.alpha[1][4];
      const double a17 = LBO2_SQRT2 * 2.0 * ws.alpha[1][5];
      cfl_acc += fabs(0.441941738241592 * a0 - 0.4941058844013091 * (a17 + a16));
    }

    lbo2_build_K_conf_warp(lane, ws.alpha[1], ws.K[1], t);
    __syncwarp();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int b = g + 4 * pass;
      const int u0 = t.u_for_db[d][b][0];
      const int u1 = t.u_for_db[d][b][1];
      const int u2 = t.u_for_db[d][b][2];
      ws.S_u[u1][c] -= ws.F_c[u1][c];
      double p1_b = 0.0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        p1_b += ws.K[1][j][c] * ws.F_c[u0][j];
      }
      if (pass == 0 || c < 4) {
        ws.Out_u[u1][c] += LBO2_SQRT3 * p1_b;
      }
      if (u2 >= 0) {
        ws.S_u[u2][c] -= LBO2_SQRT5 * ws.F_c[u0][c] + 2.0 * ws.F_c[u2][c];
        double p2_b = 0.0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          p2_b += ws.K[1][j][c] * ws.F_c[u1][j];
        }
        if (c < 4) {
          ws.Out_u[u2][c] += LBO2_SQRT15 * p2_b;
        }
      }
    }
    __syncwarp();

    for (int side = 0; side < 2; ++side) {
      const bool active_face = (side == 0) ? (edge_d != -1) : (edge_d != 1);
      if (!active_face) {
        continue;
      }

      const double *a_face = (side == 0) ? ws.alpha[2] : ws.alpha[3];
      const uint32_t neg = lbo2_drag_negative_nodes(lane, a_face, t);
      const double *__restrict__ f_nb = (side == 0) ? (fc - stride_d) : (fc + stride_d);

      lbo2_build_K_conf_warp(lane, a_face, ws.K[1], t, 0.5);
      __syncwarp();
      lbo2_upwind_trace_warp(g, c, d, side, neg, f_nb, ws.F_c, ws.surf_m, t);
      __syncwarp();

      const double sign_even = (side == 0) ? -rdv2 : rdv2;
      const double sign_odd = rdv2;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int b = g + 4 * pass;
        const int u0 = t.u_for_db[d][b][0];
        const int u1 = t.u_for_db[d][b][1];
        const int u2 = t.u_for_db[d][b][2];
        const int n_c = (pass == 0) ? 8 : 4;
        if (pass == 0 || c < 4) {
          double g_val = 0.0;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (j < n_c) {
              g_val += ws.K[1][j][c] * ws.surf_m[b][j];
            }
          }
          ws.Out_u[u0][c] += LBO2_C0 * sign_even * g_val;
          ws.Out_u[u1][c] += LBO2_C1 * sign_odd * g_val;
          if (u2 >= 0) {
            ws.Out_u[u2][c] += LBO2_C2 * sign_even * g_val;
          }
        }
      }
      __syncwarp();
    }
  }

#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int u = 4 * q + g;
    if (q < 2 || c < 4) {
      double acc = 0.0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc += ws.K[0][j][c] * ws.S_u[u][j];
      }
      ws.Out_u[u][c] += acc;
    }
  }
  __syncwarp();
}

__device__ __forceinline__ void
lbo2_diff_cell(
  int lane, int g, int c, const double *__restrict__ fc, long f_nc, const long v_strides[3],
  const int edges[3], const double dv_vel[3], const double *__restrict__ prim_g,
  lbo2_p2_warp_buf &ws, const lbo2_p2_tables &t, double &cfl_acc
)
{
  const double *__restrict__ nuVtSq = prim_g + 24;
  if (lane < 8) {
    ws.alpha[0][lane] = nuVtSq[lane];
  }
  if (lane == 0) {
    ws.alpha[0][8] = 0.0;
    const double fac = 4.5 * nuVtSq[0] - 5.031152949374527 * (nuVtSq[5] + nuVtSq[4]);
    cfl_acc += fabs(fac * (4.0 / (dv_vel[0] * dv_vel[0]))) +
               fabs(fac * (4.0 / (dv_vel[1] * dv_vel[1]))) +
               fabs(fac * (4.0 / (dv_vel[2] * dv_vel[2])));
  }
  lbo2_zero_20x8(g, c, ws.S_u);
  __syncwarp();

  lbo2_build_K_conf_warp(lane, ws.alpha[0], ws.K[0], t);
  __syncwarp();

  LBO2_DIR_UNROLL
  for (int d = 0; d < 3; ++d) {
    const double rdvSq4 = 4.0 / (dv_vel[d] * dv_vel[d]);
    const int edge_d = edges[d];
    const long stride_d = v_strides[d] * f_nc;

    if (edge_d == -1) {
      const double *__restrict__ f_fr = fc + stride_d;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int b = g + 4 * pass;
        if (pass == 0 || c < 4) {
          const int u0 = t.u_for_db[d][b][0];
          const int u1 = t.u_for_db[d][b][1];
          const int u2 = t.u_for_db[d][b][2];
          const double fc0 = ws.F_c[u0][c], fc1 = ws.F_c[u1][c],
                       fc2 = (u2 >= 0) ? ws.F_c[u2][c] : 0.0;
          const double fr0 = f_fr[t.phase_idx[u0][c]], fr1 = f_fr[t.phase_idx[u1][c]];
          const double fr2 = (u2 >= 0 && c < 4) ? f_fr[t.phase_idx[u2][c]] : 0.0;
          ws.S_u[u0][c] +=
            rdvSq4 * (-0.9375 * fc0 - 1.1907849302036031 * fc1 - 0.67082039324993703 * fc2 +
                      0.9375 * fr0 - 1.1907849302036031 * fr1 + 0.67082039324993703 * fr2);
          ws.S_u[u1][c] +=
            rdvSq4 * (-1.1907849302036035 * fc0 - 4.171875 * fc1 + 0.35098911575004732 * fc2 +
                      1.1907849302036031 * fr0 - 1.453125 * fr1 + 0.7382874503707888 * fr2);
          if (u2 >= 0) {
            ws.S_u[u2][c] +=
              rdvSq4 * (-0.41926274578120948 * fc0 + 0.78669974219838235 * fc1 - 10.640625 * fc2 +
                        0.41926274578121059 * fr0 - 0.30257682392245439 * fr1 - 0.140625 * fr2);
          }
        }
      }
    } else if (edge_d == 1) {
      const double *__restrict__ f_fl = fc - stride_d;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int b = g + 4 * pass;
        if (pass == 0 || c < 4) {
          const int u0 = t.u_for_db[d][b][0];
          const int u1 = t.u_for_db[d][b][1];
          const int u2 = t.u_for_db[d][b][2];
          const double fl0 = f_fl[t.phase_idx[u0][c]], fl1 = f_fl[t.phase_idx[u1][c]];
          const double fl2 = (u2 >= 0 && c < 4) ? f_fl[t.phase_idx[u2][c]] : 0.0;
          const double fc0 = ws.F_c[u0][c], fc1 = ws.F_c[u1][c],
                       fc2 = (u2 >= 0) ? ws.F_c[u2][c] : 0.0;
          ws.S_u[u0][c] +=
            rdvSq4 * (0.9375 * fl0 + 1.1907849302036031 * fl1 + 0.67082039324993703 * fl2 -
                      0.9375 * fc0 + 1.1907849302036031 * fc1 - 0.67082039324993703 * fc2);
          ws.S_u[u1][c] +=
            rdvSq4 * (-1.1907849302036031 * fl0 - 1.453125 * fl1 - 0.7382874503707888 * fl2 +
                      1.1907849302036035 * fc0 - 4.171875 * fc1 - 0.35098911575004732 * fc2);
          if (u2 >= 0) {
            ws.S_u[u2][c] +=
              rdvSq4 * (0.41926274578121059 * fl0 + 0.30257682392245439 * fl1 - 0.140625 * fl2 -
                        0.41926274578120948 * fc0 - 0.78669974219838235 * fc1 - 10.640625 * fc2);
          }
        }
      }
    } else {
      const double *__restrict__ f_fl = fc - stride_d;
      const double *__restrict__ f_fr = fc + stride_d;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int b = g + 4 * pass;
        if (pass == 0 || c < 4) {
          const int u0 = t.u_for_db[d][b][0];
          const int u1 = t.u_for_db[d][b][1];
          const int u2 = t.u_for_db[d][b][2];
          const int i0 = t.phase_idx[u0][c];
          const int i1 = t.phase_idx[u1][c];
          const int i2 = (u2 >= 0 && c < 4) ? t.phase_idx[u2][c] : -1;
          const double fl0 = f_fl[i0], fl1 = f_fl[i1], fl2 = (i2 >= 0) ? f_fl[i2] : 0.0;
          const double fc0 = ws.F_c[u0][c], fc1 = ws.F_c[u1][c],
                       fc2 = (u2 >= 0) ? ws.F_c[u2][c] : 0.0;
          const double fr0 = f_fr[i0], fr1 = f_fr[i1], fr2 = (i2 >= 0) ? f_fr[i2] : 0.0;
          ws.S_u[u0][c] +=
            rdvSq4 * (0.9375 * fl0 + 1.1907849302036031 * fl1 + 0.67082039324993703 * fl2 -
                      1.875 * fc0 - 1.3416407864998738 * fc2) +
            rdvSq4 * (0.9375 * fr0 - 1.1907849302036031 * fr1 + 0.67082039324993703 * fr2);
          ws.S_u[u1][c] +=
            rdvSq4 * (-1.1907849302036031 * fl0 - 1.453125 * fl1 - 0.7382874503707888 * fl2 -
                      5.34375 * fc1) +
            rdvSq4 * (1.1907849302036031 * fr0 - 1.453125 * fr1 + 0.7382874503707888 * fr2);
          if (u2 >= 0) {
            ws.S_u[u2][c] +=
              rdvSq4 * (0.41926274578121059 * fl0 + 0.30257682392245439 * fl1 - 0.140625 * fl2 -
                        0.83852549156242118 * fc0 - 6.28125 * fc2) +
              rdvSq4 * (0.41926274578121059 * fr0 - 0.30257682392245439 * fr1 - 0.140625 * fr2);
          }
        }
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int u = 4 * q + g;
    if (q < 2 || c < 4) {
      double acc = 0.0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc += ws.K[0][j][c] * ws.S_u[u][j];
      }
      ws.Out_u[u][c] += acc;
    }
  }
  __syncwarp();
}

__global__ void
__launch_bounds__(LBO2_THREADS, LBO2_MIN_CTAS) lbo2_p2_advance_ker(
  const struct lbo2_p2_geom geo, const double *__restrict__ f, int f_nc,
  const double *__restrict__ nu_drag, int nu_drag_nc, const double *__restrict__ prim_drag,
  int prim_drag_nc, const double *__restrict__ nu_diff, int nu_diff_nc,
  const double *__restrict__ prim_diff, int prim_diff_nc, double *__restrict__ rhs, int rhs_nc,
  double *__restrict__ cfl, int cfl_nc
)
{
  __shared__ lbo2_p2_tables s_tables;
  __shared__ lbo2_p2_warp_buf s_warp[LBO2_WARPS_PER_BLOCK];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
  // LBO2_MIN_CTAS CTAs fit an SM's shared memory as the occupancy calculator counts it: each CTA
  // takes its static shared memory plus the 1 KiB system reserve, rounded up to 128 bytes, out of
  // the SM's largest carveout (sm_80: 167936 bytes, sm_90: 233472; CUDA Programming Guide).
  constexpr int smem_per_sm = (__CUDA_ARCH__ == 800) ? 167936 : 233472;
  constexpr int smem_per_cta = ((int)(sizeof(s_tables) + sizeof(s_warp)) + 1024 + 127) / 128 * 128;
  static_assert(
    LBO2_MIN_CTAS * smem_per_cta <= smem_per_sm,
    "lbo2_p2_advance_ker: LBO2_MIN_CTAS CTAs exceed the SM's shared memory"
  );
#endif

  const int tid = threadIdx.x;
  lbo2_init_tables(tid, s_tables);

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 3;
  const int c = lane & 7;
  lbo2_p2_warp_buf &ws = s_warp[warp_id];

  const long start_cell = (long)blockIdx.x * LBO2_WARPS_PER_BLOCK + warp_id;
  const long step_cell = (long)gridDim.x * LBO2_WARPS_PER_BLOCK;
  const long v_strides[3] = {geo.a3, geo.a4, geo.a5};
  const double dv_vel[3] = {geo.dx2, geo.dx3, geo.dx4};

  for (long slot = start_cell; slot < geo.volume; slot += step_cell) {
    const lbo2_p2_idx5 id = lbo2_sub_inv5(geo, slot);
    const long linc =
      geo.a0 + id.i0 * geo.a1 + id.i1 * geo.a2 + id.i2 * geo.a3 + id.i3 * geo.a4 + id.i4 * geo.a5;
    const long cidx = geo.c0 + id.i0 * geo.c1 + id.i1 * geo.c2;
    const double *__restrict__ nu_drag_c = nu_drag + cidx * nu_drag_nc;
    const double *__restrict__ prim_drag_c = prim_drag + cidx * prim_drag_nc;
    const double *__restrict__ nu_diff_c = nu_diff + cidx * nu_diff_nc;
    const double *__restrict__ prim_diff_c = prim_diff + cidx * prim_diff_nc;

    const bool drag_ok = lbo2_prim_mom_ok(nu_drag_c, prim_drag_c, geo);
    const bool diff_ok = geo.same_inputs ? drag_ok : lbo2_prim_mom_ok(nu_diff_c, prim_diff_c, geo);
    if (!drag_ok && !diff_ok) {
      continue;
    }

    const int edges[3] = {
      lbo2_edge(id.i2, geo.lo2, geo.up2), lbo2_edge(id.i3, geo.lo3, geo.up3),
      lbo2_edge(id.i4, geo.lo4, geo.up4)
    };
    const double w_vel[3] = {
      lbo2_cell_center(geo.glo2, geo.dx2, id.i2), lbo2_cell_center(geo.glo3, geo.dx3, id.i3),
      lbo2_cell_center(geo.glo4, geo.dx4, id.i4)
    };

    const double *__restrict__ fc = f + linc * f_nc;
#pragma unroll
    for (int q = 0; q < 5; ++q) {
      const int u = 4 * q + g;
      const int idx = s_tables.phase_idx[u][c];
      ws.F_c[u][c] = (idx >= 0) ? fc[idx] : 0.0;
      ws.Out_u[u][c] = 0.0;
    }
    __syncwarp();

    double cfl_acc = 0.0;
    if (drag_ok) {
      lbo2_drag_cell(
        lane, g, c, fc, f_nc, v_strides, edges, w_vel, dv_vel, nu_drag_c, prim_drag_c, ws, s_tables,
        cfl_acc
      );
    }
    if (diff_ok) {
      lbo2_diff_cell(
        lane, g, c, fc, f_nc, v_strides, edges, dv_vel, prim_diff_c, ws, s_tables, cfl_acc
      );
    }

    double *__restrict__ rhs_c = rhs + linc * rhs_nc;
#pragma unroll
    for (int q = 0; q < 5; ++q) {
      const int u = 4 * q + g;
      const int idx = s_tables.phase_idx[u][c];
      if (idx >= 0) {
        rhs_c[idx] += ws.Out_u[u][c];
      }
    }
    if (lane == 0) {
      cfl[linc * cfl_nc] += cfl_acc;
    }
    __syncwarp();
  }
}

} // namespace

bool
gkyl_dg_lbo_vlasov_2x3v_p2_supported(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis
)
{
  return cbasis->ndim == 2 && cbasis->poly_order == 2 &&
         cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY && cbasis->num_basis == 8 &&
         pbasis->ndim == 5 && pbasis->poly_order == 2 &&
         pbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY && pbasis->num_basis == 112;
}

void
gkyl_dg_lbo_vlasov_2x3v_p2_advance_cu(
  const struct gkyl_rect_grid *phase_grid, const struct gkyl_range *conf_range,
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp,
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp, const struct gkyl_range *update_rng,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  const long volume = update_rng->volume;
  if (volume <= 0) {
    return;
  }
  double vi_max[3], vmax_sq = -1.0;
  for (int d = 0; d < 3; ++d) {
    vi_max[d] = phase_grid->upper[2 + d];
    vmax_sq = fmax(vmax_sq, pow(phase_grid->upper[2 + d], 2));
  }
  struct lbo2_p2_geom geo;
  geo.volume = volume;
  geo.ia1 = update_rng->iac[1];
  geo.ia2 = update_rng->iac[2];
  geo.ia3 = update_rng->iac[3];
  geo.ia4 = update_rng->iac[4];
  geo.ia5 = update_rng->iac[5];
  geo.lo0 = update_rng->lower[0];
  geo.lo1 = update_rng->lower[1];
  geo.lo2 = update_rng->lower[2];
  geo.lo3 = update_rng->lower[3];
  geo.lo4 = update_rng->lower[4];
  geo.up2 = update_rng->upper[2];
  geo.up3 = update_rng->upper[3];
  geo.up4 = update_rng->upper[4];
  geo.a0 = update_rng->ac[0];
  geo.a1 = update_rng->ac[1];
  geo.a2 = update_rng->ac[2];
  geo.a3 = update_rng->ac[3];
  geo.a4 = update_rng->ac[4];
  geo.a5 = update_rng->ac[5];
  geo.c0 = conf_range->ac[0];
  geo.c1 = conf_range->ac[1];
  geo.c2 = conf_range->ac[2];
  geo.glo2 = phase_grid->lower[2];
  geo.glo3 = phase_grid->lower[3];
  geo.glo4 = phase_grid->lower[4];
  geo.dx2 = phase_grid->dx[2];
  geo.dx3 = phase_grid->dx[3];
  geo.dx4 = phase_grid->dx[4];
  geo.vi0 = vi_max[0];
  geo.vi1 = vi_max[1];
  geo.vi2 = vi_max[2];
  geo.vmax_sq = vmax_sq;
  geo.same_inputs = drag_inp.nuSum == diff_inp.nuSum &&
                    drag_inp.nuPrimMomsSum == diff_inp.nuPrimMomsSum;

  const long blocks_needed = (volume - 1) / LBO2_WARPS_PER_BLOCK + 1;
  const long blocks = blocks_needed > INT_MAX ? INT_MAX : blocks_needed;
  lbo2_p2_advance_ker<<<(unsigned)blocks, LBO2_THREADS, 0, gkyl_cu_active_stream()>>>(
    geo, (const double *)fIn->data, (int)(fIn->esznc / sizeof(double)),
    (const double *)drag_inp.nuSum->data, (int)(drag_inp.nuSum->esznc / sizeof(double)),
    (const double *)drag_inp.nuPrimMomsSum->data,
    (int)(drag_inp.nuPrimMomsSum->esznc / sizeof(double)), (const double *)diff_inp.nuSum->data,
    (int)(diff_inp.nuSum->esznc / sizeof(double)), (const double *)diff_inp.nuPrimMomsSum->data,
    (int)(diff_inp.nuPrimMomsSum->esznc / sizeof(double)), (double *)rhs->data,
    (int)(rhs->esznc / sizeof(double)), (double *)cflrate->data,
    (int)(cflrate->esznc / sizeof(double))
  );
}
