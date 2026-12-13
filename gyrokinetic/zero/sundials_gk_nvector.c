#include <gkyl_sundials_gk_nvector_priv.h>

#ifdef GKYL_HAVE_SUNDIALS

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_sundials_gk_priv.h>
#include <nvector/nvector_manyvector.h>

static struct sundials_gk_nvector *
sundials_gk_nvector_content(N_Vector v)
{
  return v->content;
}

struct gkyl_array *
gkyl_sundials_gk_nvector_array(const struct sundials_gk_nvector *vector)
{
  assert(!vector->is_manyvector);
  return vector->array;
}

static struct gkyl_array *
mkarr(bool use_gpu, size_t ncomp, size_t size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

static N_Vector_ID
sundials_gk_nvector_vector_id(N_Vector v)
{
  return SUNDIALS_NVEC_CUSTOM;
}

static sunindextype
sundials_gk_nvector_length(N_Vector v)
{
  return sundials_gk_nvector_content(v)->global_length;
}

static sunindextype
sundials_gk_nvector_local_length(N_Vector v)
{
  return sundials_gk_nvector_content(v)->range.volume * sundials_gk_nvector_content(v)->ncomp;
}

static void
sundials_gk_nvector_destroy(N_Vector v)
{
  if (!v) {
    return;
  }
  struct sundials_gk_nvector *c = sundials_gk_nvector_content(v);
  if (c) {
    if (c->array) {
      gkyl_array_release(c->array);
    }
    if (c->work) {
      gkyl_array_release(c->work);
    }
    if (c->reduction) {
      gkyl_array_release(c->reduction);
    }
    if (c->reduction_ho) {
      gkyl_array_release(c->reduction_ho);
    }
    gkyl_comm_release(c->comm);
    gkyl_free(c);
  }
  N_VFreeEmpty(v);
}

static N_Vector
sundials_gk_nvector_clone_empty(N_Vector v)
{
  N_Vector out = N_VNewEmpty(v->sunctx);
  if (!out) {
    return NULL;
  }
  if (N_VCopyOps(v, out) != SUN_SUCCESS) {
    N_VFreeEmpty(out);
    return NULL;
  }
  struct sundials_gk_nvector *c = gkyl_malloc(sizeof *c);
  *c = *sundials_gk_nvector_content(v);
  c->nvector = out;
  c->comm = gkyl_comm_acquire(c->comm);
  c->array = NULL;
  c->work = gkyl_array_acquire(c->work);
  c->reduction = gkyl_array_acquire(c->reduction);
  c->reduction_ho = gkyl_array_acquire(c->reduction_ho);
  out->content = c;
  return out;
}

static N_Vector
sundials_gk_nvector_clone(N_Vector v)
{
  N_Vector out = sundials_gk_nvector_clone_empty(v);
  if (out) {
    struct sundials_gk_nvector *c = sundials_gk_nvector_content(out);
    c->array = mkarr(c->use_gpu, c->ncomp, c->size);
  }
  return out;
}

static void
sundials_gk_nvector_linear_sum(sunrealtype a, N_Vector x, sunrealtype b, N_Vector y, N_Vector z)
{
  gkyl_array_comp_op_range(
    sundials_gk_nvector_content(z)->array, GKYL_AXPBY, a, sundials_gk_nvector_content(x)->array, b,
    sundials_gk_nvector_content(y)->array, &sundials_gk_nvector_content(z)->range
  );
}

static void
sundials_gk_nvector_constant(sunrealtype a, N_Vector z)
{
  gkyl_array_clear_range(
    sundials_gk_nvector_content(z)->array, a, &sundials_gk_nvector_content(z)->range
  );
}

static void
sundials_gk_nvector_product(N_Vector x, N_Vector y, N_Vector z)
{
  gkyl_array_comp_op_range(
    sundials_gk_nvector_content(z)->array, GKYL_PROD, 1., sundials_gk_nvector_content(x)->array, 0.,
    sundials_gk_nvector_content(y)->array, &sundials_gk_nvector_content(z)->range
  );
}

static void
sundials_gk_nvector_divide(N_Vector x, N_Vector y, N_Vector z)
{
  gkyl_array_comp_op_range(
    sundials_gk_nvector_content(z)->array, GKYL_DIV, 1., sundials_gk_nvector_content(x)->array, 0.,
    sundials_gk_nvector_content(y)->array, &sundials_gk_nvector_content(z)->range
  );
}

static void
sundials_gk_nvector_scale(sunrealtype a, N_Vector x, N_Vector z)
{
  gkyl_array_set_range(
    sundials_gk_nvector_content(z)->array, a, sundials_gk_nvector_content(x)->array,
    &sundials_gk_nvector_content(z)->range
  );
}

static void
sundials_gk_nvector_absolute(N_Vector x, N_Vector z)
{
  gkyl_array_comp_op_range(
    sundials_gk_nvector_content(z)->array, GKYL_ABS, 1., sundials_gk_nvector_content(x)->array, 0.,
    NULL, &sundials_gk_nvector_content(z)->range
  );
}

static void
sundials_gk_nvector_inverse(N_Vector x, N_Vector z)
{
  gkyl_array_comp_op_range(
    sundials_gk_nvector_content(z)->array, GKYL_INV, 1., sundials_gk_nvector_content(x)->array, 0.,
    NULL, &sundials_gk_nvector_content(z)->range
  );
}

static void
sundials_gk_nvector_add_constant(N_Vector x, sunrealtype b, N_Vector z)
{
  if (x != z) {
    sundials_gk_nvector_scale(1., x, z);
  }
  for (size_t k = 0; k < sundials_gk_nvector_content(z)->ncomp; k++) {
    gkyl_array_shiftc_range(
      sundials_gk_nvector_content(z)->array, b, k, &sundials_gk_nvector_content(z)->range
    );
  }
}

// SUNDIALS invokes vector operations sequentially. A clone family shares its
// scratch buffers, so solver stages allocate only their state arrays.
static double
sundials_gk_nvector_reduce_local(
  N_Vector v, const struct gkyl_array *a, enum gkyl_array_op op, const struct gkyl_array *weight
)
{
  struct sundials_gk_nvector *c = sundials_gk_nvector_content(v);
  double val = op == GKYL_MIN ? DBL_MAX : 0.;
  if (!c->range.volume) {
    return val;
  }
  if (weight) {
    gkyl_array_reduce_weighted_range(c->reduction->data, a, weight, op, &c->range);
  } else {
    gkyl_array_reduce_range(c->reduction->data, a, op, &c->range);
  }
  gkyl_array_copy(c->reduction_ho, c->reduction);
  const double *r = c->reduction_ho->data;
  for (size_t k = 0; k < c->ncomp; k++) {
    if (op == GKYL_MIN) {
      val = fmin(val, r[k]);
    } else if (op == GKYL_ABS_MAX) {
      val = fmax(val, r[k]);
    } else {
      val += r[k];
    }
  }
  return val;
}

static double
sundials_gk_nvector_reduce_global(N_Vector v, double local, enum gkyl_array_op op)
{
  double global = 0.;
  int err = gkyl_comm_allreduce_host(
    sundials_gk_nvector_content(v)->comm, GKYL_DOUBLE, op, 1, &local, &global
  );
  assert(err == 0);
  return global;
}

static sunrealtype
sundials_gk_nvector_dot_local(N_Vector x, N_Vector y)
{
  return sundials_gk_nvector_reduce_local(
    x, sundials_gk_nvector_content(x)->array, GKYL_SUM, sundials_gk_nvector_content(y)->array
  );
}

static sunrealtype
sundials_gk_nvector_dot(N_Vector x, N_Vector y)
{
  return sundials_gk_nvector_reduce_global(x, sundials_gk_nvector_dot_local(x, y), GKYL_SUM);
}

static sunrealtype
sundials_gk_nvector_max_local(N_Vector x)
{
  return sundials_gk_nvector_reduce_local(
    x, sundials_gk_nvector_content(x)->array, GKYL_ABS_MAX, NULL
  );
}

static sunrealtype
sundials_gk_nvector_max_norm(N_Vector x)
{
  return sundials_gk_nvector_reduce_global(x, sundials_gk_nvector_max_local(x), GKYL_MAX);
}

static sunrealtype
sundials_gk_nvector_min_local(N_Vector x)
{
  return sundials_gk_nvector_reduce_local(x, sundials_gk_nvector_content(x)->array, GKYL_MIN, NULL);
}

static sunrealtype
sundials_gk_nvector_minimum(N_Vector x)
{
  return sundials_gk_nvector_reduce_global(x, sundials_gk_nvector_min_local(x), GKYL_MIN);
}

static sunrealtype
sundials_gk_nvector_l1_local(N_Vector x)
{
  struct gkyl_array *w = sundials_gk_nvector_content(x)->work;
  gkyl_array_comp_op_range(
    w, GKYL_ABS, 1., sundials_gk_nvector_content(x)->array, 0., NULL,
    &sundials_gk_nvector_content(x)->range
  );
  return sundials_gk_nvector_reduce_local(x, w, GKYL_SUM, NULL);
}

static sunrealtype
sundials_gk_nvector_l1_norm(N_Vector x)
{
  return sundials_gk_nvector_reduce_global(x, sundials_gk_nvector_l1_local(x), GKYL_SUM);
}

static sunrealtype
sundials_gk_nvector_wsqr_local(N_Vector x, N_Vector w)
{
  struct gkyl_array *p = sundials_gk_nvector_content(x)->work;
  gkyl_array_comp_op_range(
    p, GKYL_PROD, 1., sundials_gk_nvector_content(x)->array, 0.,
    sundials_gk_nvector_content(w)->array, &sundials_gk_nvector_content(x)->range
  );
  // SUNDIALS requires sum((x*w)^2), not sum(w*x^2).
  return sundials_gk_nvector_reduce_local(x, p, GKYL_SQ_SUM, NULL);
}

static sunrealtype
sundials_gk_nvector_wl2_norm(N_Vector x, N_Vector w)
{
  return sqrt(sundials_gk_nvector_reduce_global(x, sundials_gk_nvector_wsqr_local(x, w), GKYL_SUM));
}

static sunrealtype
sundials_gk_nvector_wrms_norm(N_Vector x, N_Vector w)
{
  double sum = sundials_gk_nvector_reduce_global(x, sundials_gk_nvector_wsqr_local(x, w), GKYL_SUM);
  return sundials_gk_nvector_length(x) ? sqrt(sum / sundials_gk_nvector_length(x)) : 0.;
}

struct sundials_gk_nvector *
gkyl_sundials_gk_nvector_new(
  struct gkyl_sundials_gk *sgk, struct gkyl_array *array, const struct gkyl_range *range,
  struct gkyl_comm *comm
)
{
  assert(array->type == GKYL_DOUBLE);

  N_Vector v = N_VNewEmpty(sgk->ctx);

  if (!v) {
    return NULL;
  }

  struct sundials_gk_nvector *c = gkyl_malloc(sizeof *c);

  *c = (struct sundials_gk_nvector){
    .nvector = v,
    .array = gkyl_array_acquire(array),
    .range = *range,
    .comm = gkyl_comm_acquire(comm),
    .ncomp = array->ncomp,
    .size = array->size,
    .use_gpu = gkyl_array_is_cu_dev(array),
  };

  c->work = mkarr(c->use_gpu, c->ncomp, c->size);
  c->reduction = mkarr(c->use_gpu, c->ncomp, 1);
  c->reduction_ho = gkyl_array_new(GKYL_DOUBLE, c->ncomp, 1);

  int64_t local = range->volume * array->ncomp, global = 0;

  int err = gkyl_comm_allreduce_host(comm, GKYL_INT_64, GKYL_SUM, 1, &local, &global);

  assert(err == 0);

  c->global_length = global;
  v->content = c;
  v->ops->nvgetvectorid = sundials_gk_nvector_vector_id;
  v->ops->nvgetlength = sundials_gk_nvector_length;
  v->ops->nvgetlocallength = sundials_gk_nvector_local_length;
  v->ops->nvcloneempty = sundials_gk_nvector_clone_empty;
  v->ops->nvclone = sundials_gk_nvector_clone;
  v->ops->nvdestroy = sundials_gk_nvector_destroy;
  v->ops->nvlinearsum = sundials_gk_nvector_linear_sum;
  v->ops->nvconst = sundials_gk_nvector_constant;
  v->ops->nvprod = sundials_gk_nvector_product;
  v->ops->nvdiv = sundials_gk_nvector_divide;
  v->ops->nvscale = sundials_gk_nvector_scale;
  v->ops->nvabs = sundials_gk_nvector_absolute;
  v->ops->nvinv = sundials_gk_nvector_inverse;
  v->ops->nvaddconst = sundials_gk_nvector_add_constant;
  v->ops->nvdotprod = sundials_gk_nvector_dot;
  v->ops->nvmaxnorm = sundials_gk_nvector_max_norm;
  v->ops->nvmin = sundials_gk_nvector_minimum;
  v->ops->nvwrmsnorm = sundials_gk_nvector_wrms_norm;
  v->ops->nvwl2norm = sundials_gk_nvector_wl2_norm;
  v->ops->nvl1norm = sundials_gk_nvector_l1_norm;
  // Ordinary ManyVector may use local callbacks even without a parent MPI
  // reduction (notably min/max/L1). Leave them unset so it calls these global
  // array vector reductions consistently for every norm.
  return c;
}

void
gkyl_sundials_gk_nvector_release(struct sundials_gk_nvector *vector)
{
  if (vector) {
    bool is_manyvector = vector->is_manyvector;
    N_VDestroy(vector->nvector); // The array vector destroy callback frees its wrapper.
    if (is_manyvector) {
      gkyl_free(vector);
    }
  }
}

struct sundials_gk_nvector *
gkyl_sundials_gk_nvector_many_new(
  struct gkyl_sundials_gk *sgk, int num_nvectors, struct sundials_gk_nvector *const nvectors[]
)
{
  assert(num_nvectors > 0);

  N_Vector *parts = gkyl_malloc(num_nvectors * sizeof *parts);
  for (int i = 0; i < num_nvectors; ++i) {
    parts[i] = nvectors[i]->nvector;
  }

  N_Vector nvector = N_VNew_ManyVector(num_nvectors, parts, sgk->ctx);
  gkyl_free(parts); // ManyVector copies the pointer table, but borrows the array vectors.
  if (!nvector) {
    return NULL;
  }

  struct sundials_gk_nvector *vector = gkyl_malloc(sizeof *vector);
  *vector = (struct sundials_gk_nvector){.nvector = nvector, .is_manyvector = true};
  return vector;
}

#endif
