#include <gkyl_vlasov_dist_priv.h>
#include <gkyl_vlasov_dist.h>
#include <gkyl_vlasov_dist_moments_priv.h>

typedef struct gkyl_dist_proj_type *(*dist_proj_new_t)(
  int cdim, int pdim, int poly_order, int num_config, int num_phase,
  enum gkyl_model_id model_id);

struct dist_constructors {
  dist_proj_new_t projection;
  dist_moments_new_t moments;
};

static const struct dist_constructors dist_constructors[] = {
  [GKYL_DIST_TYPE_LTE] = {
    .projection = gkyl_vlasov_lte_new,
    .moments = gkyl_vlasov_lte_moments_new,
  },
  [GKYL_DIST_TYPE_MULTI_TEMP_MAX] = {
    .projection = gkyl_vlasov_multi_temp_max_new,
    .moments = gkyl_vlasov_multi_temp_max_moments_new,
  },
  [GKYL_DIST_TYPE_KAPPA] = {
    .projection = gkyl_vlasov_kappa_new,
    .moments = gkyl_vlasov_kappa_moments_new,
  },
};

struct gkyl_dist_proj_type * gkyl_vlasov_dist_new(
  int cdim, int pdim, int poly_order, int num_config, int num_phase,
  enum gkyl_model_id model_id, enum gkyl_distribution_projection dist_id)
{
  return dist_constructors[dist_id].projection(
    cdim, pdim, poly_order, num_config, num_phase, model_id);
}

struct gkyl_vlasov_dist_moments *gkyl_vlasov_dist_moments_inew(
  const struct gkyl_vlasov_dist_moments_inp *inp)
{
  return dist_constructors[inp->dist_id].moments(inp);
}