// Binary geometry bundle for GKYL_GEOMETRY_FROMFILE: the host geometry arrays the legacy
// reader (gkyl_gyrokinetic_app_read_geometry) sets, dumped as they are after it (ghost
// cells and surface post-processing included), one file per rank, so that a later run
// restores them with one sequential read instead of tens of geometry files.
//
// The legacy reader also sets the app grid to the grid of the geometry files (the header
// of the jacobgeo file), which may differ from the input grid: the bundle records that grid
// and restores it the same way, so that a run gets the same grid from either.
//
// A bundle is only used if its header matches the run: format and machine (magic, version,
// endianness, type sizes), the explicit provenance tag of the user (never the app name),
// grid, basis, decomposition and the geometry inputs that select what was read
// (has_LCFS, x_LCFS, position map, neutral species, dxdz_grad), and if the digest of its
// content (metadata, file grid and arrays) and the bmag extrema of the restored geometry
// match, on every rank (the legacy reader is collective). If not, the legacy files are read
// on all ranks (and the bundles rewritten), or the run stops with geometry.bundle_required.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <gkyl_array_rio_priv.h>
#include <gkyl_gyrokinetic_priv.h>

#define GK_GEO_BUNDLE_MAGIC "GKYLGEOB"
#define GK_GEO_BUNDLE_VERSION 2u // 2: the file grid
#define GK_GEO_BUNDLE_ENDIAN 0x01020304u
#define GK_GEO_BUNDLE_MAX_ARRAYS 128
#define GK_GEO_BUNDLE_NAME_LEN 48
#define GK_GEO_BUNDLE_MAX_META (1u << 24) // bound on the metadata of a (corrupted) header

// What must match between the run that wrote a bundle and the one reading it.
struct gk_geo_bundle_key {
  char magic[8];
  uint32_t version, endian, sizeof_double, sizeof_long;
  char tag[128];
  int32_t rank, num_ranks;
  int32_t cdim, poly_order, basis_type, num_basis, num_surf_basis;
  int32_t grid_ndim, grid_cells[GKYL_MAX_CDIM];
  double grid_lower[GKYL_MAX_CDIM], grid_upper[GKYL_MAX_CDIM];
  int32_t local_lower[GKYL_MAX_CDIM], local_upper[GKYL_MAX_CDIM];
  int32_t global_lower[GKYL_MAX_CDIM], global_upper[GKYL_MAX_CDIM];
  int32_t has_LCFS, position_map_id, has_kinetic_neut, has_neut;
  double x_LCFS;
};

// The grid of the geometry files, as gkyl_rect_grid_read reads it from a file header.
struct gk_geo_bundle_grid {
  int32_t ndim, cells[GKYL_MAX_CDIM];
  double lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
};

struct gk_geo_bundle_hdr {
  struct gk_geo_bundle_key key;
  int32_t has_dxdz_grad; // selects the arrays (recorded by the legacy reader)
  struct gk_geo_bundle_grid file_grid; // set as the app grid (as by the legacy reader)
  uint64_t meta_size; // bytes of geometry-file metadata following the header
  uint64_t num_arrays;
  double bmag_min, bmag_max; // extrema of geo_int.bmag (gkyl_gk_geometry_reduce_bmag)
  uint64_t digest; // FNV-1a 64 of the metadata, of the file grid and of each array record
};

struct gk_geo_bundle_arr_hdr {
  char name[GK_GEO_BUNDLE_NAME_LEN];
  uint64_t ncomp, size, esznc;
};

struct gk_geo_bundle_list {
  int num;
  struct gkyl_array *arr[GK_GEO_BUNDLE_MAX_ARRAYS];
  char name[GK_GEO_BUNDLE_MAX_ARRAYS][GK_GEO_BUNDLE_NAME_LEN];
};

static void
bundle_list_add(struct gk_geo_bundle_list *list, struct gkyl_array *arr, const char *name)
{
  assert(list->num < GK_GEO_BUNDLE_MAX_ARRAYS);
  list->arr[list->num] = arr;
  snprintf(list->name[list->num], GK_GEO_BUNDLE_NAME_LEN, "%s", name);
  list->num += 1;
}

// The arrays gkyl_gyrokinetic_app_read_geometry sets, under the same conditions.
static void
bundle_list_init(gkyl_gyrokinetic_app *app, bool has_dxdz_grad, struct gk_geo_bundle_list *list)
{
  struct gk_geometry *g = app->gk_geom;
  list->num = 0;
#define ADD(field, name) bundle_list_add(list, g->field, name)
  ADD(geo_corn.mc2p, "corn_mapc2p");
  ADD(geo_corn.mc2nu_pos, "corn_mc2nu_pos");
  ADD(geo_corn.bmag, "corn_bmag");
  ADD(geo_corn.bmag_inv, "corn_bmag_inv");
  ADD(geo_int.mc2p, "int_mapc2p");
  ADD(geo_int.bmag, "int_bmag");
  ADD(geo_int.g_ij, "int_g_ij");
  ADD(geo_int.dxdz, "int_dxdz");
  if (app->cdim < 3 && has_dxdz_grad) {
    ADD(geo_int.dxdz_grad, "int_dxdz_grad");
  }
  ADD(geo_int.dzdx, "int_dzdx");
  ADD(geo_int.normals, "int_normals");
  ADD(geo_int.jacobgeo, "int_jacobgeo");
  ADD(geo_int.jacobgeo_ghost, "int_jacobgeo_ghost");
  ADD(geo_int.jacobgeo_inv, "int_jacobgeo_inv");
  ADD(geo_int.gij, "int_gij");
  if (app->num_neut_species > 0) {
    ADD(geo_int.g_ij_neut, "int_g_ij_neut");
    ADD(geo_int.gij_neut, "int_gij_neut");
  }
  ADD(geo_int.b_i, "int_b_i");
  ADD(geo_int.bcart, "int_bcart");
  ADD(geo_int.cmag, "int_cmag");
  ADD(geo_int.jacobtot, "int_jacobtot");
  ADD(geo_int.jacobtot_inv, "int_jacobtot_inv");
  ADD(geo_int.gxxj, "int_gxxj");
  ADD(geo_int.gxyj, "int_gxyj");
  ADD(geo_int.gyyj, "int_gyyj");
  ADD(geo_int.gxzj, "int_gxzj");
  ADD(geo_int.eps2, "int_eps2");
  ADD(geo_int.qprofile, "int_qprofile");
  ADD(geo_int.B3overB, "int_B3overB");
  ADD(geo_int.dualcurlbhatoverB, "int_dualcurlbhatoverB");
  ADD(geo_int.dualcurlbhat, "int_dualcurlbhat");
  ADD(geo_int.bioverJB, "int_bioverJB");
  ADD(geo_int.B3, "int_B3");
#undef ADD
  for (int dir = 0; dir < app->cdim; ++dir) {
    char nm[GK_GEO_BUNDLE_NAME_LEN];
#define ADDS(field)                                    \
  do {                                                 \
    snprintf(nm, sizeof nm, "surf%d_%s", dir, #field); \
    bundle_list_add(list, g->geo_surf[dir].field, nm); \
  } while (0)
    if (app->has_kinetic_neut) {
      ADDS(dxdz);
    }
    ADDS(jacobgeo);
    ADDS(jacobtot_inv);
    ADDS(b_i);
    ADDS(cmag);
    ADDS(bmag);
    ADDS(normcurlbhat);
    ADDS(B3);
    ADDS(normals);
    ADDS(lenr);
    ADDS(bimpactangle);
    ADDS(deltats);
    ADDS(jacobgeo_ratio);
#undef ADDS
  }
}

static void
bundle_key_init(
  gkyl_gyrokinetic_app *app, const struct gkyl_gk_geometry_inp *geometry_inp, const char *tag,
  struct gk_geo_bundle_key *key
)
{
  memset(key, 0, sizeof *key); // compared with memcmp: clear the padding
  memcpy(key->magic, GK_GEO_BUNDLE_MAGIC, sizeof key->magic);
  key->version = GK_GEO_BUNDLE_VERSION;
  key->endian = GK_GEO_BUNDLE_ENDIAN;
  key->sizeof_double = sizeof(double);
  key->sizeof_long = sizeof(long);
  snprintf(key->tag, sizeof key->tag, "%s", tag);
  int rank, num_ranks;
  gkyl_comm_get_rank(app->comm, &rank);
  gkyl_comm_get_size(app->comm, &num_ranks);
  key->rank = rank;
  key->num_ranks = num_ranks;
  key->cdim = app->cdim;
  key->poly_order = app->basis.poly_order;
  key->basis_type = app->basis.b_type;
  key->num_basis = app->basis.num_basis;
  key->num_surf_basis = app->gk_geom->num_surf_basis;
  key->grid_ndim = app->grid.ndim;
  for (int d = 0; d < app->grid.ndim; ++d) {
    key->grid_cells[d] = app->grid.cells[d];
    key->grid_lower[d] = app->grid.lower[d];
    key->grid_upper[d] = app->grid.upper[d];
    key->local_lower[d] = app->local.lower[d];
    key->local_upper[d] = app->local.upper[d];
    key->global_lower[d] = app->global.lower[d];
    key->global_upper[d] = app->global.upper[d];
  }
  key->has_LCFS = geometry_inp->has_LCFS;
  key->x_LCFS = geometry_inp->has_LCFS ? geometry_inp->x_LCFS : 0.0;
  key->position_map_id = app->position_map ? (int)app->position_map->id : -1;
  key->has_kinetic_neut = app->has_kinetic_neut;
  key->has_neut = app->num_neut_species > 0;
}

static uint64_t
fnv1a(uint64_t h, const void *data, size_t n)
{
  const unsigned char *p = data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

#define FNV1A_INIT 14695981039346656037ull

// Digest of the fields of the file grid (not of the padding of its struct).
static uint64_t
fnv1a_grid(uint64_t h, const struct gk_geo_bundle_grid *g)
{
  h = fnv1a(h, &g->ndim, sizeof g->ndim);
  h = fnv1a(h, g->cells, sizeof g->cells);
  h = fnv1a(h, g->lower, sizeof g->lower);
  return fnv1a(h, g->upper, sizeof g->upper);
}

static void
bundle_file_name(const char *base, const struct gk_geo_bundle_key *key, char *out, size_t sz)
{
  snprintf(out, sz, "%s.r%d-of-%d.gkylgeo", base, key->rank, key->num_ranks);
}

// The validated bundle of this rank, applied only once all ranks have one (see
// gyrokinetic_app_read_geometry_cached).
struct gk_geo_bundle_loaded {
  char *meta; // metadata of the jacobgeo file header (owned)
  uint64_t meta_size;
  int32_t has_dxdz_grad;
  struct gk_geo_bundle_grid file_grid;
};

// Restore the geometry arrays from the bundle. Returns NULL on success (the metadata is then
// in *out, to be applied with bundle_apply or freed), otherwise the reason (the arrays may
// then be partially overwritten: the caller reads the legacy files). Purely local: no
// communication, so ranks may disagree on the result.
static const char *
bundle_read(
  gkyl_gyrokinetic_app *app, const struct gk_geo_bundle_key *key, const char *fname,
  struct gk_geo_bundle_loaded *out
)
{
  out->meta = 0;
  out->meta_size = 0;
  out->has_dxdz_grad = 0;
  FILE *fp = fopen(fname, "rb");
  if (!fp) {
    return "no bundle file";
  }
  const char *why = 0;
  char *meta = 0;
  struct gk_geo_bundle_hdr hdr;
  if (1 != fread(&hdr, sizeof hdr, 1, fp)) {
    why = "truncated header";
  } else if (0 != memcmp(&hdr.key, key, sizeof *key)) {
    why = strncmp(hdr.key.magic, GK_GEO_BUNDLE_MAGIC, sizeof hdr.key.magic) != 0 ?
            "not a geometry bundle" :
          strncmp(hdr.key.tag, key->tag, sizeof key->tag) != 0 ?
            "provenance tag differs" :
            "format, grid, basis, decomposition or geometry inputs differ";
  }

  struct gk_geo_bundle_list list;
  uint64_t digest = FNV1A_INIT;
  if (!why && hdr.meta_size > GK_GEO_BUNDLE_MAX_META) {
    why = "metadata size out of range";
  }
  if (!why && (hdr.file_grid.ndim < 1 || hdr.file_grid.ndim > GKYL_MAX_CDIM)) {
    why = "file grid out of range";
  }
  if (!why) {
    bundle_list_init(app, hdr.has_dxdz_grad, &list);
    meta = gkyl_malloc(GKYL_MAX2(hdr.meta_size, 1));
    if (hdr.num_arrays != (uint64_t)list.num) {
      why = "array set differs";
    } else if (hdr.meta_size && 1 != fread(meta, hdr.meta_size, 1, fp)) {
      why = "truncated metadata";
    } else {
      digest = fnv1a(digest, meta, hdr.meta_size);
      digest = fnv1a_grid(digest, &hdr.file_grid);
    }
  }
  for (int i = 0; !why && i < list.num; ++i) {
    struct gk_geo_bundle_arr_hdr ah;
    struct gkyl_array *arr = list.arr[i];
    if (1 != fread(&ah, sizeof ah, 1, fp)) {
      why = "truncated array header";
    } else if (strncmp(ah.name, list.name[i], GK_GEO_BUNDLE_NAME_LEN) != 0 ||
               ah.ncomp != (uint64_t)arr->ncomp || ah.size != (uint64_t)arr->size ||
               ah.esznc != (uint64_t)arr->esznc) {
      why = "array name or shape differs";
    } else if (arr->size && 1 != fread(arr->data, arr->esznc * arr->size, 1, fp)) {
      why = "truncated array data";
    } else {
      digest = fnv1a(digest, &ah, sizeof ah);
      digest = fnv1a(digest, arr->data, arr->esznc * arr->size);
    }
  }
  if (!why && digest != hdr.digest) {
    why = "content digest differs";
  }
  if (!why && (gkyl_gk_geometry_reduce_bmag(app->gk_geom, GKYL_MIN) != hdr.bmag_min ||
               gkyl_gk_geometry_reduce_bmag(app->gk_geom, GKYL_MAX) != hdr.bmag_max)) {
    why = "bmag extrema differ";
  }
  fclose(fp);

  if (!why) {
    out->meta = meta;
    out->meta_size = hdr.meta_size;
    out->has_dxdz_grad = hdr.has_dxdz_grad;
    out->file_grid = hdr.file_grid;
  } else {
    gkyl_free(meta);
  }
  return why;
}

// Finish restoring a validated bundle as the legacy reader does: the app grid (set from the
// file grid as gkyl_rect_grid_read sets it from the jacobgeo header), metadata, then the
// record of the dxdz_grad file. Frees the loaded metadata.
static void
bundle_apply(gkyl_gyrokinetic_app *app, struct gk_geo_bundle_loaded *ld)
{
  const struct gk_geo_bundle_grid *fg = &ld->file_grid;
  double lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
  int cells[GKYL_MAX_CDIM];
  for (int d = 0; d < fg->ndim; ++d) {
    lower[d] = fg->lower[d];
    upper[d] = fg->upper[d];
    cells[d] = fg->cells[d];
  }
  gkyl_rect_grid_init(&app->grid, fg->ndim, lower, upper, cells);

  struct gkyl_array_header_info mhdr = {.meta = ld->meta, .meta_size = ld->meta_size};
  gyrokinetic_app_read_geometry_meta(app, &mhdr);
  gkyl_gk_geometry_reset_io_meta(app->gk_geom);
  if (app->cdim < 3) {
    app->gk_geom->has_dxdz_grad = ld->has_dxdz_grad;
  }
  gkyl_free(ld->meta);
  ld->meta = 0;
}

// Write the bundle of the geometry the legacy reader just set (atomically: a temporary
// file renamed into place). Returns false on failure (the run goes on without it).
static bool
bundle_write(
  gkyl_gyrokinetic_app *app, const struct gkyl_gk_geometry_inp *geometry_inp,
  const struct gk_geo_bundle_key *key, const char *fname
)
{
  // The metadata the legacy reader parsed, from the header of the jacobgeo file.
  cstr jacNm =
    cstr_from_fmt("%s%s-%s.gkyl", geometry_inp->geometry_path, app->name, "geo_int_jacobgeo");
  struct gkyl_rect_grid fgrid;
  struct gkyl_array_header_info fhdr = {0};
  int status = gkyl_grid_sub_array_header_read(&fgrid, &fhdr, jacNm.str);
  cstr_drop(&jacNm);
  if (status != GKYL_ARRAY_RIO_SUCCESS) {
    return false;
  }

  // The grid the legacy reader set as the app grid.
  if (fgrid.ndim < 1 || fgrid.ndim > GKYL_MAX_CDIM) {
    gkyl_grid_sub_array_header_release(&fhdr);
    return false;
  }
  struct gk_geo_bundle_hdr hdr = {0};
  hdr.key = *key;
  hdr.has_dxdz_grad = app->cdim < 3 && app->gk_geom->has_dxdz_grad;
  hdr.file_grid.ndim = fgrid.ndim;
  for (int d = 0; d < fgrid.ndim; ++d) {
    hdr.file_grid.cells[d] = fgrid.cells[d];
    hdr.file_grid.lower[d] = fgrid.lower[d];
    hdr.file_grid.upper[d] = fgrid.upper[d];
  }
  hdr.meta_size = fhdr.meta_size;
  struct gk_geo_bundle_list list;
  bundle_list_init(app, hdr.has_dxdz_grad, &list);
  hdr.num_arrays = list.num;
  hdr.bmag_min = gkyl_gk_geometry_reduce_bmag(app->gk_geom, GKYL_MIN);
  hdr.bmag_max = gkyl_gk_geometry_reduce_bmag(app->gk_geom, GKYL_MAX);

  struct gk_geo_bundle_arr_hdr ah[list.num];
  uint64_t digest = fnv1a(FNV1A_INIT, fhdr.meta, fhdr.meta_size);
  digest = fnv1a_grid(digest, &hdr.file_grid);
  for (int i = 0; i < list.num; ++i) {
    memset(&ah[i], 0, sizeof ah[i]);
    snprintf(ah[i].name, sizeof ah[i].name, "%s", list.name[i]);
    ah[i].ncomp = list.arr[i]->ncomp;
    ah[i].size = list.arr[i]->size;
    ah[i].esznc = list.arr[i]->esznc;
    digest = fnv1a(digest, &ah[i], sizeof ah[i]);
    digest = fnv1a(digest, list.arr[i]->data, list.arr[i]->esznc * list.arr[i]->size);
  }
  hdr.digest = digest;

  size_t tsz = strlen(fname) + 32;
  char tmp_name[tsz];
  snprintf(tmp_name, tsz, "%s.tmp%ld", fname, (long)getpid());
  bool ok = false;
  FILE *fp = fopen(tmp_name, "wb");
  if (fp) {
    ok = 1 == fwrite(&hdr, sizeof hdr, 1, fp);
    ok = ok && (!fhdr.meta_size || 1 == fwrite(fhdr.meta, fhdr.meta_size, 1, fp));
    for (int i = 0; ok && i < list.num; ++i) {
      struct gkyl_array *arr = list.arr[i];
      ok = 1 == fwrite(&ah[i], sizeof ah[i], 1, fp);
      ok = ok && (!arr->size || 1 == fwrite(arr->data, arr->esznc * arr->size, 1, fp));
    }
    ok = (0 == fclose(fp)) && ok;
    ok = ok && 0 == rename(tmp_name, fname);
    if (!ok) {
      remove(tmp_name);
    }
  }
  gkyl_grid_sub_array_header_release(&fhdr);
  return ok;
}

void
gyrokinetic_app_read_geometry_cached(
  gkyl_gyrokinetic_app *app, struct gkyl_gk_geometry_inp *geometry_inp,
  const struct gkyl_gyrokinetic_geometry *ginp
)
{
  bool use_bundle = ginp->bundle_file[0] != '\0' && ginp->bundle_tag[0] != '\0';
  if (!use_bundle) {
    if (ginp->bundle_required) {
      gkyl_exit(
        "Geometry bundle required, but geometry.bundle_file or geometry.bundle_tag is empty."
      );
    }
    gkyl_gyrokinetic_app_read_geometry(app, geometry_inp);
    return;
  }

  struct gk_geo_bundle_key key;
  bundle_key_init(app, geometry_inp, ginp->bundle_tag, &key);
  size_t fsz = strlen(ginp->bundle_file) + 64;
  char fname[fsz];
  bundle_file_name(ginp->bundle_file, &key, fname, fsz);

  struct gk_geo_bundle_loaded loaded;
  const char *why = bundle_read(app, &key, fname, &loaded);

  // Consensus: the legacy reader is collective (gkyl_comm_array_read/_sync), so either every
  // rank restores its bundle or every rank reads the legacy files, even if only one rank
  // rejected its bundle.
  int bundle_ok_local = why ? 0 : 1, bundle_ok = 0;
  gkyl_comm_allreduce_host(app->comm, GKYL_INT, GKYL_MIN, 1, &bundle_ok_local, &bundle_ok);
  if (bundle_ok) {
    bundle_apply(app, &loaded);
    return;
  }
  gkyl_free(loaded.meta); // NULL unless this rank's bundle was valid

  if (!why) {
    fprintf(stderr, "Geometry bundle '%s' valid, but not on every rank.\n", fname);
  } else if (ginp->bundle_required || strcmp(why, "no bundle file") != 0) {
    fprintf(stderr, "Geometry bundle '%s' not usable: %s.\n", fname, why);
  }
  if (ginp->bundle_required) {
    gkyl_exit("Geometry bundle required.");
  }
  gkyl_gyrokinetic_app_read_geometry(app, geometry_inp);
  if (!bundle_write(app, geometry_inp, &key, fname)) {
    gkyl_gyrokinetic_app_cout(app, stderr, "Could not write geometry bundle '%s'.\n", fname);
  }
}
