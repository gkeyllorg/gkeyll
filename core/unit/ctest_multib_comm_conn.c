#include <acutest.h>

#include <gkyl_block_geom.h>
#include <gkyl_multib_comm_conn.h>
#include <gkyl_multib_comm_conn_priv.h>
#include <gkyl_null_comm.h>

static struct gkyl_block_geom *
create_L_domain(const int *cuts)
{
  // 2D with 3 blocks
  struct gkyl_block_geom *bgeom = gkyl_block_geom_new(2, 3);

  /* Block layout

     +------+
     |0     |
     |      |
     +------+-----+
     |1     |2    |
     |      |     |
     +------+-----+
    
  */

  // block 0
  gkyl_block_geom_set_block(
    bgeom, 0,
    &(struct gkyl_block_geom_info){
      .lower = {0, 0},
      .upper = {1, 1},
      .cells = {300, 300},
      .cuts = {cuts[0], cuts[1]},

      .connections[0] =
        {
          // x-direction connections
          {.bid = 0, .dir = 0, .edge = GKYL_PHYSICAL}, // physical boundary
          {.bid = 0, .dir = 0, .edge = GKYL_PHYSICAL}, // physical boundary
        },
      .connections[1] =
        {
          // y-direction connections
          {.bid = 1, .dir = 1, .edge = GKYL_UPPER_POSITIVE},
          {.bid = 0, .dir = 1, .edge = GKYL_PHYSICAL}, // physical boundary
        },
    }
  );

  // block 1
  gkyl_block_geom_set_block(
    bgeom, 1,
    &(struct gkyl_block_geom_info){
      .lower = {0, 0},
      .upper = {1, 1},
      .cells = {300, 300},
      .cuts = {cuts[0], cuts[1]},

      .connections[0] =
        {
          // x-direction connections
          {.bid = 0, .dir = 0, .edge = GKYL_PHYSICAL}, // physical boundary
          {.bid = 2, .dir = 0, .edge = GKYL_LOWER_POSITIVE},
        },
      .connections[1] =
        {
          // y-direction connections
          {.bid = 0, .dir = 1, .edge = GKYL_PHYSICAL}, // physical boundary
          {.bid = 0, .dir = 1, .edge = GKYL_LOWER_POSITIVE},
        },
    }
  );

  // block 2
  gkyl_block_geom_set_block(
    bgeom, 2,
    &(struct gkyl_block_geom_info){
      .lower = {0, 0},
      .upper = {1, 1},
      .cells = {300, 300},
      .cuts = {cuts[0], cuts[1]},

      .connections[0] =
        {
          // x-direction connections
          {.bid = 1, .dir = 0, .edge = GKYL_UPPER_POSITIVE},
          {.bid = 0, .dir = 0, .edge = GKYL_PHYSICAL}, // physical boundary
        },
      .connections[1] =
        {
          // y-direction connections
          {.bid = 0, .dir = 1, .edge = GKYL_PHYSICAL}, // physical boundary
          {.bid = 0, .dir = 1, .edge = GKYL_PHYSICAL}, // physical boundary
        },
    }
  );

  return bgeom;
}

static void
test_multib_comm_conn_0_ho(void)
{
  struct gkyl_comm_conn cclist[] = {{.rank = 1}, {.rank = 2}};

  struct gkyl_multib_comm_conn *mbcc = gkyl_multib_comm_conn_new(2, cclist);

  TEST_CHECK(mbcc->num_comm_conn == 2);

  gkyl_multib_comm_conn_release(mbcc);
}

static void
test_multib_comm_conn_L_domain_send_c1_ho(void)
{
  struct gkyl_block_geom *geom = create_L_domain((int[]){1, 1});
  struct gkyl_block_topo *topo = gkyl_block_geom_topo(geom);

  int num_blocks = topo->num_blocks;
  int num_cuts[num_blocks];
  int nghost[] = {1, 1};

  // construct decomp objects
  struct gkyl_rect_decomp **decomp = gkyl_malloc(sizeof(struct gkyl_rect_decomp *[num_blocks]));
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_block_geom_info *ginfo = gkyl_block_geom_get_block(geom, i);

    num_cuts[i] = 1;
    for (int d = 0; d < topo->ndim; ++d) {
      num_cuts[i] *= ginfo->cuts[d];
    }

    struct gkyl_range range;
    gkyl_create_global_range(2, ginfo->cells, &range);
    decomp[i] = gkyl_rect_decomp_new_from_cuts(2, ginfo->cuts, &range);
  }

  // for testing
  int num_send_neigh[] = {1, 2, 1};

  // for testing (these hard-coded values depend on how the algorithm
  // is implemented)
  struct gkyl_comm_conn conn_0[] = {{.block_id = 1, .rank = 0}};
  gkyl_range_init(&conn_0[0].range, 2, (int[]){1, 1}, (int[]){300, 1});

  struct gkyl_comm_conn conn_1[] = {{.block_id = 2, .rank = 0}, {.block_id = 0, .rank = 0}};
  gkyl_range_init(&conn_1[0].range, 2, (int[]){300, 1}, (int[]){300, 300});
  gkyl_range_init(&conn_1[1].range, 2, (int[]){1, 300}, (int[]){300, 300});

  struct gkyl_comm_conn conn_2[] = {{.block_id = 1, .rank = 0}};
  gkyl_range_init(&conn_2[0].range, 2, (int[]){1, 1}, (int[]){1, 300});

  struct gkyl_comm_conn *block_conn[] = {conn_0, conn_1, conn_2};

  for (int bid = 0; bid < num_blocks; ++bid) {
    for (int brank = 0; brank < num_cuts[bid]; ++brank) {
      struct gkyl_multib_comm_conn *mbcc =
        gkyl_multib_comm_conn_new_send(bid, brank, nghost, &topo->conn[bid], decomp);

      TEST_CHECK(num_send_neigh[bid] == mbcc->num_comm_conn);
      for (int ns = 0; ns < mbcc->num_comm_conn; ++ns) {
        TEST_CHECK(block_conn[bid][ns].block_id == mbcc->comm_conn[ns].block_id);
        TEST_CHECK(block_conn[bid][ns].rank == mbcc->comm_conn[ns].rank);
        TEST_CHECK(gkyl_range_compare(&block_conn[bid][ns].range, &mbcc->comm_conn[ns].range));
      }

      gkyl_multib_comm_conn_release(mbcc);
    }
  }

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rect_decomp_release(decomp[i]);
  }
  gkyl_free(decomp);

  gkyl_block_topo_release(topo);
  gkyl_block_geom_release(geom);
}

static void
test_multib_comm_conn_L_domain_send_c3_ho(void)
{
  // THIS IS ONLY A PARTIAL TEST: checks send volume is correct and
  // total sends are correct

  struct gkyl_block_geom *geom = create_L_domain((int[]){3, 3});
  struct gkyl_block_topo *topo = gkyl_block_geom_topo(geom);

  int num_blocks = topo->num_blocks;
  int num_cuts[num_blocks];
  int nghost[] = {1, 1};

  int elo[2], eup[2];
  for (int d = 0; d < 2; ++d) {
    elo[d] = eup[d] = nghost[d];
  }

  // construct decomp objects
  struct gkyl_rect_decomp **decomp = gkyl_malloc(sizeof(struct gkyl_rect_decomp *[num_blocks]));
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_block_geom_info *ginfo = gkyl_block_geom_get_block(geom, i);

    num_cuts[i] = 1;
    for (int d = 0; d < topo->ndim; ++d) {
      num_cuts[i] *= ginfo->cuts[d];
    }

    struct gkyl_range range;
    gkyl_create_global_range(2, ginfo->cells, &range);
    decomp[i] = gkyl_rect_decomp_new_from_cuts(2, ginfo->cuts, &range);
  }

  int nsend_tot = 0;
  for (int bid = 0; bid < num_blocks; ++bid) {
    for (int brank = 0; brank < num_cuts[bid]; ++brank) {
      struct gkyl_multib_comm_conn *mbcc =
        gkyl_multib_comm_conn_new_send(bid, brank, nghost, &topo->conn[bid], decomp);

      for (int ns = 0; ns < mbcc->num_comm_conn; ++ns) {
        nsend_tot += 1;
        TEST_CHECK(mbcc->comm_conn[ns].range.volume == 100);
      }

      gkyl_multib_comm_conn_release(mbcc);
    }
  }

  TEST_CHECK(nsend_tot == 12);

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rect_decomp_release(decomp[i]);
  }
  gkyl_free(decomp);

  gkyl_block_topo_release(topo);
  gkyl_block_geom_release(geom);
}

static void
test_multib_comm_conn_L_domain_recv_c1_ho(void)
{
  struct gkyl_block_geom *geom = create_L_domain((int[]){1, 1});
  struct gkyl_block_topo *topo = gkyl_block_geom_topo(geom);

  int num_blocks = topo->num_blocks;
  int num_cuts[num_blocks];
  int nghost[] = {1, 1};

  // construct decomp objects
  struct gkyl_rect_decomp **decomp = gkyl_malloc(sizeof(struct gkyl_rect_decomp *[num_blocks]));
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_block_geom_info *ginfo = gkyl_block_geom_get_block(geom, i);

    num_cuts[i] = 1;
    for (int d = 0; d < topo->ndim; ++d) {
      num_cuts[i] *= ginfo->cuts[d];
    }

    struct gkyl_range range;
    gkyl_create_global_range(2, ginfo->cells, &range);
    decomp[i] = gkyl_rect_decomp_new_from_cuts(2, ginfo->cuts, &range);
  }

  // for testing
  int num_send_neigh[] = {1, 2, 1};

  // for testing (these hard-coded values depend on how the algorithm
  // is implemented)
  struct gkyl_comm_conn conn_0[] = {{.block_id = 1, .rank = 0}};
  gkyl_range_init(&conn_0[0].range, 2, (int[]){1, 0}, (int[]){300, 0});

  struct gkyl_comm_conn conn_1[] = {{.block_id = 2, .rank = 0}, {.block_id = 0, .rank = 0}};
  gkyl_range_init(&conn_1[0].range, 2, (int[]){301, 1}, (int[]){301, 300});
  gkyl_range_init(&conn_1[1].range, 2, (int[]){1, 301}, (int[]){300, 301});

  struct gkyl_comm_conn conn_2[] = {{.block_id = 1, .rank = 0}};
  gkyl_range_init(&conn_2[0].range, 2, (int[]){0, 1}, (int[]){0, 300});

  struct gkyl_comm_conn *block_conn[] = {conn_0, conn_1, conn_2};

  for (int bid = 0; bid < num_blocks; ++bid) {
    for (int brank = 0; brank < num_cuts[bid]; ++brank) {
      struct gkyl_multib_comm_conn *mbcc =
        gkyl_multib_comm_conn_new_recv(bid, brank, nghost, &topo->conn[bid], decomp);

      TEST_CHECK(num_send_neigh[bid] == mbcc->num_comm_conn);
      for (int ns = 0; ns < mbcc->num_comm_conn; ++ns) {
        TEST_CHECK(block_conn[bid][ns].block_id == mbcc->comm_conn[ns].block_id);
        TEST_CHECK(block_conn[bid][ns].rank == mbcc->comm_conn[ns].rank);
        TEST_CHECK(gkyl_range_compare(&block_conn[bid][ns].range, &mbcc->comm_conn[ns].range));
      }

      gkyl_multib_comm_conn_release(mbcc);
    }
  }

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rect_decomp_release(decomp[i]);
  }
  gkyl_free(decomp);

  gkyl_block_topo_release(topo);
  gkyl_block_geom_release(geom);
}

static void
test_multib_comm_conn_L_domain_recv_c3_ho(void)
{
  // THIS IS ONLY A PARTIAL TEST: checks recv volume is correct and
  // total recvs are correct

  struct gkyl_block_geom *geom = create_L_domain((int[]){3, 3});
  struct gkyl_block_topo *topo = gkyl_block_geom_topo(geom);

  int num_blocks = topo->num_blocks;
  int num_cuts[num_blocks];
  int nghost[] = {1, 1};

  int elo[2], eup[2];
  for (int d = 0; d < 2; ++d) {
    elo[d] = eup[d] = nghost[d];
  }

  // construct decomp objects
  struct gkyl_rect_decomp **decomp = gkyl_malloc(sizeof(struct gkyl_rect_decomp *[num_blocks]));
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_block_geom_info *ginfo = gkyl_block_geom_get_block(geom, i);

    num_cuts[i] = 1;
    for (int d = 0; d < topo->ndim; ++d) {
      num_cuts[i] *= ginfo->cuts[d];
    }

    struct gkyl_range range;
    gkyl_create_global_range(2, ginfo->cells, &range);
    decomp[i] = gkyl_rect_decomp_new_from_cuts(2, ginfo->cuts, &range);
  }

  int nrecv_tot = 0;
  for (int bid = 0; bid < num_blocks; ++bid) {
    for (int brank = 0; brank < num_cuts[bid]; ++brank) {
      struct gkyl_multib_comm_conn *mbcc =
        gkyl_multib_comm_conn_new_recv(bid, brank, nghost, &topo->conn[bid], decomp);

      for (int ns = 0; ns < mbcc->num_comm_conn; ++ns) {
        nrecv_tot += 1;
        TEST_CHECK(mbcc->comm_conn[ns].range.volume == 100);
      }

      gkyl_multib_comm_conn_release(mbcc);
    }
  }

  TEST_CHECK(nrecv_tot == 12);

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rect_decomp_release(decomp[i]);
  }
  gkyl_free(decomp);

  gkyl_block_topo_release(topo);
  gkyl_block_geom_release(geom);
}

static void
test_L_domain_sync_c3(void)
{
  struct gkyl_block_geom *geom = create_L_domain((int[]){3, 3});
  struct gkyl_block_topo *topo = gkyl_block_geom_topo(geom);

  int num_blocks = topo->num_blocks;
  int num_cuts[num_blocks];
  int nghost[] = {1, 1};

  int elo[2], eup[2];
  for (int d = 0; d < 2; ++d) {
    elo[d] = eup[d] = nghost[d];
  }

  // construct decomp objects
  struct gkyl_rect_decomp **decomp = gkyl_malloc(sizeof(struct gkyl_rect_decomp *[num_blocks]));
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_block_geom_info *ginfo = gkyl_block_geom_get_block(geom, i);

    num_cuts[i] = 1;
    for (int d = 0; d < topo->ndim; ++d) {
      num_cuts[i] *= ginfo->cuts[d];
    }

    struct gkyl_range range;
    gkyl_create_global_range(2, ginfo->cells, &range);
    decomp[i] = gkyl_rect_decomp_new_from_cuts(2, ginfo->cuts, &range);
  }

  for (int bid = 0; bid < num_blocks; ++bid) {
    for (int brank = 0; brank < num_cuts[bid]; ++brank) {
      struct gkyl_multib_comm_conn *mbcc =
        gkyl_multib_comm_conn_new_recv(bid, brank, nghost, &topo->conn[bid], decomp);
      gkyl_multib_comm_conn_release(mbcc);
    }
  }

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rect_decomp_release(decomp[i]);
  }
  gkyl_free(decomp);

  gkyl_block_topo_release(topo);
  gkyl_block_geom_release(geom);
}

/**
 * Empty face exchanges, including a periodic direction with zero ghosts, do no work.
 */
static void
test_multib_comm_conn_empty_ho(void)
{
  struct gkyl_rect_decomp *decomp[] = {
    gkyl_rect_decomp_new_from_cuts_and_cells(2, (int[]){1, 1}, (int[]){4, 4})
  };
  struct gkyl_block_connections topology = {0};
  for (int dir = 0; dir < 2; ++dir) {
    for (int edge = 0; edge < 2; ++edge) {
      topology.connections[dir][edge].edge = GKYL_PHYSICAL;
    }
  }
  struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){0});

  for (int periodic = 0; periodic < 2; ++periodic) {
    if (periodic) {
      topology.connections[1][0] =
        (struct gkyl_target_edge){.bid = 0, .dir = 1, .edge = GKYL_UPPER_POSITIVE};
      topology.connections[1][1] =
        (struct gkyl_target_edge){.bid = 0, .dir = 1, .edge = GKYL_LOWER_POSITIVE};
    }
    int ghosts[] = {0, 0}, block[] = {0};
    struct gkyl_multib_comm_conn *send =
      gkyl_multib_comm_conn_new_send(0, 0, ghosts, &topology, decomp);
    struct gkyl_multib_comm_conn *recv =
      gkyl_multib_comm_conn_new_recv(0, 0, ghosts, &topology, decomp);
    TEST_CHECK(send->num_comm_conn == 0);
    TEST_CHECK(recv->num_comm_conn == 0);
    TEST_CHECK(gkyl_multib_comm_conn_array_transfer(comm, 1, block, &send, &recv, NULL, NULL) == 0);
    gkyl_multib_comm_conn_release(send);
    gkyl_multib_comm_conn_release(recv);
  }
  gkyl_comm_release(comm);
  gkyl_rect_decomp_release(decomp[0]);
}

/**
 * Check same-side copies and packing in every 3D direction using integer components.
 *
 * @param use_gpu Exercise device arrays and packing kernels when true.
 */
static void
multib_check_flip(bool use_gpu)
{
  struct gkyl_range parent;
  gkyl_range_init_from_shape1(&parent, 3, (int[]){8, 8, 8});
  for (int dir = 0; dir < 3; ++dir) {
    for (int width = 2; width <= 3; ++width) {
      int lower[] = {1, 2, 1}, upper[] = {4, 5, 4};
      upper[dir] = lower[dir] + width - 1;
      struct gkyl_comm_conn conn = {
        .src_dir = dir,
        .tar_dir = dir,
        .src_edge = GKYL_LOWER_POSITIVE,
        .tar_edge = GKYL_LOWER_POSITIVE,
      };
      gkyl_sub_range_init(&conn.range, &parent, lower, upper);
      int out_lower[] = {3, 1, 2}, out_upper[3];
      for (int d = 0; d < 3; ++d) {
        out_upper[d] = out_lower[d] + upper[d] - lower[d];
      }
      struct gkyl_range out_range;
      gkyl_sub_range_init(&out_range, &parent, out_lower, out_upper);

      // Separate source and destination arrays also check preservation outside the ghost range.
      struct gkyl_array *src_ho = gkyl_array_new(GKYL_INT, 3, parent.volume);
      struct gkyl_array *dst_ho = gkyl_array_new(GKYL_INT, 3, parent.volume);
      struct gkyl_array *buf_ho = gkyl_array_new(GKYL_INT, 3, conn.range.volume);
      for (long cell = 0; cell < parent.volume; ++cell) {
        int *src = gkyl_array_fetch(src_ho, cell), *dst = gkyl_array_fetch(dst_ho, cell);
        for (int k = 0; k < 3; ++k) {
          src[k] = 10 + 3 * cell + k;
          dst[k] = -1;
        }
      }
      struct gkyl_array *src = use_gpu ? gkyl_array_cu_dev_new(GKYL_INT, 3, parent.volume) :
                                         gkyl_array_acquire(src_ho);
      struct gkyl_array *dst = use_gpu ? gkyl_array_cu_dev_new(GKYL_INT, 3, parent.volume) :
                                         gkyl_array_acquire(dst_ho);
      struct gkyl_array *buf = use_gpu ? gkyl_array_cu_dev_new(GKYL_INT, 3, conn.range.volume) :
                                         gkyl_array_acquire(buf_ho);
      gkyl_array_copy(src, src_ho);
      gkyl_array_copy(dst, dst_ho);
      gkyl_multib_comm_conn_copy(dst, src, &out_range, &conn);
      gkyl_multib_comm_conn_pack(buf->data, src, &conn);
      gkyl_array_copy(dst_ho, dst);
      gkyl_array_copy(buf_ho, buf);

      // The exact donor is determined by distance from the connected face.
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &parent);
      while (gkyl_range_iter_next(&iter)) {
        const int *actual = gkyl_array_cfetch(dst_ho, gkyl_range_idx(&parent, iter.idx));
        bool inside = gkyl_range_contains_idx(&out_range, iter.idx);
        int donor[3];
        for (int d = 0; d < 3; ++d) {
          donor[d] = lower[d] + iter.idx[d] - out_lower[d];
        }
        donor[dir] = upper[dir] - (iter.idx[dir] - out_lower[dir]);
        for (int k = 0; k < 3; ++k) {
          int expected = inside ? 10 + 3 * gkyl_range_idx(&parent, donor) + k : -1;
          TEST_CHECK(actual[k] == expected);
        }
      }
      long cell = 0;
      gkyl_range_iter_init(&iter, &conn.range);
      while (gkyl_range_iter_next(&iter)) {
        int donor[3];
        gkyl_copy_int_arr(3, iter.idx, donor);
        donor[dir] = lower[dir] + upper[dir] - donor[dir];
        const int *actual = gkyl_array_cfetch(buf_ho, cell++);
        for (int k = 0; k < 3; ++k) {
          TEST_CHECK(actual[k] == 10 + 3 * gkyl_range_idx(&parent, donor) + k);
        }
      }

      gkyl_array_release(src);
      gkyl_array_release(dst);
      gkyl_array_release(buf);
      gkyl_array_release(src_ho);
      gkyl_array_release(dst_ho);
      gkyl_array_release(buf_ho);
    }
  }
}

/**
 * Verify host copies of multilayer same-side skins without restricting the array type.
 */
static void
test_multib_comm_conn_flip_ho(void)
{
  multib_check_flip(false);
}

#ifdef GKYL_HAVE_CUDA
/**
 * Verify device packing and local copies for multilayer same-side skins.
 */
static void
test_multib_comm_conn_flip_dev(void)
{
  multib_check_flip(true);
}
#endif

/**
 * Connection constructors retain both endpoint directions from a rotated declaration.
 */
static void
test_multib_comm_conn_endpoint_dirs_ho(void)
{
  struct gkyl_rect_decomp *decomp[2];
  struct gkyl_block_connections topology[2] = {0};
  for (int bid = 0; bid < 2; ++bid) {
    decomp[bid] = gkyl_rect_decomp_new_from_cuts_and_cells(2, (int[]){1, 1}, (int[]){1, 1});
    for (int dir = 0; dir < 2; ++dir) {
      for (int edge = 0; edge < 2; ++edge) {
        topology[bid].connections[dir][edge].edge = GKYL_PHYSICAL;
      }
    }
    topology[bid].connections[bid][1 - bid] = (struct gkyl_target_edge){
      .bid = 1 - bid,
      .dir = 1 - bid,
      .edge = bid == 0 ? GKYL_LOWER_POSITIVE : GKYL_UPPER_POSITIVE,
    };
  }

  // This checks metadata only; general rotated range construction is separate.
  for (int bid = 0; bid < 2; ++bid) {
    struct gkyl_multib_comm_conn *send =
      gkyl_multib_comm_conn_new_send(bid, 0, (int[]){1, 1}, &topology[bid], decomp);
    struct gkyl_multib_comm_conn *recv =
      gkyl_multib_comm_conn_new_recv(bid, 0, (int[]){1, 1}, &topology[bid], decomp);
    TEST_ASSERT(send->num_comm_conn == 1 && recv->num_comm_conn == 1);
    TEST_CHECK(send->comm_conn[0].src_dir == bid);
    TEST_CHECK(send->comm_conn[0].tar_dir == 1 - bid);
    TEST_CHECK(recv->comm_conn[0].src_dir == bid);
    TEST_CHECK(recv->comm_conn[0].tar_dir == 1 - bid);
    gkyl_multib_comm_conn_release(send);
    gkyl_multib_comm_conn_release(recv);
  }
  for (int bid = 0; bid < 2; ++bid) {
    gkyl_rect_decomp_release(decomp[bid]);
  }
}

TEST_LIST = {
  {"test_multib_comm_conn_endpoint_dirs_ho", test_multib_comm_conn_endpoint_dirs_ho},
  {"test_multib_comm_conn_flip_ho", test_multib_comm_conn_flip_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_multib_comm_conn_flip_dev", test_multib_comm_conn_flip_dev},
#endif
  {"test_multib_comm_conn_empty_ho", test_multib_comm_conn_empty_ho},
  {"test_multib_comm_conn_0_ho", test_multib_comm_conn_0_ho},
  {"test_multib_comm_conn_L_domain_send_c1_ho", test_multib_comm_conn_L_domain_send_c1_ho},
  {"test_multib_comm_conn_L_domain_send_c3_ho", test_multib_comm_conn_L_domain_send_c3_ho},
  {"test_multib_comm_conn_L_domain_recv_c1_ho", test_multib_comm_conn_L_domain_recv_c1_ho},
  {"test_multib_comm_conn_L_domain_recv_c3_ho", test_multib_comm_conn_L_domain_recv_c3_ho},
  {NULL, NULL}
};
