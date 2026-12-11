#pragma once

// Terms of the map of a DG grid at its Gauss-Legendre nodes (gkyl_dg_metric_records), in the
// components of the chart.

// At a volume node of a cell: jac_dual[a][i] = J e^a_i, the Jacobian J of the map times the dual
// vector e^a of direction a, and rjac, the reciprocal of the projection of J on the basis at the
// node. The fields Q_h of a state q densitized by J are the projection on the basis, by the
// quadrature of the nodes, of rjac q at the nodes, and the flux of q along direction a at a node
// is sum_i jac_dual[a][i] F^i(Q_h).
struct gkyl_dg_map_vol {
  double jac_dual[3][3];
  double rjac;
};

// At a surface node of the lower face of a cell: the reciprocals of the projection of the
// Jacobian of the map on the basis, traced to the node from the cell below the face (rjac[0]) and
// from the cell (rjac[1]), which scale the CFL rate of the face, and the area element of the face,
// which the lenr and shift of the frame of the node carry.
struct gkyl_dg_map_face {
  double rjac[2];
  double area;
};
