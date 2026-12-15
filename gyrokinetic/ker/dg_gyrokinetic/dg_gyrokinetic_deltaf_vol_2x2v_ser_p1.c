#include <gkyl_dg_gyrokinetic_kernels.h> 
GKYL_CU_DH double dg_gyrokinetic_deltaf_vol_2x2v_ser_p1(const double *w, const double *dxv, const double *vmap, const double *vmapSq,
    const double q_, const double m_, const double *bmag, const double *phi,
    const double *dualcurlbhatoverB, const double *B3overB, const double *bioverJB,
    const double nonlin_fac, const double *f0, const double *fin, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]: cell-center.
  // dxv[NDIM]: cell length.
  // vmap: velocity space mapping.
  // vmapSq: velocity space mapping squared.
  // q_,m_: species charge and mass.
  // bmag: magnetic field amplitude.
  // phi: electrostatic potential .
  // nonlin_fac: =1 to include the nonlinear term, =0 for the linearized equation.
  // f0: Background distribution function.
  // fin: Perturbed distribution function.
  // out: output increment.

  double rdx2 = 2.0/dxv[0];
  double rdz2 = 2.0/dxv[1];
  double rdvpar2 = 2.0/dxv[2];
  double rdmu2 = 2.0/dxv[3];

  double rdvpar2Sq = rdvpar2*rdvpar2;
  double dvparSq = dxv[2]*dxv[2];

  const double *bioverJB_1 = &bioverJB[0]; 
  const double *bioverJB_2 = &bioverJB[4]; 
  const double *bioverJB_3 = &bioverJB[8]; 

  const double *dualcurlbhatoverB_1 = &dualcurlbhatoverB[0]; 
  const double *dualcurlbhatoverB_2 = &dualcurlbhatoverB[4]; 
  const double *dualcurlbhatoverB_3 = &dualcurlbhatoverB[8]; 

  double hamil0[10] = {0.}; 
  hamil0[0] = 1.4142135623730951*(vmapSq[0]*m_+bmag[0]*vmap[2]); 
  hamil0[1] = 1.4142135623730951*bmag[1]*vmap[2]; 
  hamil0[2] = 1.4142135623730951*bmag[2]*vmap[2]; 
  hamil0[3] = 1.4142135623730951*vmapSq[1]*m_; 
  hamil0[4] = 1.4142135623730951*bmag[0]*vmap[3]; 
  hamil0[5] = 1.4142135623730951*vmap[2]*bmag[3]; 
  hamil0[6] = 1.4142135623730951*bmag[1]*vmap[3]; 
  hamil0[7] = 1.4142135623730951*bmag[2]*vmap[3]; 
  hamil0[8] = 1.4142135623730951*bmag[3]*vmap[3]; 
  hamil0[9] = 1.4142135623730951*vmapSq[2]*m_; 

  double hamil1[4] = {0.}; 
  hamil1[0] = 2.0*phi[0]*q_; 
  hamil1[1] = 2.0*phi[1]*q_; 
  hamil1[2] = 2.0*phi[2]*q_; 
  hamil1[3] = 2.0*phi[3]*q_; 

  double vmap2 = vmap[1]*vmap[1]; 

  double hamil2[2] = {0.}; 
  hamil2[0] = hamil0[3]*hamil0[3]; 
  hamil2[1] = hamil0[9]*hamil0[9]; 

  double alpha0x[16] = {0.}; 
  alpha0x[0] = (rdx2*((1.25*dualcurlbhatoverB_1[0]*hamil2[1])/vmap2+(0.25*dualcurlbhatoverB_1[0]*hamil2[0])/vmap2))/(m_*q_)+((0.8660254037844386*bioverJB_2[1]*hamil0[5]+0.8660254037844386*bioverJB_2[0]*hamil0[2])*rdx2*rdz2)/q_; 
  alpha0x[1] = (rdx2*((1.25*dualcurlbhatoverB_1[1]*hamil2[1])/vmap2+(0.25*hamil2[0]*dualcurlbhatoverB_1[1])/vmap2))/(m_*q_)+((0.8660254037844386*bioverJB_2[0]*hamil0[5]+0.8660254037844386*bioverJB_2[1]*hamil0[2])*rdx2*rdz2)/q_; 
  alpha0x[2] = (rdx2*((1.25*hamil2[1]*dualcurlbhatoverB_1[2])/vmap2+(0.25*hamil2[0]*dualcurlbhatoverB_1[2])/vmap2))/(m_*q_)+((0.8660254037844386*bioverJB_2[3]*hamil0[5]+0.8660254037844386*bioverJB_2[2]*hamil0[2])*rdx2*rdz2)/q_; 
  alpha0x[3] = (1.118033988749895*dualcurlbhatoverB_1[0]*hamil0[3]*hamil0[9]*rdx2)/(m_*q_*vmap2); 
  alpha0x[4] = ((0.8660254037844386*bioverJB_2[1]*hamil0[8]+0.8660254037844386*bioverJB_2[0]*hamil0[7])*rdx2*rdz2)/q_; 
  alpha0x[5] = (rdx2*((1.25*hamil2[1]*dualcurlbhatoverB_1[3])/vmap2+(0.25*hamil2[0]*dualcurlbhatoverB_1[3])/vmap2))/(m_*q_)+((0.8660254037844386*bioverJB_2[2]*hamil0[5]+0.8660254037844386*hamil0[2]*bioverJB_2[3])*rdx2*rdz2)/q_; 
  alpha0x[6] = (1.118033988749895*dualcurlbhatoverB_1[1]*hamil0[3]*hamil0[9]*rdx2)/(m_*q_*vmap2); 
  alpha0x[7] = (1.118033988749895*dualcurlbhatoverB_1[2]*hamil0[3]*hamil0[9]*rdx2)/(m_*q_*vmap2); 
  alpha0x[8] = ((0.8660254037844386*bioverJB_2[0]*hamil0[8]+0.8660254037844386*bioverJB_2[1]*hamil0[7])*rdx2*rdz2)/q_; 
  alpha0x[9] = ((0.8660254037844386*bioverJB_2[3]*hamil0[8]+0.8660254037844386*bioverJB_2[2]*hamil0[7])*rdx2*rdz2)/q_; 
  alpha0x[10] = (1.118033988749895*dualcurlbhatoverB_1[3]*hamil0[3]*hamil0[9]*rdx2)/(m_*q_*vmap2); 
  alpha0x[11] = ((0.8660254037844386*bioverJB_2[2]*hamil0[8]+0.8660254037844386*bioverJB_2[3]*hamil0[7])*rdx2*rdz2)/q_; 
  alpha0x[12] = (1.118033988749895*dualcurlbhatoverB_1[0]*hamil2[1]*rdx2)/(m_*q_*vmap2); 
  alpha0x[13] = (1.1180339887498951*dualcurlbhatoverB_1[1]*hamil2[1]*rdx2)/(m_*q_*vmap2); 
  alpha0x[14] = (1.1180339887498951*hamil2[1]*dualcurlbhatoverB_1[2]*rdx2)/(m_*q_*vmap2); 
  alpha0x[15] = (1.118033988749895*hamil2[1]*dualcurlbhatoverB_1[3]*rdx2)/(m_*q_*vmap2); 

  double alpha1x[4] = {0.}; 
  alpha1x[0] = ((0.8660254037844386*bioverJB_2[1]*hamil1[3]+0.8660254037844386*bioverJB_2[0]*hamil1[2])*rdx2*rdz2)/q_; 
  alpha1x[1] = ((0.8660254037844386*bioverJB_2[0]*hamil1[3]+0.8660254037844386*bioverJB_2[1]*hamil1[2])*rdx2*rdz2)/q_; 
  alpha1x[2] = ((0.8660254037844386*bioverJB_2[3]*hamil1[3]+0.8660254037844386*bioverJB_2[2]*hamil1[2])*rdx2*rdz2)/q_; 
  alpha1x[3] = ((0.8660254037844386*bioverJB_2[2]*hamil1[3]+0.8660254037844386*hamil1[2]*bioverJB_2[3])*rdx2*rdz2)/q_; 

  double alphax[16] = {0.}; 
  alphax[0] = alpha1x[0]*nonlin_fac+alpha0x[0]; 
  alphax[1] = alpha1x[1]*nonlin_fac+alpha0x[1]; 
  alphax[2] = alpha1x[2]*nonlin_fac+alpha0x[2]; 
  alphax[3] = alpha0x[3]; 
  alphax[4] = alpha0x[4]; 
  alphax[5] = alpha1x[3]*nonlin_fac+alpha0x[5]; 
  alphax[6] = alpha0x[6]; 
  alphax[7] = alpha0x[7]; 
  alphax[8] = alpha0x[8]; 
  alphax[9] = alpha0x[9]; 
  alphax[10] = alpha0x[10]; 
  alphax[11] = alpha0x[11]; 
  alphax[12] = alpha0x[12]; 
  alphax[13] = alpha0x[13]; 
  alphax[14] = alpha0x[14]; 
  alphax[15] = alpha0x[15]; 


  out[1] += 0.4330127018922193*(alphax[15]*fin[20]+alphax[14]*fin[18]+alphax[13]*fin[17]+alphax[12]*fin[16]+alphax[11]*fin[12]+alphax[10]*fin[11]+alphax[9]*fin[9]+alphax[8]*fin[8]+alphax[7]*fin[7]+alphax[6]*fin[6]+alphax[5]*fin[5]+alpha1x[3]*f0[5]+alphax[4]*fin[4]+alphax[3]*fin[3]+alphax[2]*fin[2]+alpha1x[2]*f0[2]+alphax[1]*fin[1]+alpha1x[1]*f0[1]+alphax[0]*fin[0]+alpha1x[0]*f0[0]); 
  out[5] += 0.43301270189221935*(alphax[13]*fin[20]+alphax[12]*fin[18]+alphax[15]*fin[17]+alphax[14]*fin[16])+0.4330127018922193*(alphax[8]*fin[12]+alphax[6]*fin[11]+fin[8]*alphax[11]+fin[6]*alphax[10]+alphax[4]*fin[9]+fin[4]*alphax[9]+alphax[3]*fin[7]+fin[3]*alphax[7]+alphax[1]*fin[5]+alpha1x[1]*f0[5]+fin[1]*alphax[5]+f0[1]*alpha1x[3]+alphax[0]*fin[2]+alpha1x[0]*f0[2]+fin[0]*alphax[2]+f0[0]*alpha1x[2]); 
  out[6] += 0.38729833462074165*alphax[10]*fin[20]+0.3872983346207417*(alphax[7]*fin[18]+alphax[6]*fin[17])+0.38729833462074165*alphax[3]*fin[16]+0.4330127018922193*alphax[11]*fin[15]+0.38729833462074165*fin[11]*alphax[15]+0.4330127018922193*alphax[9]*fin[14]+0.3872983346207417*fin[7]*alphax[14]+0.4330127018922193*alphax[8]*fin[13]+0.3872983346207417*fin[6]*alphax[13]+0.38729833462074165*fin[3]*alphax[12]+0.4330127018922193*(alphax[5]*fin[11]+alpha1x[3]*f0[11]+alphax[4]*fin[10]+fin[5]*alphax[10]+alphax[2]*fin[7]+alpha1x[2]*f0[7]+fin[2]*alphax[7]+alphax[1]*fin[6]+alpha1x[1]*f0[6]+fin[1]*alphax[6]+alphax[0]*fin[3]+alpha1x[0]*f0[3]+fin[0]*alphax[3]); 
  out[8] += 0.43301270189221935*(alphax[15]*fin[23]+alphax[14]*fin[22]+alphax[13]*fin[21]+alphax[12]*fin[19])+0.4330127018922193*(alphax[10]*fin[15]+alphax[7]*fin[14]+alphax[6]*fin[13]+alphax[5]*fin[12]+alpha1x[3]*f0[12]+fin[5]*alphax[11]+alphax[3]*fin[10]+alphax[2]*fin[9]+alpha1x[2]*f0[9]+fin[2]*alphax[9]+alphax[1]*fin[8]+alpha1x[1]*f0[8]+fin[1]*alphax[8]+alphax[0]*fin[4]+alpha1x[0]*f0[4]+fin[0]*alphax[4]); 
  out[11] += 0.38729833462074165*alphax[6]*fin[20]+0.3872983346207417*(alphax[3]*fin[18]+alphax[10]*fin[17])+0.38729833462074165*alphax[7]*fin[16]+0.4330127018922193*alphax[8]*fin[15]+0.38729833462074165*fin[6]*alphax[15]+0.4330127018922193*alphax[4]*fin[14]+0.3872983346207417*fin[3]*alphax[14]+0.4330127018922193*alphax[11]*fin[13]+0.3872983346207417*fin[11]*alphax[13]+0.38729833462074165*fin[7]*alphax[12]+0.4330127018922193*(alphax[1]*fin[11]+alpha1x[1]*f0[11]+alphax[9]*fin[10]+fin[1]*alphax[10]+alphax[0]*fin[7]+alpha1x[0]*f0[7]+fin[0]*alphax[7]+alphax[5]*fin[6]+alpha1x[3]*f0[6]+fin[5]*alphax[6]+alphax[2]*fin[3]+alpha1x[2]*f0[3]+fin[2]*alphax[3]); 
  out[12] += 0.4330127018922193*(alphax[13]*fin[23]+alphax[12]*fin[22]+alphax[15]*fin[21]+alphax[14]*fin[19]+alphax[6]*fin[15]+alphax[3]*fin[14]+alphax[10]*fin[13]+alphax[1]*fin[12]+alpha1x[1]*f0[12]+fin[1]*alphax[11]+alphax[7]*fin[10]+alphax[0]*fin[9]+alpha1x[0]*f0[9]+fin[0]*alphax[9]+alphax[5]*fin[8]+alpha1x[3]*f0[8]+fin[5]*alphax[8]+alphax[2]*fin[4]+alpha1x[2]*f0[4]+fin[2]*alphax[4]); 
  out[13] += 0.3872983346207417*alphax[10]*fin[23]+0.38729833462074165*(alphax[7]*fin[22]+alphax[6]*fin[21])+0.3872983346207417*alphax[3]*fin[19]+0.38729833462074165*alphax[15]*fin[15]+0.4330127018922193*(alphax[5]*fin[15]+alpha1x[3]*f0[15])+0.3872983346207417*alphax[14]*fin[14]+0.4330127018922193*(alphax[2]*fin[14]+alpha1x[2]*f0[14])+0.3872983346207417*alphax[13]*fin[13]+0.4330127018922193*(alphax[1]*fin[13]+alpha1x[1]*f0[13]+alphax[10]*fin[12])+0.38729833462074165*fin[10]*alphax[12]+0.4330127018922193*(alphax[11]*fin[11]+alphax[0]*fin[10]+alpha1x[0]*f0[10]+alphax[7]*fin[9]+fin[7]*alphax[9]+alphax[6]*fin[8]+fin[6]*alphax[8]+alphax[3]*fin[4]+fin[3]*alphax[4]); 
  out[15] += 0.3872983346207417*alphax[6]*fin[23]+0.38729833462074165*(alphax[3]*fin[22]+alphax[10]*fin[21])+0.3872983346207417*(alphax[7]*fin[19]+alphax[13]*fin[15])+0.4330127018922193*(alphax[1]*fin[15]+alpha1x[1]*f0[15])+0.38729833462074165*(fin[13]*alphax[15]+alphax[12]*fin[14])+0.4330127018922193*(alphax[0]*fin[14]+alpha1x[0]*f0[14])+0.3872983346207417*fin[10]*alphax[14]+0.4330127018922193*(alphax[5]*fin[13]+alpha1x[3]*f0[13]+alphax[6]*fin[12]+alphax[8]*fin[11]+fin[6]*alphax[11]+alphax[2]*fin[10]+alpha1x[2]*f0[10]+fin[8]*alphax[10]+alphax[3]*fin[9]+fin[3]*alphax[9]+alphax[4]*fin[7]+fin[4]*alphax[7]); 
  out[17] += 0.4330127018922193*alphax[11]*fin[23]+0.43301270189221935*(alphax[9]*fin[22]+alphax[8]*fin[21])+0.27664166758624403*alphax[15]*fin[20]+0.43301270189221935*(alphax[5]*fin[20]+alpha1x[3]*f0[20])+0.4330127018922193*alphax[4]*fin[19]+0.27664166758624403*alphax[14]*fin[18]+0.4330127018922193*(alphax[2]*fin[18]+alpha1x[2]*f0[18])+0.27664166758624403*alphax[13]*fin[17]+0.4330127018922193*(alphax[1]*fin[17]+alpha1x[1]*f0[17])+0.27664166758624403*alphax[12]*fin[16]+0.43301270189221935*(alphax[0]*fin[16]+alpha1x[0]*f0[16]+fin[5]*alphax[15])+0.4330127018922193*(fin[2]*alphax[14]+fin[1]*alphax[13])+0.43301270189221935*fin[0]*alphax[12]+0.3872983346207417*(alphax[10]*fin[11]+alphax[7]*fin[7]+alphax[6]*fin[6]+alphax[3]*fin[3]); 
  out[20] += 0.43301270189221935*alphax[8]*fin[23]+0.4330127018922193*(alphax[4]*fin[22]+alphax[11]*fin[21])+0.27664166758624403*alphax[13]*fin[20]+0.4330127018922193*(alphax[1]*fin[20]+alpha1x[1]*f0[20])+0.43301270189221935*alphax[9]*fin[19]+0.27664166758624403*alphax[12]*fin[18]+0.43301270189221935*(alphax[0]*fin[18]+alpha1x[0]*f0[18])+0.27664166758624403*alphax[15]*fin[17]+0.43301270189221935*(alphax[5]*fin[17]+alpha1x[3]*f0[17])+0.27664166758624403*alphax[14]*fin[16]+0.4330127018922193*(alphax[2]*fin[16]+alpha1x[2]*f0[16]+fin[1]*alphax[15])+0.43301270189221935*(fin[0]*alphax[14]+fin[5]*alphax[13])+0.4330127018922193*fin[2]*alphax[12]+0.38729833462074165*(alphax[6]*fin[11]+fin[6]*alphax[10]+alphax[3]*fin[7]+fin[3]*alphax[7]); 
  out[21] += 0.27664166758624403*alphax[15]*fin[23]+0.43301270189221935*(alphax[5]*fin[23]+alpha1x[3]*f0[23])+0.27664166758624403*alphax[14]*fin[22]+0.4330127018922193*(alphax[2]*fin[22]+alpha1x[2]*f0[22])+0.27664166758624403*alphax[13]*fin[21]+0.4330127018922193*(alphax[1]*fin[21]+alpha1x[1]*f0[21]+alphax[11]*fin[20])+0.27664166758624403*alphax[12]*fin[19]+0.43301270189221935*(alphax[0]*fin[19]+alpha1x[0]*f0[19]+alphax[9]*fin[18]+alphax[8]*fin[17])+0.4330127018922193*alphax[4]*fin[16]+0.38729833462074165*alphax[10]*fin[15]+0.4330127018922193*fin[12]*alphax[15]+0.38729833462074165*alphax[7]*fin[14]+0.43301270189221935*fin[9]*alphax[14]+0.38729833462074165*alphax[6]*fin[13]+0.43301270189221935*fin[8]*alphax[13]+0.4330127018922193*fin[4]*alphax[12]+0.38729833462074165*alphax[3]*fin[10]; 
  out[23] += 0.27664166758624403*alphax[13]*fin[23]+0.4330127018922193*(alphax[1]*fin[23]+alpha1x[1]*f0[23])+0.27664166758624403*alphax[12]*fin[22]+0.43301270189221935*(alphax[0]*fin[22]+alpha1x[0]*f0[22])+0.27664166758624403*alphax[15]*fin[21]+0.43301270189221935*(alphax[5]*fin[21]+alpha1x[3]*f0[21]+alphax[8]*fin[20])+0.27664166758624403*alphax[14]*fin[19]+0.4330127018922193*(alphax[2]*fin[19]+alpha1x[2]*f0[19]+alphax[4]*fin[18]+alphax[11]*fin[17])+0.43301270189221935*alphax[9]*fin[16]+0.3872983346207417*alphax[6]*fin[15]+0.43301270189221935*fin[8]*alphax[15]+0.3872983346207417*alphax[3]*fin[14]+0.4330127018922193*fin[4]*alphax[14]+0.3872983346207417*alphax[10]*fin[13]+0.4330127018922193*fin[12]*alphax[13]+0.43301270189221935*fin[9]*alphax[12]+0.3872983346207417*alphax[7]*fin[10]; 

  double alpha0z[16] = {0.}; 
  alpha0z[0] = (rdz2*((1.25*dualcurlbhatoverB_3[0]*hamil2[1])/vmap2+(0.25*dualcurlbhatoverB_3[0]*hamil2[0])/vmap2))/(m_*q_)+(0.7071067811865475*B3overB[0]*vmap[1]*hamil0[3]*rdz2)/(m_*vmap2)+((-(0.8660254037844386*bioverJB_2[2]*hamil0[5])-0.8660254037844386*bioverJB_2[0]*hamil0[1])*rdx2*rdz2)/q_; 
  alpha0z[1] = (rdz2*((1.25*dualcurlbhatoverB_3[1]*hamil2[1])/vmap2+(0.25*hamil2[0]*dualcurlbhatoverB_3[1])/vmap2))/(m_*q_)+(0.7071067811865475*B3overB[1]*vmap[1]*hamil0[3]*rdz2)/(m_*vmap2)+((-(0.8660254037844386*bioverJB_2[3]*hamil0[5])-0.8660254037844386*bioverJB_2[1]*hamil0[1])*rdx2*rdz2)/q_; 
  alpha0z[2] = (rdz2*((1.25*hamil2[1]*dualcurlbhatoverB_3[2])/vmap2+(0.25*hamil2[0]*dualcurlbhatoverB_3[2])/vmap2))/(m_*q_)+(0.7071067811865475*vmap[1]*B3overB[2]*hamil0[3]*rdz2)/(m_*vmap2)+((-(0.8660254037844386*bioverJB_2[0]*hamil0[5])-0.8660254037844386*hamil0[1]*bioverJB_2[2])*rdx2*rdz2)/q_; 
  alpha0z[3] = (1.118033988749895*dualcurlbhatoverB_3[0]*hamil0[3]*hamil0[9]*rdz2)/(m_*q_*vmap2)+(1.5811388300841895*B3overB[0]*vmap[1]*hamil0[9]*rdz2)/(m_*vmap2); 
  alpha0z[4] = ((-(0.8660254037844386*bioverJB_2[2]*hamil0[8])-0.8660254037844386*bioverJB_2[0]*hamil0[6])*rdx2*rdz2)/q_; 
  alpha0z[5] = (rdz2*((1.25*hamil2[1]*dualcurlbhatoverB_3[3])/vmap2+(0.25*hamil2[0]*dualcurlbhatoverB_3[3])/vmap2))/(m_*q_)+(0.7071067811865475*vmap[1]*B3overB[3]*hamil0[3]*rdz2)/(m_*vmap2)+((-(0.8660254037844386*bioverJB_2[1]*hamil0[5])-0.8660254037844386*hamil0[1]*bioverJB_2[3])*rdx2*rdz2)/q_; 
  alpha0z[6] = (1.118033988749895*dualcurlbhatoverB_3[1]*hamil0[3]*hamil0[9]*rdz2)/(m_*q_*vmap2)+(1.5811388300841895*B3overB[1]*vmap[1]*hamil0[9]*rdz2)/(m_*vmap2); 
  alpha0z[7] = (1.118033988749895*dualcurlbhatoverB_3[2]*hamil0[3]*hamil0[9]*rdz2)/(m_*q_*vmap2)+(1.5811388300841895*vmap[1]*B3overB[2]*hamil0[9]*rdz2)/(m_*vmap2); 
  alpha0z[8] = ((-(0.8660254037844386*bioverJB_2[3]*hamil0[8])-0.8660254037844386*bioverJB_2[1]*hamil0[6])*rdx2*rdz2)/q_; 
  alpha0z[9] = ((-(0.8660254037844386*bioverJB_2[0]*hamil0[8])-0.8660254037844386*bioverJB_2[2]*hamil0[6])*rdx2*rdz2)/q_; 
  alpha0z[10] = (1.118033988749895*dualcurlbhatoverB_3[3]*hamil0[3]*hamil0[9]*rdz2)/(m_*q_*vmap2)+(1.5811388300841895*vmap[1]*B3overB[3]*hamil0[9]*rdz2)/(m_*vmap2); 
  alpha0z[11] = ((-(0.8660254037844386*bioverJB_2[1]*hamil0[8])-0.8660254037844386*bioverJB_2[3]*hamil0[6])*rdx2*rdz2)/q_; 
  alpha0z[12] = (1.118033988749895*dualcurlbhatoverB_3[0]*hamil2[1]*rdz2)/(m_*q_*vmap2); 
  alpha0z[13] = (1.1180339887498951*dualcurlbhatoverB_3[1]*hamil2[1]*rdz2)/(m_*q_*vmap2); 
  alpha0z[14] = (1.1180339887498951*hamil2[1]*dualcurlbhatoverB_3[2]*rdz2)/(m_*q_*vmap2); 
  alpha0z[15] = (1.118033988749895*hamil2[1]*dualcurlbhatoverB_3[3]*rdz2)/(m_*q_*vmap2); 

  double alpha1z[4] = {0.}; 
  alpha1z[0] = ((-(0.8660254037844386*bioverJB_2[2]*hamil1[3])-0.8660254037844386*bioverJB_2[0]*hamil1[1])*rdx2*rdz2)/q_; 
  alpha1z[1] = ((-(0.8660254037844386*bioverJB_2[3]*hamil1[3])-0.8660254037844386*bioverJB_2[1]*hamil1[1])*rdx2*rdz2)/q_; 
  alpha1z[2] = ((-(0.8660254037844386*bioverJB_2[0]*hamil1[3])-0.8660254037844386*hamil1[1]*bioverJB_2[2])*rdx2*rdz2)/q_; 
  alpha1z[3] = ((-(0.8660254037844386*bioverJB_2[1]*hamil1[3])-0.8660254037844386*hamil1[1]*bioverJB_2[3])*rdx2*rdz2)/q_; 

  double alphaz[16] = {0.}; 
  alphaz[0] = alpha1z[0]*nonlin_fac+alpha0z[0]; 
  alphaz[1] = alpha1z[1]*nonlin_fac+alpha0z[1]; 
  alphaz[2] = alpha1z[2]*nonlin_fac+alpha0z[2]; 
  alphaz[3] = alpha0z[3]; 
  alphaz[4] = alpha0z[4]; 
  alphaz[5] = alpha1z[3]*nonlin_fac+alpha0z[5]; 
  alphaz[6] = alpha0z[6]; 
  alphaz[7] = alpha0z[7]; 
  alphaz[8] = alpha0z[8]; 
  alphaz[9] = alpha0z[9]; 
  alphaz[10] = alpha0z[10]; 
  alphaz[11] = alpha0z[11]; 
  alphaz[12] = alpha0z[12]; 
  alphaz[13] = alpha0z[13]; 
  alphaz[14] = alpha0z[14]; 
  alphaz[15] = alpha0z[15]; 


  out[2] += 0.4330127018922193*(alphaz[15]*fin[20]+alphaz[14]*fin[18]+alphaz[13]*fin[17]+alphaz[12]*fin[16]+alphaz[11]*fin[12]+alphaz[10]*fin[11]+alphaz[9]*fin[9]+alphaz[8]*fin[8]+alphaz[7]*fin[7]+alphaz[6]*fin[6]+alphaz[5]*fin[5]+alpha1z[3]*f0[5]+alphaz[4]*fin[4]+alphaz[3]*fin[3]+alphaz[2]*fin[2]+alpha1z[2]*f0[2]+alphaz[1]*fin[1]+alpha1z[1]*f0[1]+alphaz[0]*fin[0]+alpha1z[0]*f0[0]); 
  out[5] += 0.43301270189221935*(alphaz[14]*fin[20]+alphaz[15]*fin[18]+alphaz[12]*fin[17]+alphaz[13]*fin[16])+0.4330127018922193*(alphaz[9]*fin[12]+alphaz[7]*fin[11]+fin[9]*alphaz[11]+fin[7]*alphaz[10]+alphaz[4]*fin[8]+fin[4]*alphaz[8]+alphaz[3]*fin[6]+fin[3]*alphaz[6]+alphaz[2]*fin[5]+alpha1z[2]*f0[5]+fin[2]*alphaz[5]+f0[2]*alpha1z[3]+alphaz[0]*fin[1]+alpha1z[0]*f0[1]+fin[0]*alphaz[1]+f0[0]*alpha1z[1]); 
  out[7] += 0.38729833462074165*alphaz[10]*fin[20]+0.3872983346207417*(alphaz[7]*fin[18]+alphaz[6]*fin[17])+0.38729833462074165*alphaz[3]*fin[16]+0.4330127018922193*alphaz[11]*fin[15]+0.38729833462074165*fin[11]*alphaz[15]+0.4330127018922193*alphaz[9]*fin[14]+0.3872983346207417*fin[7]*alphaz[14]+0.4330127018922193*alphaz[8]*fin[13]+0.3872983346207417*fin[6]*alphaz[13]+0.38729833462074165*fin[3]*alphaz[12]+0.4330127018922193*(alphaz[5]*fin[11]+alpha1z[3]*f0[11]+alphaz[4]*fin[10]+fin[5]*alphaz[10]+alphaz[2]*fin[7]+alpha1z[2]*f0[7]+fin[2]*alphaz[7]+alphaz[1]*fin[6]+alpha1z[1]*f0[6]+fin[1]*alphaz[6]+alphaz[0]*fin[3]+alpha1z[0]*f0[3]+fin[0]*alphaz[3]); 
  out[9] += 0.43301270189221935*(alphaz[15]*fin[23]+alphaz[14]*fin[22]+alphaz[13]*fin[21]+alphaz[12]*fin[19])+0.4330127018922193*(alphaz[10]*fin[15]+alphaz[7]*fin[14]+alphaz[6]*fin[13]+alphaz[5]*fin[12]+alpha1z[3]*f0[12]+fin[5]*alphaz[11]+alphaz[3]*fin[10]+alphaz[2]*fin[9]+alpha1z[2]*f0[9]+fin[2]*alphaz[9]+alphaz[1]*fin[8]+alpha1z[1]*f0[8]+fin[1]*alphaz[8]+alphaz[0]*fin[4]+alpha1z[0]*f0[4]+fin[0]*alphaz[4]); 
  out[11] += 0.38729833462074165*alphaz[7]*fin[20]+0.3872983346207417*(alphaz[10]*fin[18]+alphaz[3]*fin[17])+0.38729833462074165*alphaz[6]*fin[16]+0.4330127018922193*alphaz[9]*fin[15]+0.38729833462074165*fin[7]*alphaz[15]+0.4330127018922193*alphaz[11]*fin[14]+0.3872983346207417*fin[11]*alphaz[14]+0.4330127018922193*alphaz[4]*fin[13]+0.3872983346207417*fin[3]*alphaz[13]+0.38729833462074165*fin[6]*alphaz[12]+0.4330127018922193*(alphaz[2]*fin[11]+alpha1z[2]*f0[11]+alphaz[8]*fin[10]+fin[2]*alphaz[10]+alphaz[5]*fin[7]+alpha1z[3]*f0[7]+fin[5]*alphaz[7]+alphaz[0]*fin[6]+alpha1z[0]*f0[6]+fin[0]*alphaz[6]+alphaz[1]*fin[3]+alpha1z[1]*f0[3]+fin[1]*alphaz[3]); 
  out[12] += 0.4330127018922193*(alphaz[14]*fin[23]+alphaz[15]*fin[22]+alphaz[12]*fin[21]+alphaz[13]*fin[19]+alphaz[7]*fin[15]+alphaz[10]*fin[14]+alphaz[3]*fin[13]+alphaz[2]*fin[12]+alpha1z[2]*f0[12]+fin[2]*alphaz[11]+alphaz[6]*fin[10]+alphaz[5]*fin[9]+alpha1z[3]*f0[9]+fin[5]*alphaz[9]+alphaz[0]*fin[8]+alpha1z[0]*f0[8]+fin[0]*alphaz[8]+alphaz[1]*fin[4]+alpha1z[1]*f0[4]+fin[1]*alphaz[4]); 
  out[14] += 0.3872983346207417*alphaz[10]*fin[23]+0.38729833462074165*(alphaz[7]*fin[22]+alphaz[6]*fin[21])+0.3872983346207417*alphaz[3]*fin[19]+0.38729833462074165*alphaz[15]*fin[15]+0.4330127018922193*(alphaz[5]*fin[15]+alpha1z[3]*f0[15])+0.3872983346207417*alphaz[14]*fin[14]+0.4330127018922193*(alphaz[2]*fin[14]+alpha1z[2]*f0[14])+0.3872983346207417*alphaz[13]*fin[13]+0.4330127018922193*(alphaz[1]*fin[13]+alpha1z[1]*f0[13]+alphaz[10]*fin[12])+0.38729833462074165*fin[10]*alphaz[12]+0.4330127018922193*(alphaz[11]*fin[11]+alphaz[0]*fin[10]+alpha1z[0]*f0[10]+alphaz[7]*fin[9]+fin[7]*alphaz[9]+alphaz[6]*fin[8]+fin[6]*alphaz[8]+alphaz[3]*fin[4]+fin[3]*alphaz[4]); 
  out[15] += 0.3872983346207417*alphaz[7]*fin[23]+0.38729833462074165*(alphaz[10]*fin[22]+alphaz[3]*fin[21])+0.3872983346207417*(alphaz[6]*fin[19]+alphaz[14]*fin[15])+0.4330127018922193*(alphaz[2]*fin[15]+alpha1z[2]*f0[15])+0.38729833462074165*fin[14]*alphaz[15]+0.4330127018922193*(alphaz[5]*fin[14]+alpha1z[3]*f0[14])+0.38729833462074165*alphaz[12]*fin[13]+0.4330127018922193*(alphaz[0]*fin[13]+alpha1z[0]*f0[13])+0.3872983346207417*fin[10]*alphaz[13]+0.4330127018922193*(alphaz[7]*fin[12]+alphaz[9]*fin[11]+fin[7]*alphaz[11]+alphaz[1]*fin[10]+alpha1z[1]*f0[10]+fin[9]*alphaz[10]+alphaz[3]*fin[8]+fin[3]*alphaz[8]+alphaz[4]*fin[6]+fin[4]*alphaz[6]); 
  out[18] += 0.4330127018922193*alphaz[11]*fin[23]+0.43301270189221935*(alphaz[9]*fin[22]+alphaz[8]*fin[21])+0.27664166758624403*alphaz[15]*fin[20]+0.43301270189221935*(alphaz[5]*fin[20]+alpha1z[3]*f0[20])+0.4330127018922193*alphaz[4]*fin[19]+0.27664166758624403*alphaz[14]*fin[18]+0.4330127018922193*(alphaz[2]*fin[18]+alpha1z[2]*f0[18])+0.27664166758624403*alphaz[13]*fin[17]+0.4330127018922193*(alphaz[1]*fin[17]+alpha1z[1]*f0[17])+0.27664166758624403*alphaz[12]*fin[16]+0.43301270189221935*(alphaz[0]*fin[16]+alpha1z[0]*f0[16]+fin[5]*alphaz[15])+0.4330127018922193*(fin[2]*alphaz[14]+fin[1]*alphaz[13])+0.43301270189221935*fin[0]*alphaz[12]+0.3872983346207417*(alphaz[10]*fin[11]+alphaz[7]*fin[7]+alphaz[6]*fin[6]+alphaz[3]*fin[3]); 
  out[20] += 0.43301270189221935*alphaz[9]*fin[23]+0.4330127018922193*(alphaz[11]*fin[22]+alphaz[4]*fin[21])+0.27664166758624403*alphaz[14]*fin[20]+0.4330127018922193*(alphaz[2]*fin[20]+alpha1z[2]*f0[20])+0.43301270189221935*alphaz[8]*fin[19]+0.27664166758624403*alphaz[15]*fin[18]+0.43301270189221935*(alphaz[5]*fin[18]+alpha1z[3]*f0[18])+0.27664166758624403*alphaz[12]*fin[17]+0.43301270189221935*(alphaz[0]*fin[17]+alpha1z[0]*f0[17])+0.27664166758624403*alphaz[13]*fin[16]+0.4330127018922193*(alphaz[1]*fin[16]+alpha1z[1]*f0[16]+fin[2]*alphaz[15])+0.43301270189221935*(fin[5]*alphaz[14]+fin[0]*alphaz[13])+0.4330127018922193*fin[1]*alphaz[12]+0.38729833462074165*(alphaz[7]*fin[11]+fin[7]*alphaz[10]+alphaz[3]*fin[6]+fin[3]*alphaz[6]); 
  out[22] += 0.27664166758624403*alphaz[15]*fin[23]+0.43301270189221935*(alphaz[5]*fin[23]+alpha1z[3]*f0[23])+0.27664166758624403*alphaz[14]*fin[22]+0.4330127018922193*(alphaz[2]*fin[22]+alpha1z[2]*f0[22])+0.27664166758624403*alphaz[13]*fin[21]+0.4330127018922193*(alphaz[1]*fin[21]+alpha1z[1]*f0[21]+alphaz[11]*fin[20])+0.27664166758624403*alphaz[12]*fin[19]+0.43301270189221935*(alphaz[0]*fin[19]+alpha1z[0]*f0[19]+alphaz[9]*fin[18]+alphaz[8]*fin[17])+0.4330127018922193*alphaz[4]*fin[16]+0.38729833462074165*alphaz[10]*fin[15]+0.4330127018922193*fin[12]*alphaz[15]+0.38729833462074165*alphaz[7]*fin[14]+0.43301270189221935*fin[9]*alphaz[14]+0.38729833462074165*alphaz[6]*fin[13]+0.43301270189221935*fin[8]*alphaz[13]+0.4330127018922193*fin[4]*alphaz[12]+0.38729833462074165*alphaz[3]*fin[10]; 
  out[23] += 0.27664166758624403*alphaz[14]*fin[23]+0.4330127018922193*(alphaz[2]*fin[23]+alpha1z[2]*f0[23])+0.27664166758624403*alphaz[15]*fin[22]+0.43301270189221935*(alphaz[5]*fin[22]+alpha1z[3]*f0[22])+0.27664166758624403*alphaz[12]*fin[21]+0.43301270189221935*(alphaz[0]*fin[21]+alpha1z[0]*f0[21]+alphaz[9]*fin[20])+0.27664166758624403*alphaz[13]*fin[19]+0.4330127018922193*(alphaz[1]*fin[19]+alpha1z[1]*f0[19]+alphaz[11]*fin[18]+alphaz[4]*fin[17])+0.43301270189221935*alphaz[8]*fin[16]+0.3872983346207417*alphaz[7]*fin[15]+0.43301270189221935*fin[9]*alphaz[15]+0.3872983346207417*alphaz[10]*fin[14]+0.4330127018922193*fin[12]*alphaz[14]+0.3872983346207417*alphaz[3]*fin[13]+0.4330127018922193*fin[4]*alphaz[13]+0.43301270189221935*fin[8]*alphaz[12]+0.3872983346207417*alphaz[6]*fin[10]; 

  double alpha0vpar[16] = {0.}; 
  alpha0vpar[0] = (rdx2*(-((0.25*dualcurlbhatoverB_1[2]*hamil0[3]*hamil0[5])/vmap2)-(0.25*dualcurlbhatoverB_1[0]*hamil0[1]*hamil0[3])/vmap2)+rdz2*(-((0.25*dualcurlbhatoverB_3[1]*hamil0[3]*hamil0[5])/vmap2)-(0.25*dualcurlbhatoverB_3[0]*hamil0[2]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[1]*hamil0[5])/vmap2)-(0.7071067811865475*B3overB[0]*hamil0[2])/vmap2))/m_; 
  alpha0vpar[1] = (rdx2*(-((0.25*dualcurlbhatoverB_1[3]*hamil0[3]*hamil0[5])/vmap2)-(0.25*dualcurlbhatoverB_1[1]*hamil0[1]*hamil0[3])/vmap2)+rdz2*(-((0.25*dualcurlbhatoverB_3[0]*hamil0[3]*hamil0[5])/vmap2)-(0.25*dualcurlbhatoverB_3[1]*hamil0[2]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[0]*hamil0[5])/vmap2)-(0.7071067811865475*B3overB[1]*hamil0[2])/vmap2))/m_; 
  alpha0vpar[2] = (rdz2*(-((0.25*dualcurlbhatoverB_3[3]*hamil0[3]*hamil0[5])/vmap2)-(0.25*dualcurlbhatoverB_3[2]*hamil0[2]*hamil0[3])/vmap2)+rdx2*(-((0.25*dualcurlbhatoverB_1[0]*hamil0[3]*hamil0[5])/vmap2)-(0.25*hamil0[1]*dualcurlbhatoverB_1[2]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[3]*hamil0[5])/vmap2)-(0.7071067811865475*B3overB[2]*hamil0[2])/vmap2))/m_; 
  alpha0vpar[3] = (rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[2]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[0]*hamil0[1]*hamil0[9])/vmap2)+rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[1]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[0]*hamil0[2]*hamil0[9])/vmap2))/(m_*q_); 
  alpha0vpar[4] = (rdx2*(-((0.25*dualcurlbhatoverB_1[2]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_1[0]*hamil0[3]*hamil0[6])/vmap2)+rdz2*(-((0.25*dualcurlbhatoverB_3[1]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_3[0]*hamil0[3]*hamil0[7])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[1]*hamil0[8])/vmap2)-(0.7071067811865475*B3overB[0]*hamil0[7])/vmap2))/m_; 
  alpha0vpar[5] = (rdz2*(-((0.25*dualcurlbhatoverB_3[2]*hamil0[3]*hamil0[5])/vmap2)-(0.25*hamil0[2]*dualcurlbhatoverB_3[3]*hamil0[3])/vmap2)+rdx2*(-((0.25*dualcurlbhatoverB_1[1]*hamil0[3]*hamil0[5])/vmap2)-(0.25*hamil0[1]*dualcurlbhatoverB_1[3]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[2]*hamil0[5])/vmap2)-(0.7071067811865475*hamil0[2]*B3overB[3])/vmap2))/m_; 
  alpha0vpar[6] = (rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[3]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[1]*hamil0[1]*hamil0[9])/vmap2)+rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[0]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[1]*hamil0[2]*hamil0[9])/vmap2))/(m_*q_); 
  alpha0vpar[7] = (rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[3]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[2]*hamil0[2]*hamil0[9])/vmap2)+rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[0]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*hamil0[1]*dualcurlbhatoverB_1[2]*hamil0[9])/vmap2))/(m_*q_); 
  alpha0vpar[8] = (rdx2*(-((0.25*dualcurlbhatoverB_1[3]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_1[1]*hamil0[3]*hamil0[6])/vmap2)+rdz2*(-((0.25*dualcurlbhatoverB_3[0]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_3[1]*hamil0[3]*hamil0[7])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[0]*hamil0[8])/vmap2)-(0.7071067811865475*B3overB[1]*hamil0[7])/vmap2))/m_; 
  alpha0vpar[9] = (rdz2*(-((0.25*dualcurlbhatoverB_3[3]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_3[2]*hamil0[3]*hamil0[7])/vmap2)+rdx2*(-((0.25*dualcurlbhatoverB_1[0]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_1[2]*hamil0[3]*hamil0[6])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[3]*hamil0[8])/vmap2)-(0.7071067811865475*B3overB[2]*hamil0[7])/vmap2))/m_; 
  alpha0vpar[10] = (rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[2]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[0]*hamil0[6]*hamil0[9])/vmap2)+rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[1]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[0]*hamil0[7]*hamil0[9])/vmap2))/(m_*q_); 
  alpha0vpar[11] = (rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[2]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*hamil0[2]*dualcurlbhatoverB_3[3]*hamil0[9])/vmap2)+rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[1]*hamil0[5]*hamil0[9])/vmap2)-(0.5590169943749475*hamil0[1]*dualcurlbhatoverB_1[3]*hamil0[9])/vmap2))/(m_*q_); 
  alpha0vpar[12] = (rdz2*(-((0.25*dualcurlbhatoverB_3[2]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_3[3]*hamil0[3]*hamil0[7])/vmap2)+rdx2*(-((0.25*dualcurlbhatoverB_1[1]*hamil0[3]*hamil0[8])/vmap2)-(0.25*dualcurlbhatoverB_1[3]*hamil0[3]*hamil0[6])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[2]*hamil0[8])/vmap2)-(0.7071067811865475*B3overB[3]*hamil0[7])/vmap2))/m_; 
  alpha0vpar[13] = (rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[3]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[1]*hamil0[6]*hamil0[9])/vmap2)+rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[0]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[1]*hamil0[7]*hamil0[9])/vmap2))/(m_*q_); 
  alpha0vpar[14] = (rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[3]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[2]*hamil0[7]*hamil0[9])/vmap2)+rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[0]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[2]*hamil0[6]*hamil0[9])/vmap2))/(m_*q_); 
  alpha0vpar[15] = (rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[2]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[3]*hamil0[7]*hamil0[9])/vmap2)+rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[1]*hamil0[8]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[3]*hamil0[6]*hamil0[9])/vmap2))/(m_*q_); 

  double alpha1vpar[8] = {0.}; 
  alpha1vpar[0] = (rdx2*(-((0.25*dualcurlbhatoverB_1[2]*hamil0[3]*hamil1[3])/vmap2)-(0.25*dualcurlbhatoverB_1[0]*hamil1[1]*hamil0[3])/vmap2)+rdz2*(-((0.25*dualcurlbhatoverB_3[1]*hamil0[3]*hamil1[3])/vmap2)-(0.25*dualcurlbhatoverB_3[0]*hamil1[2]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[1]*hamil1[3])/vmap2)-(0.7071067811865475*B3overB[0]*hamil1[2])/vmap2))/m_; 
  alpha1vpar[1] = (rdx2*(-((0.25*dualcurlbhatoverB_1[3]*hamil0[3]*hamil1[3])/vmap2)-(0.25*dualcurlbhatoverB_1[1]*hamil1[1]*hamil0[3])/vmap2)+rdz2*(-((0.25*dualcurlbhatoverB_3[0]*hamil0[3]*hamil1[3])/vmap2)-(0.25*dualcurlbhatoverB_3[1]*hamil1[2]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[0]*hamil1[3])/vmap2)-(0.7071067811865475*B3overB[1]*hamil1[2])/vmap2))/m_; 
  alpha1vpar[2] = (rdz2*(-((0.25*dualcurlbhatoverB_3[3]*hamil0[3]*hamil1[3])/vmap2)-(0.25*dualcurlbhatoverB_3[2]*hamil1[2]*hamil0[3])/vmap2)+rdx2*(-((0.25*dualcurlbhatoverB_1[0]*hamil0[3]*hamil1[3])/vmap2)-(0.25*hamil1[1]*dualcurlbhatoverB_1[2]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[3]*hamil1[3])/vmap2)-(0.7071067811865475*B3overB[2]*hamil1[2])/vmap2))/m_; 
  alpha1vpar[3] = (rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[2]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[0]*hamil1[1]*hamil0[9])/vmap2)+rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[1]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[0]*hamil1[2]*hamil0[9])/vmap2))/(m_*q_); 
  alpha1vpar[4] = (rdz2*(-((0.25*dualcurlbhatoverB_3[2]*hamil0[3]*hamil1[3])/vmap2)-(0.25*hamil1[2]*dualcurlbhatoverB_3[3]*hamil0[3])/vmap2)+rdx2*(-((0.25*dualcurlbhatoverB_1[1]*hamil0[3]*hamil1[3])/vmap2)-(0.25*hamil1[1]*dualcurlbhatoverB_1[3]*hamil0[3])/vmap2))/(m_*q_)+(vmap[1]*rdz2*(-((0.7071067811865475*B3overB[2]*hamil1[3])/vmap2)-(0.7071067811865475*hamil1[2]*B3overB[3])/vmap2))/m_; 
  alpha1vpar[5] = (rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[3]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_1[1]*hamil1[1]*hamil0[9])/vmap2)+rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[0]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[1]*hamil1[2]*hamil0[9])/vmap2))/(m_*q_); 
  alpha1vpar[6] = (rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[3]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*dualcurlbhatoverB_3[2]*hamil1[2]*hamil0[9])/vmap2)+rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[0]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*hamil1[1]*dualcurlbhatoverB_1[2]*hamil0[9])/vmap2))/(m_*q_); 
  alpha1vpar[7] = (rdz2*(-((0.5590169943749475*dualcurlbhatoverB_3[2]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*hamil1[2]*dualcurlbhatoverB_3[3]*hamil0[9])/vmap2)+rdx2*(-((0.5590169943749475*dualcurlbhatoverB_1[1]*hamil1[3]*hamil0[9])/vmap2)-(0.5590169943749475*hamil1[1]*dualcurlbhatoverB_1[3]*hamil0[9])/vmap2))/(m_*q_); 

  double alphavpar[16] = {0.}; 
  alphavpar[0] = alpha1vpar[0]*nonlin_fac+alpha0vpar[0]; 
  alphavpar[1] = alpha1vpar[1]*nonlin_fac+alpha0vpar[1]; 
  alphavpar[2] = alpha1vpar[2]*nonlin_fac+alpha0vpar[2]; 
  alphavpar[3] = alpha1vpar[3]*nonlin_fac+alpha0vpar[3]; 
  alphavpar[4] = alpha0vpar[4]; 
  alphavpar[5] = alpha1vpar[4]*nonlin_fac+alpha0vpar[5]; 
  alphavpar[6] = alpha1vpar[5]*nonlin_fac+alpha0vpar[6]; 
  alphavpar[7] = alpha1vpar[6]*nonlin_fac+alpha0vpar[7]; 
  alphavpar[8] = alpha0vpar[8]; 
  alphavpar[9] = alpha0vpar[9]; 
  alphavpar[10] = alpha0vpar[10]; 
  alphavpar[11] = alpha1vpar[7]*nonlin_fac+alpha0vpar[11]; 
  alphavpar[12] = alpha0vpar[12]; 
  alphavpar[13] = alpha0vpar[13]; 
  alphavpar[14] = alpha0vpar[14]; 
  alphavpar[15] = alpha0vpar[15]; 


  out[3] += 0.4330127018922193*(alphavpar[15]*fin[15]+alphavpar[14]*fin[14]+alphavpar[13]*fin[13]+alphavpar[12]*fin[12]+alphavpar[11]*fin[11]+alpha1vpar[7]*f0[11]+alphavpar[10]*fin[10]+alphavpar[9]*fin[9]+alphavpar[8]*fin[8]+alphavpar[7]*fin[7]+alpha1vpar[6]*f0[7]+alphavpar[6]*fin[6]+alpha1vpar[5]*f0[6]+alphavpar[5]*fin[5]+alpha1vpar[4]*f0[5]+alphavpar[4]*fin[4]+alphavpar[3]*fin[3]+alpha1vpar[3]*f0[3]+alphavpar[2]*fin[2]+alpha1vpar[2]*f0[2]+alphavpar[1]*fin[1]+alpha1vpar[1]*f0[1]+alphavpar[0]*fin[0]+alpha1vpar[0]*f0[0]); 
  out[6] += 0.4330127018922193*(alphavpar[14]*fin[15]+fin[14]*alphavpar[15]+alphavpar[10]*fin[13]+fin[10]*alphavpar[13]+alphavpar[9]*fin[12]+fin[9]*alphavpar[12]+alphavpar[7]*fin[11]+alpha1vpar[6]*f0[11]+fin[7]*alphavpar[11]+alphavpar[4]*fin[8]+fin[4]*alphavpar[8]+alpha1vpar[7]*f0[7]+alphavpar[3]*fin[6]+alpha1vpar[3]*f0[6]+fin[3]*alphavpar[6]+alphavpar[2]*fin[5]+alpha1vpar[2]*f0[5]+fin[2]*alphavpar[5]+f0[3]*alpha1vpar[5]+f0[2]*alpha1vpar[4]+alphavpar[0]*fin[1]+alpha1vpar[0]*f0[1]+fin[0]*alphavpar[1]+f0[0]*alpha1vpar[1]); 
  out[7] += 0.4330127018922193*(alphavpar[13]*fin[15]+fin[13]*alphavpar[15]+alphavpar[10]*fin[14]+fin[10]*alphavpar[14]+alphavpar[8]*fin[12]+fin[8]*alphavpar[12]+alphavpar[6]*fin[11]+alpha1vpar[5]*f0[11]+fin[6]*alphavpar[11]+alphavpar[4]*fin[9]+fin[4]*alphavpar[9]+alphavpar[3]*fin[7]+alpha1vpar[3]*f0[7]+fin[3]*alphavpar[7]+f0[6]*alpha1vpar[7]+f0[3]*alpha1vpar[6]+alphavpar[1]*fin[5]+alpha1vpar[1]*f0[5]+fin[1]*alphavpar[5]+f0[1]*alpha1vpar[4]+alphavpar[0]*fin[2]+alpha1vpar[0]*f0[2]+fin[0]*alphavpar[2]+f0[0]*alpha1vpar[2]); 
  out[10] += 0.4330127018922193*(alphavpar[11]*fin[15]+alpha1vpar[7]*f0[15]+fin[11]*alphavpar[15]+alphavpar[7]*fin[14]+alpha1vpar[6]*f0[14]+fin[7]*alphavpar[14]+alphavpar[6]*fin[13]+alpha1vpar[5]*f0[13]+fin[6]*alphavpar[13]+alphavpar[5]*fin[12]+alpha1vpar[4]*f0[12]+fin[5]*alphavpar[12]+alphavpar[3]*fin[10]+alpha1vpar[3]*f0[10]+fin[3]*alphavpar[10]+alphavpar[2]*fin[9]+alpha1vpar[2]*f0[9]+fin[2]*alphavpar[9]+alphavpar[1]*fin[8]+alpha1vpar[1]*f0[8]+fin[1]*alphavpar[8]+alphavpar[0]*fin[4]+alpha1vpar[0]*f0[4]+fin[0]*alphavpar[4]); 
  out[11] += 0.4330127018922193*(alphavpar[10]*fin[15]+fin[10]*alphavpar[15]+alphavpar[13]*fin[14]+fin[13]*alphavpar[14]+alphavpar[4]*fin[12]+fin[4]*alphavpar[12]+alphavpar[3]*fin[11]+alpha1vpar[3]*f0[11]+fin[3]*alphavpar[11]+alphavpar[8]*fin[9]+fin[8]*alphavpar[9]+alphavpar[6]*fin[7]+alpha1vpar[5]*f0[7]+fin[6]*alphavpar[7]+f0[3]*alpha1vpar[7]+alpha1vpar[6]*f0[6]+alphavpar[0]*fin[5]+alpha1vpar[0]*f0[5]+fin[0]*alphavpar[5]+f0[0]*alpha1vpar[4]+alphavpar[1]*fin[2]+alpha1vpar[1]*f0[2]+fin[1]*alphavpar[2]+f0[1]*alpha1vpar[2]); 
  out[13] += 0.4330127018922193*(alphavpar[7]*fin[15]+alpha1vpar[6]*f0[15]+fin[7]*alphavpar[15]+alphavpar[11]*fin[14]+alpha1vpar[7]*f0[14]+fin[11]*alphavpar[14]+alphavpar[3]*fin[13]+alpha1vpar[3]*f0[13]+fin[3]*alphavpar[13]+alphavpar[2]*fin[12]+alpha1vpar[2]*f0[12]+fin[2]*alphavpar[12]+alphavpar[6]*fin[10]+alpha1vpar[5]*f0[10]+fin[6]*alphavpar[10]+alphavpar[5]*fin[9]+alpha1vpar[4]*f0[9]+fin[5]*alphavpar[9]+alphavpar[0]*fin[8]+alpha1vpar[0]*f0[8]+fin[0]*alphavpar[8]+alphavpar[1]*fin[4]+alpha1vpar[1]*f0[4]+fin[1]*alphavpar[4]); 
  out[14] += 0.4330127018922193*(alphavpar[6]*fin[15]+alpha1vpar[5]*f0[15]+fin[6]*alphavpar[15]+alphavpar[3]*fin[14]+alpha1vpar[3]*f0[14]+fin[3]*alphavpar[14]+alphavpar[11]*fin[13]+alpha1vpar[7]*f0[13]+fin[11]*alphavpar[13]+alphavpar[1]*fin[12]+alpha1vpar[1]*f0[12]+fin[1]*alphavpar[12]+alphavpar[7]*fin[10]+alpha1vpar[6]*f0[10]+fin[7]*alphavpar[10]+alphavpar[0]*fin[9]+alpha1vpar[0]*f0[9]+fin[0]*alphavpar[9]+alphavpar[5]*fin[8]+alpha1vpar[4]*f0[8]+fin[5]*alphavpar[8]+alphavpar[2]*fin[4]+alpha1vpar[2]*f0[4]+fin[2]*alphavpar[4]); 
  out[15] += 0.4330127018922193*(alphavpar[3]*fin[15]+alpha1vpar[3]*f0[15]+fin[3]*alphavpar[15]+alphavpar[6]*fin[14]+alpha1vpar[5]*f0[14]+fin[6]*alphavpar[14]+alphavpar[7]*fin[13]+alpha1vpar[6]*f0[13]+fin[7]*alphavpar[13]+alphavpar[0]*fin[12]+alpha1vpar[0]*f0[12]+fin[0]*alphavpar[12]+alphavpar[10]*fin[11]+fin[10]*alphavpar[11]+alpha1vpar[7]*f0[10]+alphavpar[1]*fin[9]+alpha1vpar[1]*f0[9]+fin[1]*alphavpar[9]+alphavpar[2]*fin[8]+alpha1vpar[2]*f0[8]+fin[2]*alphavpar[8]+alphavpar[4]*fin[5]+fin[4]*alphavpar[5]+alpha1vpar[4]*f0[4]); 
  out[16] += 0.8660254037844387*alphavpar[15]*fin[23]+0.8660254037844386*(alphavpar[14]*fin[22]+alphavpar[13]*fin[21]+alphavpar[11]*fin[20]+alpha1vpar[7]*f0[20])+0.8660254037844387*(alphavpar[10]*fin[19]+alphavpar[7]*fin[18]+alpha1vpar[6]*f0[18]+alphavpar[6]*fin[17]+alpha1vpar[5]*f0[17])+0.8660254037844386*(alphavpar[3]*fin[16]+alpha1vpar[3]*f0[16])+0.9682458365518543*(alphavpar[12]*fin[15]+fin[12]*alphavpar[15]+alphavpar[9]*fin[14]+fin[9]*alphavpar[14]+alphavpar[8]*fin[13]+fin[8]*alphavpar[13]+alphavpar[5]*fin[11]+alpha1vpar[4]*f0[11]+fin[5]*alphavpar[11]+alphavpar[4]*fin[10]+fin[4]*alphavpar[10]+alphavpar[2]*fin[7]+alpha1vpar[2]*f0[7]+fin[2]*alphavpar[7]+f0[5]*alpha1vpar[7]+alphavpar[1]*fin[6]+alpha1vpar[1]*f0[6]+fin[1]*alphavpar[6]+f0[2]*alpha1vpar[6]+f0[1]*alpha1vpar[5]+alphavpar[0]*fin[3]+alpha1vpar[0]*f0[3]+fin[0]*alphavpar[3]+f0[0]*alpha1vpar[3]); 
  out[17] += 0.8660254037844386*alphavpar[14]*fin[23]+0.8660254037844387*(alphavpar[15]*fin[22]+alphavpar[10]*fin[21]+alphavpar[7]*fin[20]+alpha1vpar[6]*f0[20])+0.8660254037844386*(alphavpar[13]*fin[19]+alphavpar[11]*fin[18]+alpha1vpar[7]*f0[18]+alphavpar[3]*fin[17]+alpha1vpar[3]*f0[17])+0.8660254037844387*(alphavpar[6]*fin[16]+alpha1vpar[5]*f0[16])+0.9682458365518543*(alphavpar[9]*fin[15]+fin[9]*alphavpar[15]+alphavpar[12]*fin[14]+fin[12]*alphavpar[14]+alphavpar[4]*fin[13]+fin[4]*alphavpar[13]+alphavpar[2]*fin[11]+alpha1vpar[2]*f0[11]+fin[2]*alphavpar[11]+alphavpar[8]*fin[10]+fin[8]*alphavpar[10]+alphavpar[5]*fin[7]+alpha1vpar[4]*f0[7]+fin[5]*alphavpar[7]+f0[2]*alpha1vpar[7]+alphavpar[0]*fin[6]+alpha1vpar[0]*f0[6]+fin[0]*alphavpar[6]+f0[5]*alpha1vpar[6]+f0[0]*alpha1vpar[5]+alphavpar[1]*fin[3]+alpha1vpar[1]*f0[3]+fin[1]*alphavpar[3]+f0[1]*alpha1vpar[3]); 
  out[18] += 0.8660254037844386*alphavpar[13]*fin[23]+0.8660254037844387*(alphavpar[10]*fin[22]+alphavpar[15]*fin[21]+alphavpar[6]*fin[20]+alpha1vpar[5]*f0[20])+0.8660254037844386*(alphavpar[14]*fin[19]+alphavpar[3]*fin[18]+alpha1vpar[3]*f0[18]+alphavpar[11]*fin[17]+alpha1vpar[7]*f0[17])+0.8660254037844387*(alphavpar[7]*fin[16]+alpha1vpar[6]*f0[16])+0.9682458365518543*(alphavpar[8]*fin[15]+fin[8]*alphavpar[15]+alphavpar[4]*fin[14]+fin[4]*alphavpar[14]+alphavpar[12]*fin[13]+fin[12]*alphavpar[13]+alphavpar[1]*fin[11]+alpha1vpar[1]*f0[11]+fin[1]*alphavpar[11]+alphavpar[9]*fin[10]+fin[9]*alphavpar[10]+alphavpar[0]*fin[7]+alpha1vpar[0]*f0[7]+fin[0]*alphavpar[7]+f0[1]*alpha1vpar[7]+alphavpar[5]*fin[6]+alpha1vpar[4]*f0[6]+fin[5]*alphavpar[6]+f0[0]*alpha1vpar[6]+alpha1vpar[5]*f0[5]+alphavpar[2]*fin[3]+alpha1vpar[2]*f0[3]+fin[2]*alphavpar[3]+f0[2]*alpha1vpar[3]); 
  out[19] += 0.8660254037844386*(alphavpar[11]*fin[23]+alpha1vpar[7]*f0[23])+0.8660254037844387*(alphavpar[7]*fin[22]+alpha1vpar[6]*f0[22]+alphavpar[6]*fin[21]+alpha1vpar[5]*f0[21]+alphavpar[15]*fin[20])+0.8660254037844386*(alphavpar[3]*fin[19]+alpha1vpar[3]*f0[19]+alphavpar[14]*fin[18]+alphavpar[13]*fin[17])+0.8660254037844387*alphavpar[10]*fin[16]+0.9682458365518543*(alphavpar[5]*fin[15]+alpha1vpar[4]*f0[15]+fin[5]*alphavpar[15]+alphavpar[2]*fin[14]+alpha1vpar[2]*f0[14]+fin[2]*alphavpar[14]+alphavpar[1]*fin[13]+alpha1vpar[1]*f0[13]+fin[1]*alphavpar[13]+alphavpar[11]*fin[12]+alpha1vpar[7]*f0[12]+fin[11]*alphavpar[12]+alphavpar[0]*fin[10]+alpha1vpar[0]*f0[10]+fin[0]*alphavpar[10]+alphavpar[7]*fin[9]+alpha1vpar[6]*f0[9]+fin[7]*alphavpar[9]+alphavpar[6]*fin[8]+alpha1vpar[5]*f0[8]+fin[6]*alphavpar[8]+alphavpar[3]*fin[4]+alpha1vpar[3]*f0[4]+fin[3]*alphavpar[4]); 
  out[20] += 0.8660254037844387*alphavpar[10]*fin[23]+0.8660254037844386*(alphavpar[13]*fin[22]+alphavpar[14]*fin[21]+alphavpar[3]*fin[20]+alpha1vpar[3]*f0[20])+0.8660254037844387*(alphavpar[15]*fin[19]+alphavpar[6]*fin[18]+alpha1vpar[5]*f0[18]+alphavpar[7]*fin[17]+alpha1vpar[6]*f0[17])+0.8660254037844386*(alphavpar[11]*fin[16]+alpha1vpar[7]*f0[16])+0.9682458365518543*(alphavpar[4]*fin[15]+fin[4]*alphavpar[15]+alphavpar[8]*fin[14]+fin[8]*alphavpar[14]+alphavpar[9]*fin[13]+fin[9]*alphavpar[13]+alphavpar[10]*fin[12]+fin[10]*alphavpar[12]+alphavpar[0]*fin[11]+alpha1vpar[0]*f0[11]+fin[0]*alphavpar[11]+alphavpar[1]*fin[7]+alpha1vpar[1]*f0[7]+fin[1]*alphavpar[7]+f0[0]*alpha1vpar[7]+alphavpar[2]*fin[6]+alpha1vpar[2]*f0[6]+fin[2]*alphavpar[6]+f0[1]*alpha1vpar[6]+alphavpar[3]*fin[5]+alpha1vpar[3]*f0[5]+fin[3]*alphavpar[5]+f0[2]*alpha1vpar[5]+f0[3]*alpha1vpar[4]); 
  out[21] += 0.8660254037844387*(alphavpar[7]*fin[23]+alpha1vpar[6]*f0[23])+0.8660254037844386*(alphavpar[11]*fin[22]+alpha1vpar[7]*f0[22]+alphavpar[3]*fin[21]+alpha1vpar[3]*f0[21]+alphavpar[14]*fin[20])+0.8660254037844387*(alphavpar[6]*fin[19]+alpha1vpar[5]*f0[19]+alphavpar[15]*fin[18]+alphavpar[10]*fin[17])+0.8660254037844386*alphavpar[13]*fin[16]+0.9682458365518543*(alphavpar[2]*fin[15]+alpha1vpar[2]*f0[15]+fin[2]*alphavpar[15]+alphavpar[5]*fin[14]+alpha1vpar[4]*f0[14]+fin[5]*alphavpar[14]+alphavpar[0]*fin[13]+alpha1vpar[0]*f0[13]+fin[0]*alphavpar[13]+alphavpar[7]*fin[12]+alpha1vpar[6]*f0[12]+fin[7]*alphavpar[12]+alphavpar[9]*fin[11]+fin[9]*alphavpar[11]+alphavpar[1]*fin[10]+alpha1vpar[1]*f0[10]+fin[1]*alphavpar[10]+alpha1vpar[7]*f0[9]+alphavpar[3]*fin[8]+alpha1vpar[3]*f0[8]+fin[3]*alphavpar[8]+alphavpar[4]*fin[6]+fin[4]*alphavpar[6]+f0[4]*alpha1vpar[5]); 
  out[22] += 0.8660254037844387*(alphavpar[6]*fin[23]+alpha1vpar[5]*f0[23])+0.8660254037844386*(alphavpar[3]*fin[22]+alpha1vpar[3]*f0[22]+alphavpar[11]*fin[21]+alpha1vpar[7]*f0[21]+alphavpar[13]*fin[20])+0.8660254037844387*(alphavpar[7]*fin[19]+alpha1vpar[6]*f0[19]+alphavpar[10]*fin[18]+alphavpar[15]*fin[17])+0.8660254037844386*alphavpar[14]*fin[16]+0.9682458365518543*(alphavpar[1]*fin[15]+alpha1vpar[1]*f0[15]+fin[1]*alphavpar[15]+alphavpar[0]*fin[14]+alpha1vpar[0]*f0[14]+fin[0]*alphavpar[14]+alphavpar[5]*fin[13]+alpha1vpar[4]*f0[13]+fin[5]*alphavpar[13]+alphavpar[6]*fin[12]+alpha1vpar[5]*f0[12]+fin[6]*alphavpar[12]+alphavpar[8]*fin[11]+fin[8]*alphavpar[11]+alphavpar[2]*fin[10]+alpha1vpar[2]*f0[10]+fin[2]*alphavpar[10]+alphavpar[3]*fin[9]+alpha1vpar[3]*f0[9]+fin[3]*alphavpar[9]+alpha1vpar[7]*f0[8]+alphavpar[4]*fin[7]+fin[4]*alphavpar[7]+f0[4]*alpha1vpar[6]); 
  out[23] += 0.8660254037844386*(alphavpar[3]*fin[23]+alpha1vpar[3]*f0[23])+0.8660254037844387*(alphavpar[6]*fin[22]+alpha1vpar[5]*f0[22]+alphavpar[7]*fin[21]+alpha1vpar[6]*f0[21]+alphavpar[10]*fin[20])+0.8660254037844386*(alphavpar[11]*fin[19]+alpha1vpar[7]*f0[19]+alphavpar[13]*fin[18]+alphavpar[14]*fin[17])+0.8660254037844387*alphavpar[15]*fin[16]+0.9682458365518543*(alphavpar[0]*fin[15]+alpha1vpar[0]*f0[15]+fin[0]*alphavpar[15]+alphavpar[1]*fin[14]+alpha1vpar[1]*f0[14]+fin[1]*alphavpar[14]+alphavpar[2]*fin[13]+alpha1vpar[2]*f0[13]+fin[2]*alphavpar[13]+alphavpar[3]*fin[12]+alpha1vpar[3]*f0[12]+fin[3]*alphavpar[12]+alphavpar[4]*fin[11]+fin[4]*alphavpar[11]+alphavpar[5]*fin[10]+alpha1vpar[4]*f0[10]+fin[5]*alphavpar[10]+alphavpar[6]*fin[9]+alpha1vpar[5]*f0[9]+fin[6]*alphavpar[9]+alphavpar[7]*fin[8]+alpha1vpar[6]*f0[8]+fin[7]*alphavpar[8]+f0[4]*alpha1vpar[7]); 

  return 0.; 
} 
