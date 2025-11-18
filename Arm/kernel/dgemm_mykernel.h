#ifndef DGEMM_MYKERNEL_H
#define DGEMM_MYKERNEL_H

#include "../dgemm/dgemm.h"

class DGEMM_mykernel : public DGEMM {
public:
    void compute(const Mat& A, const Mat& B, Mat& C) override;
    string name() override;
private:
    void my_dgemm(int m, int n, int k, const double *A, int lda, const double *B, int ldb, double *C, int ldc);
    void my_macro_kernel(int ib, int jb, int pb, const double *packA, const double *packB, double *C, int ldc);
    void my_dgemm_ukr_8x8(int kc, const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ c, int ldc);
    void my_dgemm_ukr_edge( int kc, int mr, int nr, const double* __restrict__ a, const double* __restrict__ b, double *c, int ldc);

    void pack_A(int m, int k, const double * A, int lda, double * packed_A);
    void pack_B(int k, int n, const double * B, int ldb, double * packed_B);
};

#endif // DGEMM_MYKERNEL_H
