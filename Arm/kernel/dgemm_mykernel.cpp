#include "dgemm_mykernel.h"
#include "parameters.h"

#include <iostream>

#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif /* __ARM_FEATURE_SVE */ 

#include <stdexcept>

using namespace std;

void DGEMM_mykernel::compute(const Mat& A, const Mat& B, Mat& C) {
    int m = A.rows();
    int k = A.cols();
    int n = B.cols();

    // C.setSeq();

    my_dgemm(m, n, k, A.data(), k, B.data(), n, C.data(), n);
}

// Pack A: mr x kc panel into contiguous column-major format
static inline void packing_subroutine_A(
        int    m,         // Total rows to pack (ib)
        int    k,         // Total columns to pack (pb)
        const double *XA, // Starting address in original matrix
        int    lda,       // Leading dimension of A
        double *packA     // Destination buffer
        ) 
{
    double* __restrict__ dst = packA;
    
    // Process in mr x k blocks (row-wise panels)
    for (int i = 0; i < m; i += param_mr) {
        int rows_in_block = min(m - i, param_mr);
        
        // Pack k columns for this mr-sized row block
        for (int p = 0; p < k; p++) {
            // Copy rows_in_block rows from column p
            for (int r = 0; r < rows_in_block; r++) {
                dst[r] = XA[(i + r) * lda + p];
            }
            
            // Pad remaining rows to param_mr with zeros
            for (int r = rows_in_block; r < param_mr; r++) {
                dst[r] = 0.0;
            }
            
            dst += param_mr;
        }
    }
}

// Pack B: kc x nc panel into contiguous row-major format
// B is already row-major, so we pack rows of B into contiguous blocks
static inline void packing_subroutine_B(
        int    n,         // Total columns to pack (jb)
        int    K,         // Total rows to pack (pb)
        const double *B,  // Starting address in original matrix
        int    ldb,       // Leading dimension of B
        double *packB     // Destination buffer
        ) 
{
    double* __restrict__ dst = packB;
    
    // Process in k x nr blocks (column-wise panels)
    for (int j = 0; j < n; j += param_nr) {
        int cols_in_block = min(n - j, param_nr);
        
        // Pack k rows for this nr-sized column block
        for (int k = 0; k < K; k++) {
            // Copy cols_in_block columns from row p
            for (int c = 0; c < cols_in_block; c++) {
                dst[c] = B[k * ldb + (j + c)];
            }
            
            // Pad remaining columns to param_nr with zeros
            for (int c = cols_in_block; c < param_nr; c++) {
                dst[c] = 0.0;
            }
            
            dst += param_nr;
        }
    }
}

string DGEMM_mykernel::name() {
    return "my_kernel";
}


/*

 Uses packing_subroutine_A to pack MC * KC sized tile of matrix A 
 in column major order and packing_subroutine_B  to pack KC * NC sized tile 
 in row major order into contiguous buffers to create packA and packB respectively. 
*/
void DGEMM_mykernel::my_dgemm(
        int    m,
        int    n,
        int    k,
        const double*  XA,
        int    lda,
        const double*  XB,
        int    ldb,
        double* C,       
        int    ldc       
        )
{
    int    ic, ib, jc, jb, pc, pb;
    double* __restrict__ packA; 
    double* __restrict__ packB; 

    packA = static_cast<double*>(aligned_alloc(64, (param_mc/param_mr + 1) * param_mr * param_kc * sizeof(double)));
    packB = static_cast<double*>(aligned_alloc(64, (param_nc/param_nr + 1) * param_nr * param_kc * sizeof(double)));

    for ( ic = 0; ic < m; ic += param_mc ) {              // 5-th loop around micro-kernel
        ib = min( m - ic, param_mc );
        for ( pc = 0; pc < k; pc += param_kc ) {          // 4-th loop around micro-kernel
            pb = min( k - pc, param_kc );
            
            #ifdef NOPACK
            packA = &XA[pc + ic * lda ];
            #else
            // Pack each mr x pb panel of A
            packing_subroutine_A(
                ib,                          // Total rows to pack
                pb,                          // Total columns to pack
                &XA[ic * lda + pc],          // Starting position
                lda,                         // Leading dimension
                packA                        // Destination
            );
            #endif

            for ( jc = 0; jc < n; jc += param_nc ) {        // 3-rd loop around micro-kernel
                jb = min( n - jc, param_nc );

                #ifdef NOPACK
                packB = &XB[pc * ldb + jc ];
                #else
                // Pack pb x jb panel of B
                packing_subroutine_B(
                    jb,                          // Total columns to pack
                    pb,                          // Total rows to pack
                    &XB[pc * ldb + jc],          // Starting position
                    ldb,                         // Leading dimension
                    packB                        // Destination
                );
                #endif

                // Implement your macro-kernel here
                my_macro_kernel(
                        ib,
                        jb,
                        pb,
                        packA,
                        packB,
                        &C[ ic * ldc + jc ], 
                        ldc
                        );
            }                                               // End 3.rd loop around micro-kernel
        }                                                 // End 4.th loop around micro-kernel
    }                                                     // End 5.th loop around micro-kernel
    
    #ifndef NOPACK
    free(packA);
    free(packB);
    #endif
}

#define a(i, j, ld) a[ (i)*(ld) + (j) ]
#define b(i, j, ld) b[ (i)*(ld) + (j) ]
#define c(i, j, ld) c[ (i)*(ld) + (j) ]


// Microkernel - slowpath (this is for the edge cases)
// TODO: try using the predicate registers for the edge operations
void DGEMM_mykernel::my_dgemm_ukr_edge(
    int kc,
    int mr,
    int nr,
    const double* __restrict__ a,
    const double* __restrict__ b,
    double *c,
    int ldc)
{
    double cloc[param_mr][param_nr] = {{0}};
    
    // Load only mr × nr elements
    for (int i = 0; i < mr; i++) {
        for (int j = 0; j < nr; j++) {
            cloc[i][j] = c(i, j, ldc);
        }
    }
    
    // Compute (packed format)
    for (int k = 0; k < kc; k++) {
        double a_vec[8];
        double b_vec[8];
        
        // Load from packed arrays
        for (int i = 0; i < mr; i++) a_vec[i] = a[k * param_mr + i];
        for (int j = 0; j < nr; j++) b_vec[j] = b[k * param_nr + j];
        
        // Compute outer product
        for (int i = 0; i < mr; i++) {
            for (int j = 0; j < nr; j++) {
                cloc[i][j] += a_vec[i] * b_vec[j];
            }
        }
    }
    
    // Store only mr × nr elements
    for (int i = 0; i < mr; i++) {
        for (int j = 0; j < nr; j++) {
            c(i, j, ldc) = cloc[i][j];
        }
    }
}

// ---------- printers ----------
static inline void print_C_8x8(const char* tag,
    const double* __restrict__ a, // packed A: col-major by 8
    const double* __restrict__ b, // packed B: row-major by 8
    const double* __restrict__ C, // row-major
    int ldc)
{
    cout << "\n==== " << tag << " ====\n";

    cout << "C (8x8, row-major):\n";
    for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) cout << C[i*ldc + j] << "\t";
    cout << "\n";
    }

    cout << "\nPacked A (8x8 view, col-major):\n";
    for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) cout << a[j*8 + i] << "\t"; // a(l*8 + i)
    cout << "\n";
    }

    cout << "\nPacked B (8x8 view, row-major):\n";
    for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) cout << b[i*8 + j] << "\t"; // b(l*8 + j)
    cout << "\n";
    }
    cout << "============================\n";
}

// ---------- 8x8 SVE microkernel ----------
void DGEMM_mykernel::my_dgemm_ukr_8x8(
int kc,
const double* __restrict__ a,  // packed A: a[l*8 + i], i=0..7
const double* __restrict__ b,  // packed B: b[l*8 + j], j=0..7
double* __restrict__ c,        // C tile base (row-major)
int ldc)
{
    // debug before
    //print_C_8x8("C before", a, b, c, ldc);

    const int N = 8;

    // process 8 columns in vector-length chunks (typically two chunks: 4=0 and 4)
    svbool_t pg = svptrue_b64();

    // ---- load 8 rows of C (this j-chunk) into 8 vector regs ----
    svfloat64_t c0 = svld1(pg, &c[0*ldc ]);
    svfloat64_t c0_high = svld1(pg, &c[0*ldc + 4]);
    svfloat64_t c1 = svld1(pg, &c[1*ldc ]);
    svfloat64_t c1_high = svld1(pg, &c[1*ldc + 4]);
    svfloat64_t c2 = svld1(pg, &c[2*ldc ]);
    svfloat64_t c2_high = svld1(pg, &c[2*ldc + 4]);
    svfloat64_t c3 = svld1(pg, &c[3*ldc ]);
    svfloat64_t c3_high = svld1(pg, &c[3*ldc + 4]);
    svfloat64_t c4 = svld1(pg, &c[4*ldc ]);
    svfloat64_t c4_high = svld1(pg, &c[4*ldc + 4]);
    svfloat64_t c5 = svld1(pg, &c[5*ldc ]);
    svfloat64_t c5_high = svld1(pg, &c[5*ldc + 4]);
    svfloat64_t c6 = svld1(pg, &c[6*ldc ]);
    svfloat64_t c6_high = svld1(pg, &c[6*ldc + 4]);
    svfloat64_t c7 = svld1(pg, &c[7*ldc ]);
    svfloat64_t c7_high = svld1(pg, &c[7*ldc + 4]);

    // ---- K loop: 8 broadcasts from A's column + 1 vector load from B's row ----
    for (int l = 0; l < kc; ++l) {
    // B row l → vector of this column chunk
        const double* __restrict__ brow = &b[l * N ];
        const double* __restrict__ brow_high = &b[l * N + 4];
        svfloat64_t bv = svld1(pg, brow); // [b_l,4 : b_l,4+vl-1]
        svfloat64_t bv_high = svld1(pg, brow_high);

        // A column l → 8 scalars (broadcast each)
        const double* __restrict__ acol = &a[l * N];
        svfloat64_t a0 = svdup_n_f64(acol[0]);
        svfloat64_t a1 = svdup_n_f64(acol[1]);
        svfloat64_t a2 = svdup_n_f64(acol[2]);
        svfloat64_t a3 = svdup_n_f64(acol[3]);
        svfloat64_t a4 = svdup_n_f64(acol[4]);
        svfloat64_t a5 = svdup_n_f64(acol[5]);
        svfloat64_t a6 = svdup_n_f64(acol[6]);
        svfloat64_t a7 = svdup_n_f64(acol[7]);

        // FMA into the 8 row accumulators
        c0 = svmla_f64_x(pg, c0, a0, bv);
        c1 = svmla_f64_x(pg, c1, a1, bv);
        c2 = svmla_f64_x(pg, c2, a2, bv);
        c3 = svmla_f64_x(pg, c3, a3, bv);
        c4 = svmla_f64_x(pg, c4, a4, bv);
        c5 = svmla_f64_x(pg, c5, a5, bv);
        c6 = svmla_f64_x(pg, c6, a6, bv);
        c7 = svmla_f64_x(pg, c7, a7, bv);
        c0_high = svmla_f64_x(pg, c0_high, a0, bv_high);
        c1_high = svmla_f64_x(pg, c1_high, a1, bv_high);
        c2_high = svmla_f64_x(pg, c2_high, a2, bv_high);
        c3_high = svmla_f64_x(pg, c3_high, a3, bv_high);
        c4_high = svmla_f64_x(pg, c4_high, a4, bv_high);
        c5_high = svmla_f64_x(pg, c5_high, a5, bv_high);
        c6_high = svmla_f64_x(pg, c6_high, a6, bv_high);
        c7_high = svmla_f64_x(pg, c7_high, a7, bv_high);
    }

    // ---- store back this j-chunk of the 8 rows of C ----
    svst1(pg, &c[0*ldc ], c0);
    svst1(pg, &c[0*ldc + 4], c0_high);
    svst1(pg, &c[1*ldc ], c1);
    svst1(pg, &c[1*ldc + 4], c1_high);
    svst1(pg, &c[2*ldc ], c2);
    svst1(pg, &c[2*ldc + 4], c2_high);
    svst1(pg, &c[3*ldc ], c3);
    svst1(pg, &c[3*ldc + 4], c3_high);
    svst1(pg, &c[4*ldc ], c4);
    svst1(pg, &c[4*ldc + 4], c4_high);
    svst1(pg, &c[5*ldc ], c5);
    svst1(pg, &c[5*ldc + 4], c5_high);
    svst1(pg, &c[6*ldc ], c6);
    svst1(pg, &c[6*ldc + 4], c6_high);
    svst1(pg, &c[7*ldc ], c7);
    svst1(pg, &c[7*ldc + 4], c7_high);

    // debug after
    // print_C_8x8("C after", a, b, c, ldc);
}



// Implement your macro-kernel here
void DGEMM_mykernel::my_macro_kernel(
        int    ib,
        int    jb,
        int    pb,
        const double * packA,
        const double * packB,
        double * C,
        int    ldc
        )
{

    // Perform loop peeling for fast and slow paths -- this is to handle the edge cases


    // Calculate how many complete blocks we have
    int i_complete = (ib / param_mr) * param_mr;  // e.g., 512 for ib=513
    int j_complete = (jb / param_nr) * param_nr;  // e.g., 510 for jb=513
    
    // ===== FAST PATH: Full 8x8 blocks (to avoid branches) =====
    for (int i = 0; i < i_complete; i += param_mr) {     // 2nd loop 
        for (int j = 0; j < j_complete; j += param_nr) { // 1st loop
            my_dgemm_ukr_8x8(
                pb,
                &packA[i * pb],
                &packB[j * pb],
                &C[i * ldc + j],
                ldc
            );
        }
    }

    // EDGE CASE 1: Bottom strip (partial rows, full columns)
    if (ib > i_complete) {
        int mr_remaining = ib - i_complete;  // e.g., 1 row
        for (int j = 0; j < j_complete; j += param_nr) {
            my_dgemm_ukr_edge(
                pb,
                mr_remaining,
                param_nr,  // Full 6 columns
                &packA[i_complete * pb],
                &packB[j * pb],
                &C[i_complete * ldc + j],
                ldc
            );
        }
    }

    // EDGE CASE 2: Right strip (full rows, partial columns)
    if (jb > j_complete) {
        int nr_remaining = jb - j_complete;  // e.g., 3 columns
        for (int i = 0; i < i_complete; i += param_mr) {
            my_dgemm_ukr_edge(
                pb,
                param_mr,  // Full 8 rows
                nr_remaining,
                &packA[i * pb],
                &packB[j_complete * pb],
                &C[i * ldc + j_complete],
                ldc
            );
        }
    }

    // EDGE CASE 3: Bottom-right corner (partial rows & columns)
    if (ib > i_complete && jb > j_complete) {
        my_dgemm_ukr_edge(
            pb,
            ib - i_complete,
            jb - j_complete,
            &packA[i_complete * pb],
            &packB[j_complete * pb],
            &C[i_complete * ldc + j_complete],
            ldc
        );
    }
}