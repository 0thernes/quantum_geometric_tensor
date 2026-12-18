#include "quantum_geometric/core/matrix_qr.h"
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double complex as_complex(ComplexFloat z) {
    return (double)z.real + I * (double)z.imag;
}

static void check(double complex actual, double complex expected, double tolerance) {
    if (!(cabs(actual - expected) <= tolerance)) {
        fprintf(stderr, "got %.17g%+.17gi, expected %.17g%+.17gi\n",
                creal(actual), cimag(actual), creal(expected), cimag(expected));
        abort();
    }
}

static void check_unitary(const ComplexFloat* q, size_t m) {
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < m; j++) {
            double complex sum = 0;
            for (size_t k = 0; k < m; k++)
                sum += conj(as_complex(q[k * m + i])) * as_complex(q[k * m + j]);
            check(sum, i == j ? 1 : 0, 2e-6);
        }
    }
}

static void check_qr(ComplexFloat* a, size_t m, size_t n, double tolerance) {
    ComplexFloat q[m * m], r[m * n];
    if (!compute_qr_decomposition(a, q, r, m, n))
        abort();
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            double complex sum = 0;
            for (size_t k = 0; k < m; k++)
                sum += as_complex(q[i * m + k]) * as_complex(r[k * n + j]);
            check(sum, as_complex(a[i * n + j]), tolerance);
            if (i > j)
                check(as_complex(r[i * n + j]), 0, tolerance);
        }
    }
    check_unitary(q, m);
}

static void check_hessenberg(ComplexFloat* a, size_t n) {
    ComplexFloat h[n * n], q[n * n];
    for (size_t i = 0; i < n * n; i++)
        h[i] = a[i];
    if (!compute_hessenberg_form(h, q, n))
        abort();
    check_unitary(q, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double complex aq = 0, qh = 0;
            for (size_t k = 0; k < n; k++) {
                aq += as_complex(a[i * n + k]) * as_complex(q[k * n + j]);
                qh += as_complex(q[i * n + k]) * as_complex(h[k * n + j]);
            }
            check(aq, qh, 1e-5);
            if (i > j + 1)
                check(as_complex(h[i * n + j]), 0, 1e-5);
        }
    }
}

int main(void) {
    ComplexFloat real[] = {{3, 0}, {0, 0}, {4, 0}, {1, 0}};
    ComplexFloat column[] = {{0, 3}, {4, 0}};
    ComplexFloat tall[] = {{1, 1}, {1, 0}, {1, 0}, {0, 0}, {0, 1}, {1, 0}};
    ComplexFloat deficient[] = {{1, 0}, {0, 0}, {0, 0}, {0, 0}};
    ComplexFloat tiny[] = {{3e-15f,0}, {0, 4e-15f}};
    ComplexFloat dense[] = {{1, 1}, {2, 0}, {3, 1}, {4, 0},
                            {3, 2}, {1, 0}, {4, 1}, {0, 0},
                            {0, 3}, {2, 0}, {1, 0}, {1, 1},
                            {4, 0}, {0, 1}, {1, 2}, {2, 0}};
    check_qr(real, 2, 2, 2e-6);
    check_qr(column, 2, 1, 2e-6);
    check_qr(tall, 3, 2, 2e-6);
    check_qr(deficient, 2, 2, 2e-6);
    check_qr(tiny, 2, 1, 2e-21);
    check_hessenberg(dense, 4);
    check_hessenberg(deficient, 2);
    check_hessenberg(real, 1);
    puts("QR and Hessenberg residuals passed");
    return 0;
}
