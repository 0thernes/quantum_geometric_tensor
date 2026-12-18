#include "quantum_geometric/core/matrix_operations.h"
#include "quantum_geometric/core/error_handling.h"
#include <stdlib.h>
#include <math.h>

// Construct a unit reflector with the phase of the leading pivot.
static void compute_householder_vector(ComplexFloat* v, size_t n) {
    double norm = 0;
    for (size_t i = 0; i < n; i++) {
        norm += (double)v[i].real * v[i].real + (double)v[i].imag * v[i].imag;
    }
    norm = sqrt(norm);
    if (norm == 0) return;  // A zero vector gives the identity reflector.

    double pivot = hypot(v[0].real, v[0].imag);
    double phase_real = pivot == 0 ? 1.0 : v[0].real / pivot;
    double phase_imag = pivot == 0 ? 0.0 : v[0].imag / pivot;
    for (size_t i = 0; i < n; i++) {
        v[i].real /= norm;
        v[i].imag /= norm;
    }
    v[0].real += phase_real;
    v[0].imag += phase_imag;

    norm = 0;
    for (size_t i = 0; i < n; i++) {
        norm += (double)v[i].real * v[i].real + (double)v[i].imag * v[i].imag;
    }
    norm = sqrt(norm);
    for (size_t i = 0; i < n; i++) {
        v[i].real /= norm;
        v[i].imag /= norm;
    }
}

// Apply Householder reflection to matrix
static void apply_householder(
    ComplexFloat* a,
    const ComplexFloat* v,
    size_t m,
    size_t n,
    size_t stride,
    bool left) {
    
    if (left) {
        // Left multiplication: H*A
        for (size_t j = 0; j < n; j++) {
            // Compute v'*A(:,j)
            ComplexFloat dot = {0, 0};
            for (size_t i = 0; i < m; i++) {
                dot.real += v[i].real * a[i * stride + j].real +
                           v[i].imag * a[i * stride + j].imag;
                dot.imag += v[i].real * a[i * stride + j].imag -
                           v[i].imag * a[i * stride + j].real;
            }
            
            // Update column: A(:,j) = A(:,j) - 2*v*(v'*A(:,j))
            for (size_t i = 0; i < m; i++) {
                ComplexFloat prod = {
                    v[i].real * dot.real - v[i].imag * dot.imag,
                    v[i].real * dot.imag + v[i].imag * dot.real
                };
                a[i * stride + j].real -= 2 * prod.real;
                a[i * stride + j].imag -= 2 * prod.imag;
            }
        }
    } else {
        // Right multiplication: A*H
        for (size_t i = 0; i < m; i++) {
            // Compute A(i,:)*v
            ComplexFloat dot = {0, 0};
            for (size_t j = 0; j < n; j++) {
                dot.real += a[i * stride + j].real * v[j].real -
                           a[i * stride + j].imag * v[j].imag;
                dot.imag += a[i * stride + j].real * v[j].imag +
                           a[i * stride + j].imag * v[j].real;
            }
            
            // Update row: A(i,:) = A(i,:) - 2*(A(i,:)*v)*v'
            for (size_t j = 0; j < n; j++) {
                ComplexFloat prod = {
                    dot.real * v[j].real + dot.imag * v[j].imag,
                    dot.imag * v[j].real - dot.real * v[j].imag
                };
                a[i * stride + j].real -= 2 * prod.real;
                a[i * stride + j].imag -= 2 * prod.imag;
            }
        }
    }
}

// Compute QR decomposition using Householder reflections
bool compute_qr_decomposition(
    ComplexFloat* a,
    ComplexFloat* q,
    ComplexFloat* r,
    size_t m,
    size_t n) {
    
    if (!a || !q || !r || m == 0 || n == 0 || m < n) {
        return false;
    }
    
    // Initialize Q to identity
    for (size_t i = 0; i < m * m; i++) {
        q[i] = (ComplexFloat){0, 0};
    }
    for (size_t i = 0; i < m; i++) {
        q[i * m + i] = (ComplexFloat){1, 0};
    }
    
    // Copy A to R
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            r[i * n + j] = a[i * n + j];
        }
    }
    
    // Allocate workspace for Householder vector
    ComplexFloat* v = malloc(m * sizeof(ComplexFloat));
    if (!v) return false;
    
    // Compute QR decomposition
    for (size_t j = 0; j < n; j++) {
        size_t h = m - j;  // Size of Householder vector
        
        // Get column to eliminate
        for (size_t i = 0; i < h; i++) {
            v[i] = r[(i + j) * n + j];
        }
        
        // Compute Householder vector
        compute_householder_vector(v, h);
        
        // Apply to R
        apply_householder(r + j * n + j, v, h, n - j, n, true);
        
        // Accumulate Q
        apply_householder(q + j, v, m, h, m, false);
    }
    
    free(v);
    return true;
}

// Compute Hessenberg form using Householder reflections
bool compute_hessenberg_form(
    ComplexFloat* a,
    ComplexFloat* q,
    size_t n) {
    
    if (!a || !q || n == 0) {
        return false;
    }
    
    // Initialize Q to identity
    for (size_t i = 0; i < n * n; i++) {
        q[i] = (ComplexFloat){0, 0};
    }
    for (size_t i = 0; i < n; i++) {
        q[i * n + i] = (ComplexFloat){1, 0};
    }
    
    if (n < 3) return true;

    // Allocate workspace
    ComplexFloat* v = malloc(n * sizeof(ComplexFloat));
    if (!v) return false;
    
    // Reduce to Hessenberg form
    for (size_t j = 0; j < n - 2; j++) {
        size_t h = n - j - 1;  // Size of Householder vector
        
        // Get column to eliminate
        for (size_t i = 0; i < h; i++) {
            v[i] = a[(i + j + 1) * n + j];
        }
        
        // Compute Householder vector
        compute_householder_vector(v, h);
        
        // Apply to A from both sides
        apply_householder(a + (j + 1) * n + j, v, h, n - j, n, true);
        apply_householder(a + j + 1, v, n, h, n, false);
        
        // Accumulate Q
        apply_householder(q + j + 1, v, n, h, n, false);
    }
    
    free(v);
    return true;
}
