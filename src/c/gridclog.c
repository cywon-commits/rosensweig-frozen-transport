/* Interacting colloids on a gridded pattern potential in a periodic box (for real Kibble-Zurek patterns).
 * The potential gradient at field H is sum_j c_j(H) grad B_j, c = (Hz^2, Hz Hx, Hz Hy, Hx^2, Hx Hy, Hy^2),
 * with the six basis gradient grids given (already scaled so the pattern's traps are O(1)).
 * Same overdamped step, soft core and induced dipoles as clog.c, with minimum-image distances.
 * Usage: gridclog infile outfile
 * infile: int32 N, T, inner, nloops, np ; double dx, eta, k, sigma, clip, lam, U0dd, rcut, alat
 *         float32 grids[6][2][N][N] ; double H[T][4] (Hx, Hy, Hz, sc) ; double P0[np][2]
 *         (steps eta*g/sc as clog.c, sc = max_i |c_i| of the model pattern at that field)
 * outfile: per loop  double P[np][2] (wrapped) then double D[np][2] (unwrapped displacement since start)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int N; static double dx, Lb;
static float *GX, *GY;

static inline void interp(const float *f0, const float *f1, double x, double y, double *ox, double *oy) {
    double u = x / dx, v = y / dx;
    int i0 = (int)floor(u), j0 = (int)floor(v);
    double fu = u - i0, fv = v - j0;
    i0 = ((i0 % N) + N) % N; j0 = ((j0 % N) + N) % N;
    int i1 = (i0 + 1) % N, j1 = (j0 + 1) % N;
    double w00 = (1 - fu) * (1 - fv), w10 = fu * (1 - fv), w01 = (1 - fu) * fv, w11 = fu * fv;
    *ox = w00 * f0[i0 * N + j0] + w10 * f0[i1 * N + j0] + w01 * f0[i0 * N + j1] + w11 * f0[i1 * N + j1];
    *oy = w00 * f1[i0 * N + j0] + w10 * f1[i1 * N + j0] + w01 * f1[i0 * N + j1] + w11 * f1[i1 * N + j1];
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    FILE *fi = fopen(argv[1], "rb");
    int hdr[5]; if (fread(hdr, 4, 5, fi) != 5) return 2;
    N = hdr[0]; int T = hdr[1], inner = hdr[2], nloops = hdr[3], np = hdr[4];
    double prm[9]; if (fread(prm, 8, 9, fi) != 9) return 2;
    dx = prm[0]; double eta = prm[1], kk = prm[2], sig = prm[3], clip = prm[4], lam = prm[5], U0dd = prm[6], rcut = prm[7], alat = prm[8];
    Lb = N * dx;
    size_t NN = (size_t)N * N;
    float *B = malloc(sizeof(float) * 12 * NN);
    if (fread(B, 4, 12 * NN, fi) != 12 * NN) return 2;
    double *H = malloc(sizeof(double) * 4 * T); if (fread(H, 8, 4 * T, fi) != (size_t)4 * T) return 2;
    double *P = malloc(sizeof(double) * 2 * np), *D = calloc(2 * np, sizeof(double)), *g = malloc(sizeof(double) * 2 * np);
    if (fread(P, 8, 2 * np, fi) != (size_t)2 * np) return 2;
    fclose(fi);
    GX = malloc(sizeof(float) * NN); GY = malloc(sizeof(float) * NN);
    double Add = lam * U0dd * alat * alat * alat;
    double cs = lam != 0 ? (rcut > sig ? rcut : sig) : sig;
    int nc = (int)(Lb / cs); if (nc < 3) nc = 3;
    double csz = Lb / nc;
    int *head = malloc(sizeof(int) * nc * nc), *next = malloc(sizeof(int) * np);
    int interact = (sig > 0 && kk > 0) || lam != 0;
    FILE *fo = fopen(argv[2], "wb");
    for (int lp = 0; lp < nloops; lp++) {
        for (int t = 0; t < T; t++) {
            double hx = H[4*t], hy = H[4*t+1], hz = H[4*t+2], sc = H[4*t+3];
            float c[6] = {(float)(hz*hz), (float)(hz*hx), (float)(hz*hy), (float)(hx*hx), (float)(hx*hy), (float)(hy*hy)};
            for (size_t q = 0; q < NN; q++) {
                float sx = 0, sy = 0;
                for (int j = 0; j < 6; j++) { sx += c[j] * B[(2*j) * NN + q]; sy += c[j] * B[(2*j+1) * NN + q]; }
                GX[q] = sx; GY[q] = sy;
            }
            for (int it = 0; it < inner; it++) {
                for (int p = 0; p < np; p++) interp(GX, GY, P[2*p], P[2*p+1], &g[2*p], &g[2*p+1]);
                if (interact) {
                    for (int q = 0; q < nc * nc; q++) head[q] = -1;
                    for (int p = 0; p < np; p++) {
                        int ix = (int)(P[2*p] / csz) % nc, iy = (int)(P[2*p+1] / csz) % nc;
                        next[p] = head[iy * nc + ix]; head[iy * nc + ix] = p;
                    }
                    for (int p = 0; p < np; p++) {
                        int ix = (int)(P[2*p] / csz) % nc, iy = (int)(P[2*p+1] / csz) % nc;
                        for (int ddy = -1; ddy <= 1; ddy++) for (int ddx = -1; ddx <= 1; ddx++) {
                            int jx = (ix + ddx + nc) % nc, jy = (iy + ddy + nc) % nc;
                            for (int q = head[jy * nc + jx]; q >= 0; q = next[q]) {
                                if (q <= p) continue;
                                double ex = P[2*p] - P[2*q], ey = P[2*p+1] - P[2*q+1];
                                ex -= Lb * round(ex / Lb); ey -= Lb * round(ey / Lb);
                                double d = sqrt(ex * ex + ey * ey);
                                if (sig > 0 && d < sig) {
                                    double fac = kk * (sig - d) / (d + 1e-12);
                                    g[2*p] -= fac * ex; g[2*p+1] -= fac * ey; g[2*q] += fac * ex; g[2*q+1] += fac * ey;
                                }
                                if (lam != 0 && d < rcut && d > 0) {
                                    double re = d > sig ? d : sig, ux = ex / d, uy = ey / d, nr = ux * hx + uy * hy;
                                    double re3 = re * re * re, re4 = re3 * re;
                                    double dUdr = Add * (-3.0 / re4 + 9.0 * nr * nr / re4), dUdnr = Add * (-6.0 * nr / re3);
                                    double gx = dUdr * ux + dUdnr / d * (hx - nr * ux), gy = dUdr * uy + dUdnr / d * (hy - nr * uy);
                                    g[2*p] += gx; g[2*p+1] += gy; g[2*q] -= gx; g[2*q+1] -= gy;
                                }
                            }
                        }
                    }
                }
                for (int p = 0; p < np; p++) {
                    double sx = eta * g[2*p] / sc, sy = eta * g[2*p+1] / sc;
                    double n = sqrt(sx * sx + sy * sy), m = n > clip ? clip / n : 1.0;
                    sx *= m; sy *= m;
                    P[2*p] -= sx; P[2*p+1] -= sy; D[2*p] -= sx; D[2*p+1] -= sy;
                    P[2*p] -= Lb * floor(P[2*p] / Lb); P[2*p+1] -= Lb * floor(P[2*p+1] / Lb);
                }
            }
        }
        fwrite(P, 8, 2 * np, fo); fwrite(D, 8, 2 * np, fo); fflush(fo);
    }
    fclose(fo);
    return 0;
}
