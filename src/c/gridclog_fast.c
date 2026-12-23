/* Faster gridclog.c: same model, input and output, with a Verlet list and a vectorized pair loop (-Ofast).
 * Interacting colloids on a gridded pattern potential in a periodic box (for real Kibble-Zurek patterns).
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
    double skin = 0.5 * alat, *D0 = calloc(2 * np, 8), *PX = malloc(8 * np), *PY = malloc(8 * np);
    int nl_n = 0, nl_cap = 1 << 18, *nl = malloc(4L * nl_cap), *nl_s = malloc(4 * (np + 1)); (void)head; (void)next; (void)csz;
    if (lam == 0) rcut = 0;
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
                    /* Verlet list (full, so the pair loop vectorizes); same forces as gridclog.c */
                    double dm = 0;
                    if (nl_n) for (int p = 0; p < np; p++) {
                        double ex = D[2*p] - D0[2*p], ey = D[2*p+1] - D0[2*p+1], d2 = ex * ex + ey * ey; if (d2 > dm) dm = d2; }
                    if (!nl_n || dm > 0.25 * skin * skin) {
                        double rl2 = (cs + skin) * (cs + skin); int m = 0;
                        for (int p = 0; p < np; p++) { nl_s[p] = m;
                            for (int q = 0; q < np; q++) {
                                double ex = P[2*p] - P[2*q], ey = P[2*p+1] - P[2*q+1];
                                ex -= Lb * rint(ex / Lb); ey -= Lb * rint(ey / Lb);
                                if (q != p && ex * ex + ey * ey < rl2) { if (m == nl_cap) { nl_cap *= 2; nl = realloc(nl, 4L * nl_cap); } nl[m++] = q; } } }
                        nl_s[np] = m; nl_n = 1; memcpy(D0, D, 16L * np);
                    }
                    for (int p = 0; p < np; p++) { PX[p] = P[2*p]; PY[p] = P[2*p+1]; }
                    double iL = 1 / Lb;
                    for (int p = 0; p < np; p++) {
                        double x = PX[p], y = PY[p], ax = 0, ay = 0;
                        #pragma GCC ivdep
                        for (int m = nl_s[p]; m < nl_s[p+1]; m++) {
                            int q = nl[m]; double ex = x - PX[q], ey = y - PY[q];
                            ex -= Lb * rint(ex * iL); ey -= Lb * rint(ey * iL);
                            double d = sqrt(ex * ex + ey * ey) + 1e-30, di = 1 / d;
                            double fac = (d < sig) ? kk * (sig - d) / (d + 1e-12) : 0.0;
                            double re = d > sig ? d : sig, ri = 1 / re, ux = ex * di, uy = ey * di, nr = ux * hx + uy * hy;
                            double r3 = ri * ri * ri, r4 = r3 * ri;
                            double A2 = (d < rcut) ? Add : 0.0;
                            double dUdr = A2 * r4 * (9.0 * nr * nr - 3.0), dn = -6.0 * A2 * nr * r3 * di;
                            ax += dUdr * ux + dn * (hx - nr * ux) - fac * ex;
                            ay += dUdr * uy + dn * (hy - nr * uy) - fac * ey;
                        }
                        g[2*p] += ax; g[2*p+1] += ay;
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
