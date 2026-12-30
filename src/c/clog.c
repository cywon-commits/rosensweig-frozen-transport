/* Long-time excluded-volume clog at a dislocation sink, with an inflow boundary.
 * Same dynamics as frt.interact.drive_excl (induced pattern, first harmonic, one dislocation,
 * soft-core exclusion k/2 (sigma-d)^2, overdamped steps eta*grad/sc clipped to clip).
 * Usage: clog infile outfile
 * infile (binary, little endian doubles unless noted):
 *   int32 T, inner, nloops, n0, nsite, seed
 *   double eta, k, sigma, clip, xi, ycut, f
 *   double lam, U0dd, rcut   induced dipoles along H: U = lam*U0dd*a^3 [1 - 3 (n.rhat)^2] / max(r, sigma)^3,
 *                            n = in-plane part of H, pairs within rcut (lam = 0: none), as frt.dipolar.dip_grad
 *   double n[3]  (dislocation winding numbers), rc[2]
 *   double H[T][3]   field directions of one loop
 *   double P0[n0][2] initial particles
 *   double S[nsite][2] inflow sites (one per row)
 * outfile: per loop  int32 N, int32 id[N], then N*(x,y) doubles (positions after the loop)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double G[3][2];
static unsigned long long rng;
static double urand(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (rng >> 11) * (1.0 / 9007199254740992.0);
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    FILE *fi = fopen(argv[1], "rb");
    int hdr[6];
    fread(hdr, 4, 6, fi);
    int T = hdr[0], inner = hdr[1], nloops = hdr[2], n0 = hdr[3], nsite = hdr[4];
    rng = 88172645463325252ULL ^ (unsigned long long)hdr[5] * 2654435761ULL;
    double prm[7]; fread(prm, 8, 7, fi);
    double eta = prm[0], kk = prm[1], sig = prm[2], clip = prm[3], xi = prm[4], ycut = prm[5], f = prm[6];
    double dp[3]; fread(dp, 8, 3, fi);
    double lam = dp[0], U0dd = dp[1], rcut = dp[2];
    const double ALAT = 4.0 * M_PI / sqrt(3.0);
    double Add = lam * U0dd * ALAT * ALAT * ALAT;
    double nw[3], rc[2]; fread(nw, 8, 3, fi); fread(rc, 8, 2, fi);
    double *H = malloc(sizeof(double) * 3 * T); fread(H, 8, 3 * T, fi);
    int cap = 20000;
    double *P = malloc(sizeof(double) * 2 * cap), *g = malloc(sizeof(double) * 2 * cap);
    int *id = malloc(sizeof(int) * cap);
    fread(P, 8, 2 * n0, fi);
    double *S = malloc(sizeof(double) * 2 * nsite); fread(S, 8, 2 * nsite, fi);
    fclose(fi);
    int N = n0, nid = n0;
    for (int i = 0; i < N; i++) id[i] = i;
    for (int i = 0; i < 3; i++) { double a = 2 * M_PI * i / 3; G[i][0] = cos(a); G[i][1] = sin(a); }
    /* cell list over the bounding box, rebuilt each step */
    double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
    for (int i = 0; i < N; i++) { if (P[2*i] < xmin) xmin = P[2*i]; if (P[2*i] > xmax) xmax = P[2*i];
                                  if (P[2*i+1] < ymin) ymin = P[2*i+1]; if (P[2*i+1] > ymax) ymax = P[2*i+1]; }
    xmin -= 5; xmax += 5; ymin -= 5; ymax = ycut + 5;
    double cs = lam != 0 ? (rcut > sig ? rcut : sig) : (sig > 0 ? sig : 1.0);
    int nx = (int)((xmax - xmin) / cs) + 1, ny = (int)((ymax - ymin) / cs) + 1;
    int *head = malloc(sizeof(int) * nx * ny), *next = malloc(sizeof(int) * cap);
    FILE *fo = fopen(argv[2], "wb");
    for (int lp = 0; lp < nloops; lp++) {
        for (int t = 0; t < T; t++) {
            double hx = H[3*t], hy = H[3*t+1], hz = H[3*t+2];
            double cr[3], ci[3], sc = 0;
            for (int i = 0; i < 3; i++) {           /* c = (hz + i a)^2 */
                double a = hx * G[i][0] + hy * G[i][1];
                cr[i] = hz * hz - a * a; ci[i] = 2 * hz * a;
                double m = sqrt(cr[i] * cr[i] + ci[i] * ci[i]); if (m > sc) sc = m;
            }
            sc += 1e-12;
            for (int it = 0; it < inner; it++) {
                memset(g, 0, sizeof(double) * 2 * N);
                for (int p = 0; p < N; p++) {
                    double dx = P[2*p] - rc[0], dy = P[2*p+1] - rc[1];
                    double rr = sqrt(dx * dx + dy * dy) + 1e-12, phi = atan2(dy, dx);
                    double gpx = -dy / (rr * rr), gpy = dx / (rr * rr);
                    double th_ = tanh(rr / xi), ch = cosh(rr / xi), dAr = 1.0 / (ch * ch) / xi;
                    double gx = 0, gy = 0;
                    for (int i = 0; i < 3; i++) {
                        double th = G[i][0] * P[2*p] + G[i][1] * P[2*p+1] + nw[i] * phi;
                        double ct = cos(th), st = sin(th);
                        double er = cr[i] * ct + ci[i] * st, ei = ci[i] * ct - cr[i] * st;   /* c e^{-i th} */
                        double A = nw[i] != 0 ? th_ : 1.0, dA = nw[i] != 0 ? dAr : 0.0;
                        double gtx = G[i][0] + nw[i] * gpx, gty = G[i][1] + nw[i] * gpy;
                        gx += -er * dA * dx / rr - A * ei * gtx;
                        gy += -er * dA * dy / rr - A * ei * gty;
                    }
                    g[2*p] = gx; g[2*p+1] = gy;
                }
                if (sig > 0 || lam != 0) {
                    for (int c = 0; c < nx * ny; c++) head[c] = -1;
                    for (int p = 0; p < N; p++) {
                        int ix = (int)((P[2*p] - xmin) / cs), iy = (int)((P[2*p+1] - ymin) / cs);
                        if (ix < 0) ix = 0; if (ix >= nx) ix = nx - 1; if (iy < 0) iy = 0; if (iy >= ny) iy = ny - 1;
                        next[p] = head[iy * nx + ix]; head[iy * nx + ix] = p;
                    }
                    for (int p = 0; p < N; p++) {
                        int ix = (int)((P[2*p] - xmin) / cs), iy = (int)((P[2*p+1] - ymin) / cs);
                        if (ix < 0) ix = 0; if (ix >= nx) ix = nx - 1; if (iy < 0) iy = 0; if (iy >= ny) iy = ny - 1;
                        for (int ddy = -1; ddy <= 1; ddy++) for (int ddx = -1; ddx <= 1; ddx++) {
                            int jx = ix + ddx, jy = iy + ddy;
                            if (jx < 0 || jy < 0 || jx >= nx || jy >= ny) continue;
                            for (int q = head[jy * nx + jx]; q >= 0; q = next[q]) {
                                if (q <= p) continue;
                                double ex = P[2*p] - P[2*q], ey = P[2*p+1] - P[2*q+1];
                                double d = sqrt(ex * ex + ey * ey);
                                if (d < sig) {
                                    double fac = kk * (sig - d) / (d + 1e-12);
                                    g[2*p] -= fac * ex; g[2*p+1] -= fac * ey;
                                    g[2*q] += fac * ex; g[2*q+1] += fac * ey;
                                }
                                if (lam != 0 && d < rcut && d > 0) {
                                    double re = d > sig ? d : sig, ux = ex / d, uy = ey / d;
                                    double nr = ux * hx + uy * hy;
                                    double re3 = re * re * re, re4 = re3 * re;
                                    double dUdr = Add * (-3.0 / re4 + 9.0 * nr * nr / re4);
                                    double dUdnr = Add * (-6.0 * nr / re3);
                                    double gx = dUdr * ux + dUdnr / d * (hx - nr * ux);
                                    double gy = dUdr * uy + dUdnr / d * (hy - nr * uy);
                                    g[2*p] += gx; g[2*p+1] += gy;
                                    g[2*q] -= gx; g[2*q+1] -= gy;
                                }
                            }
                        }
                    }
                }
                for (int p = 0; p < N; p++) {
                    double sx = eta * g[2*p] / sc, sy = eta * g[2*p+1] / sc;
                    double n = sqrt(sx * sx + sy * sy), m = n > clip ? clip / n : 1.0;
                    P[2*p] -= sx * m; P[2*p+1] -= sy * m;
                }
            }
        }
        /* outflow and inflow */
        int M = 0;
        for (int p = 0; p < N; p++) if (P[2*p+1] < ycut) { P[2*M] = P[2*p]; P[2*M+1] = P[2*p+1]; id[M] = id[p]; M++; }
        N = M;
        for (int s = 0; s < nsite; s++) {
            if (urand() >= f) continue;
            int free_ = 1;
            for (int p = 0; p < N && free_; p++) {
                double ex = P[2*p] - S[2*s], ey = P[2*p+1] - S[2*s+1];
                if (ex * ex + ey * ey < 4.0) free_ = 0;
            }
            if (free_ && N < cap) { P[2*N] = S[2*s]; P[2*N+1] = S[2*s+1]; id[N] = nid++; N++; }
        }
        fwrite(&N, 4, 1, fo); fwrite(id, 4, N, fo); fwrite(P, 8, 2 * N, fo); fflush(fo);
    }
    fclose(fo);
    return 0;
}
