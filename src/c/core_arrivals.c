/* Non-interacting arrivals at a model dislocation core (frt.model.Pattern, b = a1: n = (1, 0, -1)), fast version of
   scripts/26 `arrivals`.  args: T inner nloop loopfile(T x 3 doubles H)  then jobs on stdin: rcx rcy xi model
   model 0: tanh(r/xi); 1: linear core min(r/xi, 1).  Per job prints pairs and near-core pairs after each loop, and the
   position (relative to the core, units a) of the particle nearest the core after each loop. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static const double GX[3] = {1, -0.5, -0.5}, GY[3] = {0, 0.86602540378443865, -0.86602540378443865};
static const int NN[3] = {1, 0, -1};
static double A = 7.2551974569368713, rcx, rcy, xi; static int model;
static void grad(double x, double y, const double *cr, const double *ci, double *gx, double *gy) {
    double dx = x - rcx, dy = y - rcy, r2 = dx * dx + dy * dy + 1e-24, r = sqrt(r2), ph = atan2(dy, dx), am, dam;
    if (model == 0) { double t = tanh(r / xi); am = t; dam = (1 - t * t) / xi; }
    else { am = r < xi ? r / xi : 1; dam = r < xi ? 1 / xi : 0; }
    double sx = 0, sy = 0;
    for (int i = 0; i < 3; i++) {
        double th = x * GX[i] + y * GY[i] + NN[i] * ph, c = cos(th), s = sin(th);
        double re = cr[i] * c + ci[i] * s, im = ci[i] * c - cr[i] * s;
        double a = NN[i] ? am : 1, d = NN[i] ? dam : 0;
        sx += -re * d * dx / r - a * im * (GX[i] - NN[i] * dy / r2);
        sy += -re * d * dy / r - a * im * (GY[i] + NN[i] * dx / r2);
    }
    *gx = sx; *gy = sy;
}
int main(int argc, char **argv) {
    int T = atoi(argv[1]), inner = atoi(argv[2]), nl = atoi(argv[3]);
    double *H = malloc(24 * T), *cr = malloc(24 * T), *ci = malloc(24 * T), *sc = malloc(8 * T);
    FILE *f = fopen(argv[4], "rb"); if (fread(H, 24, T, f) != T) return 1; fclose(f);
    for (int t = 0; t < T; t++) { sc[t] = 0;
        for (int i = 0; i < 3; i++) { double g = H[3*t] * GX[i] + H[3*t+1] * GY[i], z = H[3*t+2];   /* (z + i g)^2 */
            cr[3*t+i] = z * z - g * g; ci[3*t+i] = 2 * z * g; double m = z * z + g * g; if (m > sc[t]) sc[t] = m; } }
    static double P[20000][2]; static double Q[20000][2];
    while (scanf("%lf %lf %lf %d", &rcx, &rcy, &xi, &model) == 4) {
        int n = 0; double R = 8 * A, h = A / 5;
        for (double x = -R; x <= R; x += h) for (double y = -R; y <= R; y += h) if (x * x + y * y < R * R) {
            double p = x, q = y, gx, gy;
            for (int k = 0; k < 1500; k++) { grad(p, q, cr, ci, &gx, &gy); p -= 0.3 * gx / sc[0]; q -= 0.3 * gy / sc[0]; }
            int dup = 0; for (int j = 0; j < n && !dup; j++) dup = hypot(P[j][0] - p, P[j][1] - q) < 0.3;
            if (!dup && hypot(p, q) < R) { P[n][0] = p; P[n][1] = q; n++; } }
        printf("%d", n);
        for (int l = 0; l < nl; l++) {
            for (int t = 0; t < T; t++) for (int j = 0; j < n; j++) for (int k = 0; k < inner; k++) { double gx, gy;
                grad(P[j][0], P[j][1], cr + 3*t, ci + 3*t, &gx, &gy);
                P[j][0] -= 0.3 * gx / sc[t]; P[j][1] -= 0.3 * gy / sc[t]; }
            int pr = 0, co = 0; double best = 1e9, bx = 0, by = 0;
            for (int j = 0; j < n; j++) { double d = hypot(P[j][0] - rcx, P[j][1] - rcy); if (d < best) { best = d; bx = P[j][0] - rcx; by = P[j][1] - rcy; }
                for (int m = 0; m < j; m++) if (hypot(P[j][0] - P[m][0], P[j][1] - P[m][1]) < 0.1 * A) { pr++; if (d < 1.2 * A) co++; } }
            printf(" %d %d %.4f %.4f", pr, co, bx / A, by / A);
        }
        printf("\n"); fflush(stdout);
    }
    return 0;
}
