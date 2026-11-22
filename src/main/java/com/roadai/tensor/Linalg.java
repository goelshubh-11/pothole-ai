package com.roadai.tensor;

/**
 * Linear-algebra routines for the sandbox: SVD (one-sided Jacobi), low-rank
 * reconstruction and power iteration.
 */
public final class Linalg {
    private Linalg() {}

    /** Result of A = U * diag(S) * V^T with A m x n, U m x k, S k, V n x k, k = min(m,n). */
    public record Svd(Tensor u, double[] s, Tensor v) {
        public Tensor reconstruct(int rank) {
            int m = u.shape[0], n = v.shape[0], k = Math.min(rank, s.length);
            int kk = s.length;
            double[] out = new double[m * n];
            for (int r = 0; r < k; r++) {
                double sr = s[r];
                for (int i = 0; i < m; i++) {
                    double ui = u.data[i * kk + r] * sr;
                    if (ui == 0) continue;
                    for (int j = 0; j < n; j++) out[i * n + j] += ui * v.data[j * kk + r];
                }
            }
            return new Tensor(out, m, n);
        }

        /** Fraction of the squared Frobenius norm captured by the first `rank` singular values. */
        public double energy(int rank) {
            double tot = 0, part = 0;
            for (int i = 0; i < s.length; i++) { tot += s[i] * s[i]; if (i < rank) part += s[i] * s[i]; }
            return tot == 0 ? 1 : part / tot;
        }
    }

    /**
     * One-sided Jacobi SVD. Orthogonalises the columns of A by plane rotations;
     * converged column norms are the singular values. Works for m >= n; for
     * m < n we decompose A^T and swap U and V.
     */
    public static Svd svd(Tensor a) {
        if (a.rank() != 2) throw new IllegalArgumentException("svd needs a matrix");
        int m = a.shape[0], n = a.shape[1];
        if (m < n) {
            Svd t = svd(a.transpose());
            return new Svd(t.v(), t.s(), t.u());
        }
        double[][] w = new double[n][m];   // columns of A
        double[][] v = new double[n][n];   // columns of V
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < m; i++) w[j][i] = a.data[i * n + j];
            v[j][j] = 1.0;
        }
        for (int sweep = 0; sweep < 60; sweep++) {
            double off = 0;
            for (int p = 0; p < n - 1; p++) {
                for (int q = p + 1; q < n; q++) {
                    double alpha = 0, beta = 0, gamma = 0;
                    for (int i = 0; i < m; i++) {
                        alpha += w[p][i] * w[p][i];
                        beta += w[q][i] * w[q][i];
                        gamma += w[p][i] * w[q][i];
                    }
                    if (Math.abs(gamma) < 1e-15) continue;
                    off = Math.max(off, Math.abs(gamma) / Math.sqrt(alpha * beta + 1e-300));
                    double zeta = (beta - alpha) / (2 * gamma);
                    double t = Math.signum(zeta) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
                    if (zeta == 0) t = 1;
                    double c = 1 / Math.sqrt(1 + t * t), s = c * t;
                    for (int i = 0; i < m; i++) {
                        double x = w[p][i], y = w[q][i];
                        w[p][i] = c * x - s * y;
                        w[q][i] = s * x + c * y;
                    }
                    for (int i = 0; i < n; i++) {
                        double x = v[p][i], y = v[q][i];
                        v[p][i] = c * x - s * y;
                        v[q][i] = s * x + c * y;
                    }
                }
            }
            if (off < 1e-12) break;
        }
        double[] sv = new double[n];
        for (int j = 0; j < n; j++) {
            double s = 0;
            for (int i = 0; i < m; i++) s += w[j][i] * w[j][i];
            sv[j] = Math.sqrt(s);
        }
        // sort descending
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        java.util.Arrays.sort(order, (x, y) -> Double.compare(sv[y], sv[x]));
        double[] u = new double[m * n], vv = new double[n * n], s = new double[n];
        for (int r = 0; r < n; r++) {
            int j = order[r];
            s[r] = sv[j];
            for (int i = 0; i < m; i++) u[i * n + r] = sv[j] > 1e-300 ? w[j][i] / sv[j] : 0;
            for (int i = 0; i < n; i++) vv[i * n + r] = v[j][i];
        }
        return new Svd(new Tensor(u, m, n), s, new Tensor(vv, n, n));
    }

    /** Dominant eigenvector of a symmetric PSD matrix by power iteration (used to verify Oja's rule). */
    public static double[] powerIteration(Tensor sym, int iters) {
        int n = sym.shape[0];
        double[] x = new double[n];
        java.util.Arrays.fill(x, 1.0 / Math.sqrt(n));
        for (int it = 0; it < iters; it++) {
            double[] y = new double[n];
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) y[i] += sym.data[i * n + j] * x[j];
            double nr = 0;
            for (double v : y) nr += v * v;
            nr = Math.sqrt(nr);
            for (int i = 0; i < n; i++) x[i] = y[i] / nr;
        }
        return x;
    }

    /** Sample covariance matrix of rows (n samples x d features). */
    public static Tensor covariance(double[][] rows) {
        int n = rows.length, d = rows[0].length;
        double[] mu = new double[d];
        for (double[] r : rows) for (int j = 0; j < d; j++) mu[j] += r[j] / n;
        double[] c = new double[d * d];
        for (double[] r : rows)
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++) c[i * d + j] += (r[i] - mu[i]) * (r[j] - mu[j]) / (n - 1);
        return new Tensor(c, d, d);
    }
}
