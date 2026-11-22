package com.roadai.tensor;

import java.util.Arrays;
import java.util.Random;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;

/**
 * Minimal N-dimensional tensor (row-major, double precision) used by the
 * mathematical sandbox and the neural-network fundamentals module.
 *
 * Supports NumPy-style broadcasting, reshape (with one inferred -1 dim),
 * 2-D transpose, matrix multiply and inner products.
 */
public final class Tensor {
    public final double[] data;
    public final int[] shape;
    public final int[] strides;

    public Tensor(double[] data, int... shape) {
        int n = numel(shape);
        if (data.length != n) {
            throw new IllegalArgumentException("data length " + data.length + " != prod(shape) " + n
                    + " for shape " + Arrays.toString(shape));
        }
        this.data = data;
        this.shape = shape.clone();
        this.strides = stridesOf(shape);
    }

    public static Tensor zeros(int... shape) { return new Tensor(new double[numel(shape)], shape); }

    public static Tensor ones(int... shape) {
        double[] d = new double[numel(shape)];
        Arrays.fill(d, 1.0);
        return new Tensor(d, shape);
    }

    public static Tensor randn(Random rnd, double std, int... shape) {
        double[] d = new double[numel(shape)];
        for (int i = 0; i < d.length; i++) d[i] = rnd.nextGaussian() * std;
        return new Tensor(d, shape);
    }

    /** 0..n-1 laid out in the given shape (handy for demonstrating reshape). */
    public static Tensor arange(int... shape) {
        double[] d = new double[numel(shape)];
        for (int i = 0; i < d.length; i++) d[i] = i;
        return new Tensor(d, shape);
    }

    public static Tensor matrix(double[][] rows) {
        int r = rows.length, c = rows[0].length;
        double[] d = new double[r * c];
        for (int i = 0; i < r; i++) System.arraycopy(rows[i], 0, d, i * c, c);
        return new Tensor(d, r, c);
    }

    public static int numel(int... shape) {
        int n = 1;
        for (int s : shape) {
            if (s < 0) throw new IllegalArgumentException("negative dim in " + Arrays.toString(shape));
            n *= s;
        }
        return n;
    }

    static int[] stridesOf(int[] shape) {
        int[] st = new int[shape.length];
        int acc = 1;
        for (int i = shape.length - 1; i >= 0; i--) { st[i] = acc; acc *= shape[i]; }
        return st;
    }

    public int rank() { return shape.length; }
    public int size() { return data.length; }

    public double get(int... idx) { return data[offset(idx)]; }
    public void set(double v, int... idx) { data[offset(idx)] = v; }

    private int offset(int[] idx) {
        if (idx.length != shape.length) throw new IllegalArgumentException("index rank mismatch");
        int off = 0;
        for (int i = 0; i < idx.length; i++) {
            if (idx[i] < 0 || idx[i] >= shape[i]) throw new IndexOutOfBoundsException(Arrays.toString(idx));
            off += idx[i] * strides[i];
        }
        return off;
    }

    public Tensor copy() { return new Tensor(data.clone(), shape); }

    /** Reshape without copying; one dimension may be -1 and is inferred. */
    public Tensor reshape(int... newShape) {
        int[] s = newShape.clone();
        int infer = -1, known = 1;
        for (int i = 0; i < s.length; i++) {
            if (s[i] == -1) {
                if (infer >= 0) throw new IllegalArgumentException("only one -1 allowed");
                infer = i;
            } else known *= s[i];
        }
        if (infer >= 0) {
            if (known == 0 || data.length % known != 0) throw new IllegalArgumentException("cannot infer dim");
            s[infer] = data.length / known;
        }
        if (numel(s) != data.length) {
            throw new IllegalArgumentException("cannot reshape " + Arrays.toString(shape) + " to " + Arrays.toString(newShape));
        }
        return new Tensor(data, s);
    }

    public Tensor transpose() {
        if (rank() != 2) throw new IllegalStateException("transpose needs rank 2");
        int r = shape[0], c = shape[1];
        double[] d = new double[data.length];
        for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) d[j * r + i] = data[i * c + j];
        return new Tensor(d, c, r);
    }

    // ---------------------------------------------------------------- broadcasting

    /** NumPy broadcasting rule: align trailing dims; each pair must be equal or one of them 1. */
    public static int[] broadcastShape(int[] a, int[] b) {
        int n = Math.max(a.length, b.length);
        int[] out = new int[n];
        for (int i = 0; i < n; i++) {
            int da = i < n - a.length ? 1 : a[i - (n - a.length)];
            int db = i < n - b.length ? 1 : b[i - (n - b.length)];
            if (da != db && da != 1 && db != 1) {
                throw new IllegalArgumentException("shapes " + Arrays.toString(a) + " and " + Arrays.toString(b)
                        + " are not broadcast-compatible at dim " + i);
            }
            out[i] = Math.max(da, db);
        }
        return out;
    }

    public Tensor zip(Tensor o, DoubleBinaryOperator op) {
        int[] os = broadcastShape(shape, o.shape);
        int n = os.length;
        int[] sa = alignedStrides(this, n), sb = alignedStrides(o, n);
        double[] out = new double[numel(os)];
        int[] idx = new int[n];
        for (int flat = 0; flat < out.length; flat++) {
            int ia = 0, ib = 0;
            for (int d = 0; d < n; d++) { ia += idx[d] * sa[d]; ib += idx[d] * sb[d]; }
            out[flat] = op.applyAsDouble(data[ia], o.data[ib]);
            for (int d = n - 1; d >= 0; d--) { if (++idx[d] < os[d]) break; idx[d] = 0; }
        }
        return new Tensor(out, os);
    }

    /** Strides aligned to an output rank n; broadcast (size-1 or missing) dims get stride 0. */
    private static int[] alignedStrides(Tensor t, int n) {
        int[] s = new int[n];
        int off = n - t.rank();
        for (int i = 0; i < t.rank(); i++) s[i + off] = t.shape[i] == 1 ? 0 : t.strides[i];
        return s;
    }

    public Tensor add(Tensor o) { return zip(o, Double::sum); }
    public Tensor sub(Tensor o) { return zip(o, (x, y) -> x - y); }
    public Tensor mul(Tensor o) { return zip(o, (x, y) -> x * y); }
    public Tensor div(Tensor o) { return zip(o, (x, y) -> x / y); }

    public Tensor map(DoubleUnaryOperator f) {
        double[] d = new double[data.length];
        for (int i = 0; i < d.length; i++) d[i] = f.applyAsDouble(data[i]);
        return new Tensor(d, shape);
    }

    public Tensor scale(double s) { return map(x -> x * s); }

    // ---------------------------------------------------------------- linear algebra

    public Tensor matmul(Tensor o) {
        if (rank() != 2 || o.rank() != 2 || shape[1] != o.shape[0]) {
            throw new IllegalArgumentException("matmul shape mismatch " + Arrays.toString(shape) + " x " + Arrays.toString(o.shape));
        }
        int m = shape[0], k = shape[1], n = o.shape[1];
        double[] out = new double[m * n];
        for (int i = 0; i < m; i++) {
            for (int p = 0; p < k; p++) {
                double a = data[i * k + p];
                if (a == 0) continue;
                int ob = p * n, rb = i * n;
                for (int j = 0; j < n; j++) out[rb + j] += a * o.data[ob + j];
            }
        }
        return new Tensor(out, m, n);
    }

    /** Inner (Frobenius) product of two same-sized tensors. */
    public double dot(Tensor o) {
        if (o.size() != size()) throw new IllegalArgumentException("dot size mismatch");
        double s = 0;
        for (int i = 0; i < data.length; i++) s += data[i] * o.data[i];
        return s;
    }

    public double norm() { return Math.sqrt(dot(this)); }

    public double sum() { double s = 0; for (double v : data) s += v; return s; }
    public double mean() { return sum() / data.length; }

    /** Sum along an axis (keeps the axis with size 1, like keepdims=True). */
    public Tensor sumAxis(int axis) {
        int[] os = shape.clone();
        os[axis] = 1;
        Tensor out = zeros(os);
        int[] idx = new int[rank()];
        for (int flat = 0; flat < data.length; flat++) {
            int o = 0;
            for (int d = 0; d < rank(); d++) o += (d == axis ? 0 : idx[d]) * out.strides[d];
            out.data[o] += data[flat];
            for (int d = rank() - 1; d >= 0; d--) { if (++idx[d] < shape[d]) break; idx[d] = 0; }
        }
        return out;
    }

    public boolean allClose(Tensor o, double tol) {
        if (!Arrays.equals(shape, o.shape)) return false;
        for (int i = 0; i < data.length; i++) if (Math.abs(data[i] - o.data[i]) > tol) return false;
        return true;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("Tensor").append(Arrays.toString(shape)).append('\n');
        if (rank() == 2 && data.length <= 400) {
            for (int i = 0; i < shape[0]; i++) {
                sb.append("  [");
                for (int j = 0; j < shape[1]; j++) sb.append(String.format("%8.3f", data[i * shape[1] + j]));
                sb.append(" ]\n");
            }
        } else if (data.length <= 64) {
            sb.append("  ").append(Arrays.toString(data)).append('\n');
        } else {
            sb.append("  (").append(data.length).append(" values, mean=").append(String.format("%.4f", mean())).append(")\n");
        }
        return sb.toString();
    }
}
