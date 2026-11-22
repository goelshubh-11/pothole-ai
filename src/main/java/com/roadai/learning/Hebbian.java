package com.roadai.learning;

import java.util.Random;

/**
 * Hebbian learning ("cells that fire together wire together"): dw = eta * y * x with y = w.x.
 * Plain Hebb grows without bound; Oja's modified rule dw = eta * y * (x - y w)
 * normalises the weights and converges to the first principal component of the inputs.
 */
public final class Hebbian {
    public final double[] w;
    public final boolean oja;
    public final double eta;

    public Hebbian(int dim, double eta, boolean oja, long seed) {
        Random r = new Random(seed);
        this.w = new double[dim];
        for (int i = 0; i < dim; i++) w[i] = r.nextGaussian() * 0.1;
        this.eta = eta;
        this.oja = oja;
    }

    public double output(double[] x) {
        double y = 0;
        for (int i = 0; i < w.length; i++) y += w[i] * x[i];
        return y;
    }

    public void update(double[] x) {
        double y = output(x);
        for (int i = 0; i < w.length; i++) w[i] += eta * y * (oja ? (x[i] - y * w[i]) : x[i]);
    }

    public double norm() {
        double s = 0;
        for (double v : w) s += v * v;
        return Math.sqrt(s);
    }

    /** |cos| between w and a reference direction (sign of an eigenvector is arbitrary). */
    public double alignment(double[] ref) {
        double d = 0, a = 0, b = 0;
        for (int i = 0; i < w.length; i++) { d += w[i] * ref[i]; a += w[i] * w[i]; b += ref[i] * ref[i]; }
        return Math.abs(d) / Math.sqrt(a * b + 1e-300);
    }
}
