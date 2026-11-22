package com.roadai.nn;

import java.util.List;
import java.util.Random;

/** Fully connected layer y = act(W x + b) with optional inverted dropout. Single-sample API. */
public final class Dense {
    public final int in, out;
    public final Activation act;
    public final Param W, b;
    public double dropout = 0.0;

    // caches for backward
    private double[] x, z, y, mask;

    public Dense(int in, int out, Activation act, Init init, Random rnd) {
        this.in = in;
        this.out = out;
        this.act = act;
        this.W = new Param("W" + in + "x" + out, in * out);
        this.b = new Param("b" + out, out);
        init.fill(W.w, in, out, rnd);
    }

    public double[] forward(double[] input, boolean train, Random rnd) {
        x = input;
        z = new double[out];
        y = new double[out];
        for (int o = 0; o < out; o++) {
            double s = b.w[o];
            int base = o * in;
            for (int i = 0; i < in; i++) s += W.w[base + i] * input[i];
            z[o] = s;
            y[o] = act.f(s);
        }
        mask = null;
        if (train && dropout > 0) {
            mask = new double[out];
            double keep = 1 - dropout;
            for (int o = 0; o < out; o++) {
                mask[o] = rnd.nextDouble() < keep ? 1 / keep : 0;
                y[o] *= mask[o];
            }
        }
        return y;
    }

    /** @param dy dL/dy ; accumulates dW, db and returns dL/dx */
    public double[] backward(double[] dy) {
        double[] dx = new double[in];
        for (int o = 0; o < out; o++) {
            double gy = dy[o];
            double yo = y[o];
            if (mask != null) {
                if (mask[o] == 0) continue;
                gy *= mask[o];
                yo /= mask[o];
            }
            double dz = gy * act.df(z[o], yo);
            if (dz == 0) continue;
            b.g[o] += dz;
            int base = o * in;
            for (int i = 0; i < in; i++) {
                W.g[base + i] += dz * x[i];
                dx[i] += dz * W.w[base + i];
            }
        }
        return dx;
    }

    /** Pre-activation from the last forward pass (used by visualisations). */
    public double[] lastZ() { return z; }

    public List<Param> params() { return List.of(W, b); }
}
