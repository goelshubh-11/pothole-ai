package com.roadai.nn;

/** A trainable parameter block: values, accumulated gradient and optimizer state. */
public final class Param {
    public final String name;
    public final double[] w;
    public final double[] g;
    public double[] m; // first moment / velocity
    public double[] v; // second moment (Adam)

    public Param(String name, int n) { this(name, new double[n]); }

    public Param(String name, double[] w) {
        this.name = name;
        this.w = w;
        this.g = new double[w.length];
    }

    public void zeroGrad() { java.util.Arrays.fill(g, 0.0); }
    public int size() { return w.length; }
}
