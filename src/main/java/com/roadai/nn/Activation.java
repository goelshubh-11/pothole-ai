package com.roadai.nn;

/** Activation functions and derivatives (w.r.t. the pre-activation z). */
public enum Activation {
    STEP {      // Heaviside: derivative is 0 almost everywhere -> cannot be trained by backprop
        public double f(double z) { return z >= 0 ? 1 : 0; }
        public double df(double z, double y) { return 0; }
    },
    SIGMOID {
        public double f(double z) { return sigmoid(z); }
        public double df(double z, double y) { return y * (1 - y); }
    },
    TANH {
        public double f(double z) { return Math.tanh(z); }
        public double df(double z, double y) { return 1 - y * y; }
    },
    RELU {
        public double f(double z) { return z > 0 ? z : 0; }
        public double df(double z, double y) { return z > 0 ? 1 : 0; }
    },
    LINEAR {
        public double f(double z) { return z; }
        public double df(double z, double y) { return 1; }
    };

    public abstract double f(double z);
    /** Derivative given pre-activation z and output y = f(z). */
    public abstract double df(double z, double y);

    public static double sigmoid(double z) {
        if (z >= 0) { double e = Math.exp(-z); return 1 / (1 + e); }
        double e = Math.exp(z);
        return e / (1 + e);
    }
}
