package com.roadai.nn;

/** Loss functions returning the loss and writing dL/d(logits or outputs) into grad. */
public final class Loss {
    private Loss() {}

    /** Softmax + cross-entropy on raw logits. */
    public static double softmaxCrossEntropy(double[] logits, int target, double[] grad) {
        double[] p = softmax(logits);
        for (int i = 0; i < p.length; i++) grad[i] = p[i] - (i == target ? 1 : 0);
        return -Math.log(Math.max(p[target], 1e-12));
    }

    public static double[] softmax(double[] z) {
        double mx = Double.NEGATIVE_INFINITY;
        for (double v : z) mx = Math.max(mx, v);
        double[] p = new double[z.length];
        double s = 0;
        for (int i = 0; i < z.length; i++) { p[i] = Math.exp(z[i] - mx); s += p[i]; }
        for (int i = 0; i < z.length; i++) p[i] /= s;
        return p;
    }

    /** Mean squared error 0.5 * sum (y - t)^2 ; grad = y - t. */
    public static double mse(double[] y, double[] t, double[] grad) {
        double l = 0;
        for (int i = 0; i < y.length; i++) { double d = y[i] - t[i]; grad[i] = d; l += 0.5 * d * d; }
        return l;
    }

    /** Binary cross-entropy on probabilities y (sigmoid already applied); grad w.r.t. y. */
    public static double bce(double[] y, double[] t, double[] grad) {
        double l = 0;
        for (int i = 0; i < y.length; i++) {
            double p = Math.min(Math.max(y[i], 1e-12), 1 - 1e-12);
            l += -(t[i] * Math.log(p) + (1 - t[i]) * Math.log(1 - p));
            grad[i] = (p - t[i]) / (p * (1 - p));
        }
        return l;
    }
}
