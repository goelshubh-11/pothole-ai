package com.roadai.learning;

/**
 * Error-correction learning: weights change in proportion to the output error.
 * Rosenblatt perceptron (step output, dw = eta (t - y) x) and Widrow-Hoff
 * delta / LMS rule (linear output, dw = eta (t - w.x) x).
 */
public final class ErrorCorrection {
    public final double[] w; // last element is the bias
    public final boolean lms;
    public final double eta;

    public ErrorCorrection(int dim, double eta, boolean lms) {
        this.w = new double[dim + 1];
        this.eta = eta;
        this.lms = lms;
    }

    public double net(double[] x) {
        double s = w[w.length - 1];
        for (int i = 0; i < x.length; i++) s += w[i] * x[i];
        return s;
    }

    public int classify(double[] x) { return net(x) >= (lms ? 0.5 : 0) ? 1 : 0; }

    /** @return the squared error (LMS) or 1 if misclassified (perceptron) */
    public double update(double[] x, int t) {
        double y = lms ? net(x) : (net(x) >= 0 ? 1 : 0);
        double err = t - y;
        for (int i = 0; i < x.length; i++) w[i] += eta * err * x[i];
        w[w.length - 1] += eta * err;
        return lms ? err * err : Math.abs(err);
    }

    public double accuracy(double[][] xs, int[] ts) {
        int c = 0;
        for (int i = 0; i < xs.length; i++) if (classify(xs[i]) == ts[i]) c++;
        return (double) c / xs.length;
    }
}
