package com.roadai.nn;

import java.util.Random;

/** Single-neuron models: McCulloch-Pitts threshold logic unit and a trainable sigmoid neuron. */
public final class Neurons {
    private Neurons() {}

    /**
     * McCulloch-Pitts neuron (1943): binary inputs, fixed weights (+1 excitatory,
     * -1 inhibitory) and a threshold theta. Output 1 iff sum(w_i x_i) >= theta.
     */
    public record McCullochPitts(int[] weights, int threshold) {
        public int fire(int... x) {
            int s = 0;
            for (int i = 0; i < x.length; i++) s += weights[i] * x[i];
            return s >= threshold ? 1 : 0;
        }
        public static McCullochPitts and(int n) { return new McCullochPitts(ones(n), n); }
        public static McCullochPitts or(int n) { return new McCullochPitts(ones(n), 1); }
        public static McCullochPitts not() { return new McCullochPitts(new int[]{-1}, 0); }
        public static McCullochPitts nand() { return new McCullochPitts(new int[]{-1, -1}, -1); }
        private static int[] ones(int n) { int[] w = new int[n]; java.util.Arrays.fill(w, 1); return w; }
    }

    /**
     * Pothole alarm built only from MP units: fire if (dark AND rough) OR (dark AND rimEdge),
     * i.e. a 2-layer threshold-logic circuit.
     */
    public static int mpPotholeRule(int dark, int rough, int rimEdge) {
        McCullochPitts and2 = McCullochPitts.and(2);
        McCullochPitts or2 = McCullochPitts.or(2);
        return or2.fire(and2.fire(dark, rough), and2.fire(dark, rimEdge));
    }

    /** Logistic (sigmoid) neuron y = sigma(w.x + b) trained with gradient descent on BCE. */
    public static final class SigmoidNeuron {
        public final double[] w;
        public double b;

        public SigmoidNeuron(int n, long seed) {
            Random r = new Random(seed);
            w = new double[n];
            for (int i = 0; i < n; i++) w[i] = r.nextGaussian() * 0.1;
        }

        public double output(double[] x) {
            double z = b;
            for (int i = 0; i < w.length; i++) z += w[i] * x[i];
            return Activation.sigmoid(z);
        }

        /** One epoch of batch gradient descent; returns mean BCE loss. dL/dz = y - t for sigmoid+BCE. */
        public double epoch(double[][] xs, int[] ts, double lr) {
            double[] gw = new double[w.length];
            double gb = 0, loss = 0;
            for (int n = 0; n < xs.length; n++) {
                double y = output(xs[n]);
                double p = Math.min(Math.max(y, 1e-12), 1 - 1e-12);
                loss += -(ts[n] * Math.log(p) + (1 - ts[n]) * Math.log(1 - p));
                double dz = y - ts[n];
                for (int i = 0; i < w.length; i++) gw[i] += dz * xs[n][i];
                gb += dz;
            }
            for (int i = 0; i < w.length; i++) w[i] -= lr * gw[i] / xs.length;
            b -= lr * gb / xs.length;
            return loss / xs.length;
        }
    }
}
