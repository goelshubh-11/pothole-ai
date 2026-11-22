package com.roadai.nn;

import java.util.List;

/**
 * Gradient-based optimisers. Batch GD and SGD share the same update rule;
 * they differ only in how many samples are averaged into the gradient
 * (handled by {@link Trainer} through the batch size).
 */
public interface Optimizer {
    void step(List<Param> params, double gradScale);
    String name();

    static Optimizer byName(String name, double lr) {
        return switch (name.toLowerCase()) {
            case "gd", "batchgd", "sgd" -> new Sgd(lr);
            case "momentum" -> new Momentum(lr, 0.9);
            case "nesterov" -> new Nesterov(lr, 0.9);
            case "adam" -> new Adam(lr);
            default -> throw new IllegalArgumentException("unknown optimizer " + name);
        };
    }

    /** w <- w - lr * g */
    final class Sgd implements Optimizer {
        final double lr;
        public Sgd(double lr) { this.lr = lr; }
        public void step(List<Param> ps, double s) {
            for (Param p : ps) for (int i = 0; i < p.w.length; i++) p.w[i] -= lr * p.g[i] * s;
        }
        public String name() { return "SGD"; }
    }

    /** Classical (heavy-ball) momentum: v <- mu v - lr g ; w <- w + v */
    final class Momentum implements Optimizer {
        final double lr, mu;
        public Momentum(double lr, double mu) { this.lr = lr; this.mu = mu; }
        public void step(List<Param> ps, double s) {
            for (Param p : ps) {
                if (p.m == null) p.m = new double[p.w.length];
                for (int i = 0; i < p.w.length; i++) {
                    p.m[i] = mu * p.m[i] - lr * p.g[i] * s;
                    p.w[i] += p.m[i];
                }
            }
        }
        public String name() { return "Momentum"; }
    }

    /**
     * Nesterov accelerated gradient in the "look-ahead" reformulation
     * (Sutskever et al. 2013 / Bengio et al. 2012):
     * v_new = mu v - lr g ; w <- w - mu v + (1 + mu) v_new.
     */
    final class Nesterov implements Optimizer {
        final double lr, mu;
        public Nesterov(double lr, double mu) { this.lr = lr; this.mu = mu; }
        public void step(List<Param> ps, double s) {
            for (Param p : ps) {
                if (p.m == null) p.m = new double[p.w.length];
                for (int i = 0; i < p.w.length; i++) {
                    double vPrev = p.m[i];
                    p.m[i] = mu * p.m[i] - lr * p.g[i] * s;
                    p.w[i] += -mu * vPrev + (1 + mu) * p.m[i];
                }
            }
        }
        public String name() { return "Nesterov"; }
    }

    final class Adam implements Optimizer {
        final double lr, b1 = 0.9, b2 = 0.999, eps = 1e-8;
        int t = 0;
        public Adam(double lr) { this.lr = lr; }
        public void step(List<Param> ps, double s) {
            t++;
            double c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
            for (Param p : ps) {
                if (p.m == null) p.m = new double[p.w.length];
                if (p.v == null) p.v = new double[p.w.length];
                for (int i = 0; i < p.w.length; i++) {
                    double g = p.g[i] * s;
                    p.m[i] = b1 * p.m[i] + (1 - b1) * g;
                    p.v[i] = b2 * p.v[i] + (1 - b2) * g * g;
                    p.w[i] -= lr * (p.m[i] / c1) / (Math.sqrt(p.v[i] / c2) + eps);
                }
            }
        }
        public String name() { return "Adam"; }
    }
}
