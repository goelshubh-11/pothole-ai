package com.roadai.tensor;

import java.util.function.Supplier;

/**
 * Numerical gradient checking by central differences:
 * dL/dw_i ~ (L(w_i + h) - L(w_i - h)) / 2h, compared to the analytic gradient
 * with the relative error |a - n| / max(|a| + |n|, eps).
 */
public final class GradCheck {
    private GradCheck() {}

    public record Result(double maxRelError, double maxAbsError, int checked, int worstIndex) {
        public boolean passed(double tol) { return maxRelError < tol; }
        @Override public String toString() {
            return String.format("checked=%d  maxRelErr=%.3e  maxAbsErr=%.3e  worstIdx=%d",
                    checked, maxRelError, maxAbsError, worstIndex);
        }
    }

    /**
     * @param params    parameter array that `loss` reads (perturbed in place, restored after)
     * @param analytic  analytic gradient for the same parameters
     * @param loss      recomputes the scalar loss from the current params
     * @param maxChecks check at most this many evenly-spaced coordinates
     */
    public static Result check(double[] params, double[] analytic, Supplier<Double> loss, double h, int maxChecks) {
        int stride = Math.max(1, params.length / Math.max(1, maxChecks));
        double maxRel = 0, maxAbs = 0;
        int worst = -1, n = 0;
        for (int i = 0; i < params.length; i += stride) {
            double orig = params[i];
            params[i] = orig + h;
            double lp = loss.get();
            params[i] = orig - h;
            double lm = loss.get();
            params[i] = orig;
            double num = (lp - lm) / (2 * h);
            double abs = Math.abs(num - analytic[i]);
            double rel = abs / Math.max(Math.abs(num) + Math.abs(analytic[i]), 1e-8);
            if (Math.abs(num) + Math.abs(analytic[i]) < 1e-12) rel = 0; // both exactly ~0 (e.g. dead ReLU)
            if (rel > maxRel) { maxRel = rel; worst = i; }
            maxAbs = Math.max(maxAbs, abs);
            n++;
        }
        return new Result(maxRel, maxAbs, n, worst);
    }
}
