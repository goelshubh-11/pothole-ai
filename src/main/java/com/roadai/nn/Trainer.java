package com.roadai.nn;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.BiFunction;

/** Mini-batch training loop for {@link Mlp} classifiers with history tracking. */
public final class Trainer {

    public static final class History {
        public final List<Double> trainLoss = new ArrayList<>();
        public final List<Double> trainAcc = new ArrayList<>();
        public final List<Double> valAcc = new ArrayList<>();
        public double testAcc = Double.NaN;
        public long millis;
        public double finalTrainAcc() { return trainAcc.isEmpty() ? Double.NaN : trainAcc.get(trainAcc.size() - 1); }
        public double finalValAcc() { return valAcc.isEmpty() ? Double.NaN : valAcc.get(valAcc.size() - 1); }
        public double bestValAcc() { return valAcc.stream().mapToDouble(d -> d).max().orElse(Double.NaN); }
        public double generalizationGap() { return finalTrainAcc() - finalValAcc(); }
    }

    /**
     * @param augment optional (x, rnd) -> augmented copy of x, applied to training samples only
     */
    public static History fit(Mlp net, HyperParams hp, double[][] xTr, int[] yTr, double[][] xVal, int[] yVal,
                              BiFunction<double[], Random, double[]> augment) {
        Optimizer opt = Optimizer.byName(hp.optimizer(), hp.learningRate());
        Random rnd = new Random(hp.seed() + 7);
        History h = new History();
        long t0 = System.currentTimeMillis();
        int n = xTr.length;
        int bs = hp.batchSize() <= 0 ? n : Math.min(hp.batchSize(), n);
        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        for (int ep = 0; ep < hp.epochs(); ep++) {
            shuffle(order, rnd);
            double lossSum = 0;
            for (int start = 0; start < n; start += bs) {
                int end = Math.min(n, start + bs);
                net.zeroGrad();
                for (int k = start; k < end; k++) {
                    double[] x = xTr[order[k]];
                    if (hp.augment() && augment != null) x = augment.apply(x, rnd);
                    lossSum += net.trainStepClassify(x, yTr[order[k]]);
                }
                double scale = 1.0 / (end - start);
                // L2 gradient is added already scaled so that it is not divided by the batch size
                if (hp.l2() > 0) {
                    for (Dense d : net.layers)
                        for (int i = 0; i < d.W.w.length; i++) d.W.g[i] += hp.l2() * d.W.w[i] * (end - start);
                }
                opt.step(net.params(), scale);
            }
            h.trainLoss.add(lossSum / n);
            h.trainAcc.add(accuracy(net, xTr, yTr));
            if (xVal != null) h.valAcc.add(accuracy(net, xVal, yVal));
        }
        h.millis = System.currentTimeMillis() - t0;
        return h;
    }

    public static double accuracy(Mlp net, double[][] x, int[] y) {
        if (x == null || x.length == 0) return Double.NaN;
        int c = 0;
        for (int i = 0; i < x.length; i++) if (net.predict(x[i]) == y[i]) c++;
        return (double) c / x.length;
    }

    public static int[][] confusion(Mlp net, double[][] x, int[] y, int classes) {
        int[][] m = new int[classes][classes];
        for (int i = 0; i < x.length; i++) m[y[i]][net.predict(x[i])]++;
        return m;
    }

    static void shuffle(int[] a, Random r) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = r.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
}
