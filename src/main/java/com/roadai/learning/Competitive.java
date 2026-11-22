package com.roadai.learning;

import java.util.Random;

/**
 * Competitive (winner-take-all) learning: only the prototype closest to the input
 * moves towards it, dw_winner = eta (x - w_winner). Unsupervised clustering of
 * road-patch descriptors into damage-like groups.
 */
public final class Competitive {
    public final double[][] protos;
    public final double eta;

    public Competitive(int k, double[][] data, double eta, long seed) {
        Random r = new Random(seed);
        protos = new double[k][];
        for (int i = 0; i < k; i++) protos[i] = data[r.nextInt(data.length)].clone();
        this.eta = eta;
    }

    public int winner(double[] x) {
        int best = 0;
        double bd = Double.MAX_VALUE;
        for (int i = 0; i < protos.length; i++) {
            double d = 0;
            for (int j = 0; j < x.length; j++) { double t = x[j] - protos[i][j]; d += t * t; }
            if (d < bd) { bd = d; best = i; }
        }
        return best;
    }

    public void update(double[] x) {
        double[] w = protos[winner(x)];
        for (int j = 0; j < x.length; j++) w[j] += eta * (x[j] - w[j]);
    }

    /** Cluster purity w.r.t. known labels (each cluster votes its majority label). */
    public double purity(double[][] xs, int[] labels, int classes) {
        int[][] counts = new int[protos.length][classes];
        for (int i = 0; i < xs.length; i++) counts[winner(xs[i])][labels[i]]++;
        int ok = 0;
        for (int[] c : counts) { int mx = 0; for (int v : c) mx = Math.max(mx, v); ok += mx; }
        return (double) ok / xs.length;
    }
}
