package com.roadai.learning;

import com.roadai.nn.Activation;

import java.util.Random;

/**
 * Restricted Boltzmann Machine (binary visible/hidden) trained with
 * contrastive divergence CD-1. Energy E(v,h) = -a.v - b.h - v^T W h.
 * Free energy F(v) = -a.v - sum_j log(1 + exp(b_j + v.W_j)) is used as an
 * energy-based anomaly score: trained on intact road, damaged patches
 * should get higher free energy.
 */
public final class Rbm {
    public final int nv, nh;
    public final double[] W, a, b;
    private final Random rnd;

    public Rbm(int nv, int nh, long seed) {
        this.nv = nv;
        this.nh = nh;
        rnd = new Random(seed);
        W = new double[nv * nh];
        a = new double[nv];
        b = new double[nh];
        for (int i = 0; i < W.length; i++) W[i] = rnd.nextGaussian() * 0.01;
    }

    double[] hidProb(double[] v) {
        double[] p = new double[nh];
        for (int j = 0; j < nh; j++) {
            double s = b[j];
            for (int i = 0; i < nv; i++) s += v[i] * W[i * nh + j];
            p[j] = Activation.sigmoid(s);
        }
        return p;
    }

    double[] visProb(double[] h) {
        double[] p = new double[nv];
        for (int i = 0; i < nv; i++) {
            double s = a[i];
            for (int j = 0; j < nh; j++) s += h[j] * W[i * nh + j];
            p[i] = Activation.sigmoid(s);
        }
        return p;
    }

    double[] sample(double[] p) {
        double[] s = new double[p.length];
        for (int i = 0; i < p.length; i++) s[i] = rnd.nextDouble() < p[i] ? 1 : 0;
        return s;
    }

    /** One CD-1 update on a mini-batch; returns mean reconstruction error. */
    public double cd1(double[][] batch, double lr) {
        double[] dW = new double[W.length], da = new double[nv], db = new double[nh];
        double err = 0;
        for (double[] v0 : batch) {
            double[] h0 = hidProb(v0);
            double[] v1 = visProb(sample(h0));
            double[] h1 = hidProb(v1);
            for (int i = 0; i < nv; i++) {
                for (int j = 0; j < nh; j++) dW[i * nh + j] += v0[i] * h0[j] - v1[i] * h1[j];
                da[i] += v0[i] - v1[i];
                err += (v0[i] - v1[i]) * (v0[i] - v1[i]);
            }
            for (int j = 0; j < nh; j++) db[j] += h0[j] - h1[j];
        }
        double s = lr / batch.length;
        for (int i = 0; i < W.length; i++) W[i] += s * dW[i];
        for (int i = 0; i < nv; i++) a[i] += s * da[i];
        for (int j = 0; j < nh; j++) b[j] += s * db[j];
        return err / (batch.length * nv);
    }

    public double freeEnergy(double[] v) {
        double f = 0;
        for (int i = 0; i < nv; i++) f -= a[i] * v[i];
        for (int j = 0; j < nh; j++) {
            double s = b[j];
            for (int i = 0; i < nv; i++) s += v[i] * W[i * nh + j];
            f -= s > 30 ? s : Math.log1p(Math.exp(s));
        }
        return f;
    }

    public double[] reconstruct(double[] v) { return visProb(hidProb(v)); }
}
