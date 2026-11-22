package com.roadai;

import com.roadai.learning.Competitive;
import com.roadai.learning.ErrorCorrection;
import com.roadai.learning.Hebbian;
import com.roadai.learning.Rbm;
import com.roadai.tensor.Linalg;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

class LearningRulesTest {
    static double[][] correlated(int n, long seed) {
        Random r = new Random(seed);
        double[][] x = new double[n][];
        for (int i = 0; i < n; i++) {
            double a = r.nextGaussian() * 2, b = r.nextGaussian() * 0.3;
            x[i] = new double[]{a + b, a - b};   // principal direction ~ (1,1)/sqrt2
        }
        return x;
    }

    @Test void ojaConvergesToFirstPrincipalComponentWhileHebbDiverges() {
        double[][] x = correlated(2000, 1);
        double[] pc1 = Linalg.powerIteration(Linalg.covariance(x), 200);
        Hebbian oja = new Hebbian(2, 0.005, true, 2), hebb = new Hebbian(2, 0.005, false, 2);
        for (double[] v : x) { oja.update(v); if (hebb.norm() < 1e9) hebb.update(v); }
        assertTrue(oja.alignment(pc1) > 0.99);
        assertTrue(Math.abs(oja.norm() - 1) < 0.1);
        assertTrue(hebb.norm() > 10);
    }

    @Test void perceptronAndLmsSeparateLinearData() {
        Random r = new Random(3);
        double[][] x = new double[400][];
        int[] t = new int[400];
        for (int i = 0; i < 400; i++) {
            x[i] = new double[]{r.nextDouble(), r.nextDouble()};
            t[i] = x[i][0] + x[i][1] > 1 ? 1 : 0;
        }
        ErrorCorrection p = new ErrorCorrection(2, 0.1, false), l = new ErrorCorrection(2, 0.05, true);
        for (int ep = 0; ep < 50; ep++) for (int i = 0; i < 400; i++) { p.update(x[i], t[i]); l.update(x[i], t[i]); }
        assertTrue(p.accuracy(x, t) > 0.95);
        assertTrue(l.accuracy(x, t) > 0.9);
    }

    @Test void competitiveFindsTwoClusters() {
        Random r = new Random(4);
        double[][] x = new double[400][];
        int[] lab = new int[400];
        for (int i = 0; i < 400; i++) {
            lab[i] = i % 2;
            x[i] = new double[]{lab[i] * 5 + r.nextGaussian() * 0.5, r.nextGaussian() * 0.5};
        }
        Competitive c = new Competitive(2, new double[][]{{0, 0}, {5, 0}}, 0.05, 1);
        for (int ep = 0; ep < 5; ep++) for (double[] v : x) c.update(v);
        assertTrue(c.purity(x, lab, 2) > 0.95);
    }

    @Test void rbmReconstructionErrorDecreases() {
        Random r = new Random(5);
        double[][] data = new double[64][16];
        for (double[] v : data) { int k = r.nextInt(2); for (int i = 0; i < 16; i++) v[i] = (i < 8) == (k == 0) ? 1 : 0; }
        Rbm rbm = new Rbm(16, 4, 1);
        double first = rbm.cd1(data, 0.1), last = first;
        for (int i = 0; i < 300; i++) last = rbm.cd1(data, 0.1);
        assertTrue(last < first * 0.5, first + " -> " + last);
        double[] noise = new double[16];
        for (int i = 0; i < 16; i++) noise[i] = i % 2;
        assertTrue(rbm.freeEnergy(data[0]) < rbm.freeEnergy(noise), "training pattern should have lower energy");
    }
}
