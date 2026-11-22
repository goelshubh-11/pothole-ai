package com.roadai;

import com.roadai.data.PatchDataset;
import com.roadai.nn.Activation;
import com.roadai.nn.Dense;
import com.roadai.nn.HyperParams;
import com.roadai.nn.Init;
import com.roadai.nn.Loss;
import com.roadai.nn.Mlp;
import com.roadai.nn.Neurons;
import com.roadai.nn.Optimizer;
import com.roadai.nn.Param;
import com.roadai.nn.Trainer;
import com.roadai.tensor.GradCheck;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NeuralNetTest {
    @Test void mcCullochPittsLogicGates() {
        int[][] in = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        int[] and = {0, 0, 0, 1}, or = {0, 1, 1, 1}, nand = {1, 1, 1, 0};
        for (int i = 0; i < 4; i++) {
            assertEquals(and[i], Neurons.McCullochPitts.and(2).fire(in[i]));
            assertEquals(or[i], Neurons.McCullochPitts.or(2).fire(in[i]));
            assertEquals(nand[i], Neurons.McCullochPitts.nand().fire(in[i]));
        }
        assertEquals(1, Neurons.McCullochPitts.not().fire(0));
        assertEquals(0, Neurons.McCullochPitts.not().fire(1));
    }

    @Test void mlpGradientsMatchNumerical() {
        for (Activation a : new Activation[]{Activation.SIGMOID, Activation.TANH, Activation.RELU}) {
            Mlp net = new Mlp(new int[]{6, 5, 4, 3}, a, Init.XAVIER, 0, 3);
            double[] x = {0.3, -0.2, 0.9, 0.1, -0.5, 0.7};
            net.zeroGrad();
            net.trainStepClassify(x, 2);
            for (Param p : net.params()) {
                GradCheck.Result r = GradCheck.check(p.w, p.g.clone(), () -> {
                    double[] z = net.forward(x, false);
                    return Loss.softmaxCrossEntropy(z, 2, new double[3]);
                }, 1e-6, 1000);
                assertTrue(r.passed(1e-5), a + " " + p.name + " " + r);
            }
        }
    }

    @Test void regressionGradientsMatchNumerical() {
        Mlp net = new Mlp(new int[]{3, 4, 2}, Activation.TANH, Init.XAVIER, 0, 5);
        double[] x = {0.1, 0.2, -0.3}, t = {0.5, -0.4};
        net.zeroGrad();
        net.trainStepRegress(x, t);
        for (Param p : net.params()) {
            GradCheck.Result r = GradCheck.check(p.w, p.g.clone(),
                    () -> Loss.mse(net.forward(x, false), t, new double[2]), 1e-6, 100);
            assertTrue(r.passed(1e-6), p.name + " " + r);
        }
    }

    @Test void denseInputGradient() {
        Dense d = new Dense(4, 3, Activation.SIGMOID, Init.XAVIER, new Random(2));
        double[] x = {0.5, -1, 0.25, 2};
        double[] dx = d.backward(fill(d.forward(x, false, null)));
        double[] xp = x.clone();
        GradCheck.Result r = GradCheck.check(xp, dx, () -> {
            double s = 0;
            for (double v : d.forward(xp, false, null)) s += v;
            return s;
        }, 1e-6, 10);
        assertTrue(r.passed(1e-6), r.toString());
    }

    static double[] fill(double[] y) { double[] o = new double[y.length]; java.util.Arrays.fill(o, 1); return o; }

    @Test void everyOptimizerReducesQuadraticLoss() {
        for (String name : new String[]{"sgd", "momentum", "nesterov", "adam"}) {
            Param p = new Param("w", new double[]{3, -2});
            Optimizer o = Optimizer.byName(name, name.equals("adam") ? 0.1 : 0.05);
            for (int i = 0; i < 300; i++) {
                p.g[0] = 2 * p.w[0]; p.g[1] = 2 * p.w[1];   // L = ||w||^2
                o.step(List.of(p), 1.0);
            }
            assertTrue(Math.abs(p.w[0]) < 1e-2 && Math.abs(p.w[1]) < 1e-2, name + " did not converge");
        }
    }

    @Test void mlpLearnsSyntheticPatches() {
        PatchDataset.Splits s = PatchDataset.synthesizeSplits(60, 9);
        PatchDataset.Standardizer st = PatchDataset.Standardizer.fit(s.train().x);
        HyperParams hp = HyperParams.defaults(256, 3).withEpochs(15);
        Mlp net = new Mlp(hp.layerSizes(), hp.hidden(), hp.init(), 0, 1);
        Trainer.History h = Trainer.fit(net, hp, st.apply(s.train().x), s.train().y, st.apply(s.val().x), s.val().y, null);
        assertTrue(h.trainLoss.get(h.trainLoss.size() - 1) < h.trainLoss.get(0));
        assertTrue(Trainer.accuracy(net, st.apply(s.test().x), s.test().y) > 0.6);
        assertEquals(256 * 64 + 64 + 64 * 32 + 32 + 32 * 3 + 3, net.parameterCount());
    }

    @Test void sigmoidIsStableForLargeInputs() {
        assertEquals(1.0, Activation.sigmoid(800), 1e-12);
        assertEquals(0.0, Activation.sigmoid(-800), 1e-12);
        assertEquals(0.5, Activation.sigmoid(0), 1e-12);
    }
}
