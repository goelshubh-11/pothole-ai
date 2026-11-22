package com.roadai.experiments;

import com.roadai.data.PatchDataset;
import com.roadai.learning.Competitive;
import com.roadai.learning.ErrorCorrection;
import com.roadai.learning.Hebbian;
import com.roadai.learning.Rbm;
import com.roadai.nn.Activation;
import com.roadai.nn.HyperParams;
import com.roadai.nn.Init;
import com.roadai.nn.Mlp;
import com.roadai.nn.Neurons;
import com.roadai.nn.Trainer;
import com.roadai.tensor.Linalg;
import com.roadai.tensor.Tensor;
import com.roadai.viz.Png;
import com.roadai.viz.Report;
import com.roadai.viz.Svg;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.logging.Logger;

/**
 * Project steps 4-6 and the activation part of step 9, all on road patches:
 * neurons, MLP baseline, optimiser comparison, ablations and classic learning rules.
 */
public final class FundamentalsStudy {
    private static final Logger LOG = Logger.getLogger(FundamentalsStudy.class.getName());

    private final Path out;
    private final Report rep;
    private final PatchDataset.Splits data;
    private final int epochs;

    public FundamentalsStudy(Path out, Report rep, PatchDataset.Splits data, int epochs) {
        this.out = out;
        this.rep = rep;
        this.data = data;
        this.epochs = epochs;
    }

    public void runAll() throws IOException {
        rep.p("Patch data source: train=" + data.train().source + " (" + data.train().size() + "), val=" + data.val().size()
                + ", test=" + data.test().size() + ". Classes: intact / pothole / crack.");
        neurons();
        Mlp best = mlpBaseline();
        optimizers();
        ablations();
        activations();
        classicRules();
        LOG.info("fundamentals done; best baseline params=" + best.parameterCount());
    }

    // ------------------------------------------------------------------ neurons
    void neurons() throws IOException {
        rep.h2("3. McCulloch-Pitts and sigmoid neurons");
        List<List<String>> rows = new ArrayList<>();
        for (int a = 0; a <= 1; a++) for (int b = 0; b <= 1; b++) {
            rows.add(List.of(a + "," + b,
                    String.valueOf(Neurons.McCullochPitts.and(2).fire(a, b)),
                    String.valueOf(Neurons.McCullochPitts.or(2).fire(a, b)),
                    String.valueOf(Neurons.McCullochPitts.nand().fire(a, b))));
        }
        rep.p("MP units: fixed +/-1 weights and threshold, no learning. AND(theta=2), OR(theta=1), NAND(w=-1,-1, theta=-1):");
        rep.table(List.of("x1,x2", "AND", "OR", "NAND"), rows);
        List<List<String>> rule = new ArrayList<>();
        for (int d = 0; d <= 1; d++) for (int ro = 0; ro <= 1; ro++) for (int rim = 0; rim <= 1; rim++)
            rule.add(List.of(String.valueOf(d), String.valueOf(ro), String.valueOf(rim), String.valueOf(Neurons.mpPotholeRule(d, ro, rim))));
        rep.p("A two-layer MP circuit encoding the inspector rule 'pothole if dark AND (rough OR rim edge)':");
        rep.table(List.of("dark", "rough", "rim", "alarm"), rule);
        rep.p("XOR cannot be produced by one MP/threshold unit (not linearly separable) - this motivates hidden layers.");

        // sigmoid neuron: pothole vs intact using the 3-D descriptor
        double[][] xs = descriptors(data.train(), 0, 1);
        int[] ts = binaryLabels(data.train(), 1);
        Neurons.SigmoidNeuron sn = new Neurons.SigmoidNeuron(3, 1);
        double[] loss = new double[200];
        for (int e = 0; e < loss.length; e++) loss[e] = sn.epoch(xs, ts, 2.0);
        double[][] xv = descriptors(data.test(), 0, 1);
        int[] tv = binaryLabels(data.test(), 1);
        int ok = 0;
        for (int i = 0; i < xv.length; i++) if ((sn.output(xv[i]) >= 0.5 ? 1 : 0) == tv[i]) ok++;
        Svg.save(Svg.line("Sigmoid neuron training (pothole vs intact)", "epoch", "BCE loss",
                List.of(new Svg.Series("loss", Svg.range(loss.length), loss)), false), out.resolve("sigmoid_neuron_loss.svg"));
        rep.p(String.format("Sigmoid neuron y = sigma(w.x+b) on [darkness, edge energy, min-intensity] descriptors, batch GD "
                + "with dL/dz = y - t: test accuracy %.3f, learned w = [%.2f, %.2f, %.2f], b = %.2f.",
                (double) ok / xv.length, sn.w[0], sn.w[1], sn.w[2], sn.b));
        rep.img("sigmoid_neuron_loss.svg", "Sigmoid neuron loss curve");
    }

    // ------------------------------------------------------------------ MLP baseline
    Mlp mlpBaseline() throws IOException {
        rep.h2("4. Multilayer feed-forward baseline (backpropagation)");
        HyperParams hp = HyperParams.defaults(PatchDataset.DIM, PatchDataset.CLASSES).withEpochs(epochs);
        Prepared p = prepare(hp.standardize());
        Mlp net = new Mlp(hp.layerSizes(), hp.hidden(), hp.init(), hp.dropout(), hp.seed());
        Trainer.History h = Trainer.fit(net, hp, p.xtr, data.train().y, p.xva, data.val().y, null);
        h.testAcc = Trainer.accuracy(net, p.xte, data.test().y);
        rep.p("Parameters are learned by backprop; hyperparameters are fixed before training. Both are tracked:");
        List<List<String>> prow = new ArrayList<>();
        net.parameterTable().forEach((k, v) -> prow.add(List.of(k, String.valueOf(v))));
        prow.add(List.of("TOTAL learnable parameters", String.valueOf(net.parameterCount())));
        rep.table(List.of("parameter block", "count"), prow);
        rep.kv(hp.table());
        Svg.save(Svg.line("MLP baseline learning curves", "epoch", "accuracy", List.of(
                new Svg.Series("train acc", Svg.range(h.trainAcc.size()), Svg.toArray(h.trainAcc)),
                new Svg.Series("val acc", Svg.range(h.valAcc.size()), Svg.toArray(h.valAcc))), false), out.resolve("mlp_curves.svg"));
        int[][] cm = Trainer.confusion(net, p.xte, data.test().y, PatchDataset.CLASSES);
        Svg.save(Svg.matrix("MLP baseline confusion (test)", PatchDataset.NAMES, cm), out.resolve("mlp_confusion.svg"));
        rep.p(String.format("Test accuracy %.3f (best val %.3f) in %d ms.", h.testAcc, h.bestValAcc(), h.millis));
        rep.img("mlp_curves.svg", "Train/val accuracy");
        rep.img("mlp_confusion.svg", "Test confusion matrix");
        // first-layer weights as images: what did the hidden units learn?
        double[][] wt = new double[16][];
        for (int i = 0; i < 16; i++) {
            wt[i] = new double[256];
            System.arraycopy(net.layers.get(0).W.w, i * 256, wt[i], 0, 256);
        }
        Png.save(Png.grid(wt, 16, 8, 4, false, null), out.resolve("mlp_first_layer_weights.png"));
        rep.img("mlp_first_layer_weights.png", "First 16 hidden-unit weight vectors reshaped to 16x16 (learned detectors)");
        return net;
    }

    // ------------------------------------------------------------------ optimisers
    void optimizers() throws IOException {
        rep.h2("5a. Optimiser comparison: batch GD vs SGD vs Momentum vs Nesterov");
        HyperParams base = HyperParams.defaults(PatchDataset.DIM, PatchDataset.CLASSES).withEpochs(epochs);
        Prepared p = prepare(true);
        String[][] cfg = {{"gd", "0.1", "0"}, {"sgd", "0.01", "16"}, {"momentum", "0.01", "16"}, {"nesterov", "0.01", "16"}};
        String[] names = {"Batch GD (full batch)", "SGD (batch 16)", "Momentum 0.9", "Nesterov 0.9"};
        List<Svg.Series> curves = new ArrayList<>();
        List<List<String>> rows = new ArrayList<>();
        for (int i = 0; i < cfg.length; i++) {
            HyperParams hp = base.withOptimizer(cfg[i][0], Double.parseDouble(cfg[i][1]), Integer.parseInt(cfg[i][2]));
            Mlp net = new Mlp(hp.layerSizes(), hp.hidden(), hp.init(), 0, hp.seed());
            Trainer.History h = Trainer.fit(net, hp, p.xtr, data.train().y, p.xva, data.val().y, null);
            double te = Trainer.accuracy(net, p.xte, data.test().y);
            curves.add(new Svg.Series(names[i], Svg.range(h.trainLoss.size()), Svg.toArray(h.trainLoss)));
            rows.add(List.of(names[i], cfg[i][1], String.format("%.4f", h.trainLoss.get(h.trainLoss.size() - 1)),
                    String.format("%.3f", h.bestValAcc()), String.format("%.3f", te), h.millis + " ms"));
        }
        Svg.save(Svg.line("Training loss by optimiser", "epoch", "cross-entropy", curves, true), out.resolve("optimizers.svg"));
        rep.table(List.of("optimiser", "lr", "final train loss", "best val acc", "test acc", "time"), rows);
        rep.img("optimizers.svg", "Loss curves (log scale). Momentum/Nesterov accumulate velocity and converge faster than plain SGD at the same lr.");
    }

    // ------------------------------------------------------------------ ablations
    void ablations() throws IOException {
        rep.h2("5b. Ablations: initialisation, normalisation, regularisation, augmentation");
        HyperParams base = HyperParams.defaults(PatchDataset.DIM, PatchDataset.CLASSES).withEpochs(epochs);
        // small-data regime makes overfitting visible
        PatchDataset small = data.train().subsample(20, 5);
        List<List<String>> rows = new ArrayList<>();
        record Run(String name, HyperParams hp, boolean smallData) {}
        List<Run> runs = List.of(
                new Run("baseline (He init, standardised, L2=1e-4)", base, false),
                new Run("init = ZERO", base.withInit(Init.ZERO), false),
                new Run("init = SMALL_RANDOM (0.01)", base.withInit(Init.SMALL_RANDOM), false),
                new Run("init = XAVIER", base.withInit(Init.XAVIER), false),
                new Run("no input standardisation", base.withStandardize(false), false),
                new Run("small data (20/class), no regularisation", base.withRegularization(0, 0).withEpochs(epochs * 2), true),
                new Run("small data + L2 1e-3 + dropout 0.3", base.withRegularization(1e-3, 0.3).withEpochs(epochs * 2), true),
                new Run("small data + augmentation", base.withRegularization(0, 0).withAugment(true).withEpochs(epochs * 2), true),
                new Run("small data + L2 + dropout + augmentation", base.withRegularization(1e-3, 0.3).withAugment(true).withEpochs(epochs * 2), true));
        double[] gaps = new double[runs.size()];
        String[] labels = new String[runs.size()];
        int k = 0;
        for (Run r : runs) {
            PatchDataset tr = r.smallData() ? small : data.train();
            Prepared p = prepare(r.hp().standardize(), tr);
            Mlp net = new Mlp(r.hp().layerSizes(), r.hp().hidden(), r.hp().init(), r.hp().dropout(), r.hp().seed());
            Trainer.History h = Trainer.fit(net, r.hp(), p.xtr, tr.y, p.xva, data.val().y,
                    (x, rnd) -> p.standardizeOne(PatchDataset.augment(p.unstandardizeOne(x), rnd)));
            double te = Trainer.accuracy(net, p.xte, data.test().y);
            rows.add(List.of(r.name(), String.valueOf(tr.size()), String.format("%.3f", h.finalTrainAcc()),
                    String.format("%.3f", h.finalValAcc()), String.format("%.3f", te), String.format("%+.3f", h.generalizationGap())));
            gaps[k] = h.generalizationGap();
            labels[k] = "R" + (k + 1);
            k++;
        }
        rep.table(List.of("configuration", "train n", "train acc", "val acc", "test acc", "gap (train-val)"), rows);
        Svg.save(Svg.bar("Generalisation gap per ablation run (R1..R" + runs.size() + ")", "train acc - val acc", labels, gaps),
                out.resolve("ablation_gap.svg"));
        rep.img("ablation_gap.svg", "Generalisation gap; R6-R9 show how L2/dropout/augmentation shrink overfitting on 20 samples/class.");
        rep.p("Zero init leaves all hidden units identical (symmetry is never broken), so the network behaves like a single unit.");
    }

    // ------------------------------------------------------------------ activations
    void activations() throws IOException {
        rep.h2("9a. Step vs sigmoid vs tanh (vs ReLU)");
        int n = 201;
        double[] z = new double[n];
        double[][] f = new double[3][n], df = new double[3][n];
        Activation[] acts = {Activation.STEP, Activation.SIGMOID, Activation.TANH};
        for (int i = 0; i < n; i++) {
            z[i] = -5 + 10.0 * i / (n - 1);
            for (int a = 0; a < 3; a++) {
                f[a][i] = acts[a].f(z[i]);
                df[a][i] = acts[a].df(z[i], f[a][i]);
            }
        }
        List<Svg.Series> fs = new ArrayList<>(), ds = new ArrayList<>();
        for (int a = 0; a < 3; a++) {
            fs.add(new Svg.Series(acts[a].name(), z, f[a]));
            ds.add(new Svg.Series(acts[a].name() + "'", z, df[a]));
        }
        Svg.save(Svg.line("Activation functions", "z", "f(z)", fs, false), out.resolve("activations.svg"));
        Svg.save(Svg.line("Activation derivatives", "z", "f'(z)", ds, false), out.resolve("activation_derivs.svg"));
        rep.img("activations.svg", "step / sigmoid / tanh");
        rep.img("activation_derivs.svg", "Derivatives: step is 0 almost everywhere (no gradient signal); sigmoid peaks at 0.25, tanh at 1.0");

        HyperParams base = HyperParams.defaults(PatchDataset.DIM, PatchDataset.CLASSES).withEpochs(epochs).withInit(Init.XAVIER);
        Prepared p = prepare(true);
        List<Svg.Series> curves = new ArrayList<>();
        List<List<String>> rows = new ArrayList<>();
        for (Activation a : new Activation[]{Activation.STEP, Activation.SIGMOID, Activation.TANH, Activation.RELU}) {
            HyperParams hp = base.withHidden(a);
            Mlp net = new Mlp(hp.layerSizes(), a, hp.init(), 0, hp.seed());
            Trainer.History h = Trainer.fit(net, hp, p.xtr, data.train().y, p.xva, data.val().y, null);
            curves.add(new Svg.Series(a.name(), Svg.range(h.valAcc.size()), Svg.toArray(h.valAcc)));
            rows.add(List.of(a.name(), String.format("%.3f", h.bestValAcc()),
                    String.format("%.3f", Trainer.accuracy(net, p.xte, data.test().y))));
        }
        Svg.save(Svg.line("Validation accuracy by hidden activation", "epoch", "val acc", curves, false), out.resolve("activation_training.svg"));
        rep.table(List.of("hidden activation", "best val acc", "test acc"), rows);
        rep.img("activation_training.svg", "With STEP hidden units only the output layer learns (hidden gradients are 0).");
    }

    // ------------------------------------------------------------------ classic rules
    void classicRules() throws IOException {
        rep.h2("6. Hebbian, modified Hebbian (Oja), competitive, error-correction and Boltzmann learning");
        double[][] desc = descriptors(data.train(), -1, -1);
        int[] lab = data.train().y;
        // centre descriptors
        double[] mu = new double[desc[0].length];
        for (double[] d : desc) for (int j = 0; j < mu.length; j++) mu[j] += d[j] / desc.length;
        double[][] xc = new double[desc.length][];
        for (int i = 0; i < desc.length; i++) {
            xc[i] = new double[mu.length];
            for (int j = 0; j < mu.length; j++) xc[i][j] = (desc[i][j] - mu[j]) * 5;
        }
        Tensor cov = Linalg.covariance(xc);
        double[] pc1 = Linalg.powerIteration(cov, 500);
        Hebbian hebb = new Hebbian(3, 0.01, false, 1), oja = new Hebbian(3, 0.01, true, 1);
        int steps = 3000;
        double[] hn = new double[steps / 30], on = new double[steps / 30], oa = new double[steps / 30];
        Random r = new Random(4);
        for (int t = 0; t < steps; t++) {
            double[] x = xc[r.nextInt(xc.length)];
            if (hebb.norm() < 1e6) hebb.update(x);
            oja.update(x);
            if (t % 30 == 0) { hn[t / 30] = hebb.norm(); on[t / 30] = oja.norm(); oa[t / 30] = oja.alignment(pc1); }
        }
        double[] ts = new double[hn.length];
        for (int i = 0; i < ts.length; i++) ts[i] = i * 30;
        Svg.save(Svg.line("Weight norm: plain Hebb vs Oja", "step", "||w||", List.of(
                new Svg.Series("Hebb", ts, hn), new Svg.Series("Oja", ts, on)), true), out.resolve("hebb_norm.svg"));
        Svg.save(Svg.line("Oja weight alignment with first principal component", "step", "|cos(w, PC1)|",
                List.of(new Svg.Series("Oja", ts, oa)), false), out.resolve("oja_alignment.svg"));
        rep.p(String.format("Plain Hebb dw = eta*y*x: ||w|| grows to %.3g (unstable). Oja dw = eta*y*(x - y*w): ||w|| -> %.3f and "
                + "|cos(w, PC1)| = %.4f, i.e. it performs online PCA (PC1 from power iteration on the covariance).",
                hebb.norm(), oja.norm(), oja.alignment(pc1)));
        rep.img("hebb_norm.svg", "Hebbian growth vs Oja normalisation");
        rep.img("oja_alignment.svg", "Oja converges to PC1");

        Competitive comp = new Competitive(3, xc, 0.05, 2);
        for (int ep = 0; ep < 20; ep++) for (double[] x : xc) comp.update(x);
        rep.p(String.format("Competitive (winner-take-all, 3 prototypes, unsupervised): cluster purity vs true labels = %.3f "
                + "(chance = %.3f).", comp.purity(xc, lab, 3), 1.0 / 3));
        List<Svg.Series> sc = new ArrayList<>();
        for (int c = 0; c < 3; c++) {
            List<Double> xx = new ArrayList<>(), yy = new ArrayList<>();
            for (int i = 0; i < xc.length; i++) if (lab[i] == c) { xx.add(xc[i][0]); yy.add(xc[i][1]); }
            sc.add(new Svg.Series(PatchDataset.NAMES[c], Svg.toArray(xx), Svg.toArray(yy)));
        }
        double[] px = new double[3], py = new double[3];
        for (int i = 0; i < 3; i++) { px[i] = comp.protos[i][0]; py[i] = comp.protos[i][1]; }
        sc.add(new Svg.Series("prototypes", px, py));
        Svg.save(Svg.scatter("Descriptors (darkness, edge energy) and competitive prototypes", "darkness", "edge energy", sc),
                out.resolve("competitive.svg"));
        rep.img("competitive.svg", "Competitive-learning prototypes over the patch descriptor space");

        // error correction on pothole-vs-intact
        double[][] bx = descriptors(data.train(), 0, 1);
        int[] bt = binaryLabels(data.train(), 1);
        double[][] bxt = descriptors(data.test(), 0, 1);
        int[] btt = binaryLabels(data.test(), 1);
        ErrorCorrection perc = new ErrorCorrection(3, 0.1, false), lms = new ErrorCorrection(3, 0.05, true);
        double[] pe = new double[30], le = new double[30];
        for (int ep = 0; ep < 30; ep++) {
            for (int i = 0; i < bx.length; i++) { pe[ep] += perc.update(bx[i], bt[i]); le[ep] += lms.update(bx[i], bt[i]); }
            pe[ep] /= bx.length; le[ep] /= bx.length;
        }
        Svg.save(Svg.line("Error-correction learning", "epoch", "error", List.of(
                new Svg.Series("perceptron (misclass. rate)", Svg.range(30), pe),
                new Svg.Series("Widrow-Hoff LMS (MSE)", Svg.range(30), le)), false), out.resolve("error_correction.svg"));
        rep.p(String.format("Error-correction rules on pothole-vs-intact descriptors: perceptron test acc %.3f, LMS/delta test acc %.3f.",
                perc.accuracy(bxt, btt), lms.accuracy(bxt, btt)));
        rep.img("error_correction.svg", "Perceptron and delta-rule error per epoch");

        // RBM energy-based anomaly detection: train on intact patches only
        List<double[]> intact = new ArrayList<>();
        for (int i = 0; i < data.train().size(); i++) if (data.train().y[i] == 0) intact.add(binarize(data.train().x[i]));
        Rbm rbm = new Rbm(PatchDataset.DIM, 32, 3);
        double[] recErr = new double[30];
        Random rb = new Random(8);
        for (int ep = 0; ep < recErr.length; ep++) {
            java.util.Collections.shuffle(intact, rb);
            double e = 0;
            int nb = 0;
            for (int s = 0; s + 16 <= intact.size(); s += 16) { e += rbm.cd1(intact.subList(s, s + 16).toArray(new double[0][]), 0.05); nb++; }
            recErr[ep] = e / Math.max(1, nb);
        }
        double[] scores = new double[data.test().size()];
        int[] anomalous = new int[scores.length];
        double[] meanF = new double[3];
        int[] cnt = new int[3];
        for (int i = 0; i < scores.length; i++) {
            scores[i] = rbm.freeEnergy(binarize(data.test().x[i]));
            anomalous[i] = data.test().y[i] == 0 ? 0 : 1;
            meanF[data.test().y[i]] += scores[i];
            cnt[data.test().y[i]]++;
        }
        for (int c = 0; c < 3; c++) meanF[c] /= Math.max(1, cnt[c]);
        double auc = auroc(scores, anomalous);
        Svg.save(Svg.line("RBM (CD-1) reconstruction error on intact road", "epoch", "MSE", List.of(
                new Svg.Series("recon error", Svg.range(recErr.length), recErr)), false), out.resolve("rbm_training.svg"));
        rep.p(String.format("RBM 256-32 trained by CD-1 on intact road only. Mean free energy F(v): intact %.1f, pothole %.1f, crack %.1f. "
                + "Using F(v) as a damage score gives AUROC = %.3f - an energy-based detector that needs no damage labels.",
                meanF[0], meanF[1], meanF[2], auc));
        rep.img("rbm_training.svg", "RBM training");
    }

    // ------------------------------------------------------------------ helpers
    record Prepared(double[][] xtr, double[][] xva, double[][] xte, PatchDataset.Standardizer st) {
        double[] standardizeOne(double[] x) {
            if (st == null) return x;
            return st.apply(new double[][]{x})[0];
        }
        double[] unstandardizeOne(double[] x) {
            if (st == null) return x;
            double[] o = new double[x.length];
            for (int i = 0; i < x.length; i++) o[i] = x[i] * st.sd()[i] + st.mu()[i];
            return o;
        }
    }

    Prepared prepare(boolean standardize) { return prepare(standardize, data.train()); }

    Prepared prepare(boolean standardize, PatchDataset train) {
        if (!standardize) return new Prepared(train.x, data.val().x, data.test().x, null);
        PatchDataset.Standardizer st = PatchDataset.Standardizer.fit(train.x); // fit on train only
        return new Prepared(st.apply(train.x), st.apply(data.val().x), st.apply(data.test().x), st);
    }

    static double[][] descriptors(PatchDataset ds, int c0, int c1) {
        List<double[]> o = new ArrayList<>();
        for (int i = 0; i < ds.size(); i++)
            if (c0 < 0 || ds.y[i] == c0 || ds.y[i] == c1) o.add(PatchDataset.descriptor(ds.x[i]));
        return o.toArray(new double[0][]);
    }

    static int[] binaryLabels(PatchDataset ds, int positive) {
        List<Integer> o = new ArrayList<>();
        for (int i = 0; i < ds.size(); i++) if (ds.y[i] == 0 || ds.y[i] == positive) o.add(ds.y[i] == positive ? 1 : 0);
        return o.stream().mapToInt(Integer::intValue).toArray();
    }

    /** Binarise around the patch mean (dark pixels -> 1). */
    static double[] binarize(double[] p) {
        double m = 0;
        for (double v : p) m += v;
        m /= p.length;
        double[] b = new double[p.length];
        for (int i = 0; i < p.length; i++) b[i] = p[i] < m - 0.08 ? 1 : 0;
        return b;
    }

    public static double auroc(double[] score, int[] label) {
        long pos = 0, neg = 0;
        double s = 0;
        for (int i = 0; i < score.length; i++) for (int j = 0; j < score.length; j++) {
            if (label[i] == 1 && label[j] == 0) {
                s += score[i] > score[j] ? 1 : score[i] == score[j] ? 0.5 : 0;
            }
        }
        for (int l : label) if (l == 1) pos++; else neg++;
        return pos * neg == 0 ? Double.NaN : s / (pos * neg);
    }
}
