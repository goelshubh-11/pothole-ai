package com.roadai.nn;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Multilayer feed-forward network with hand-written backpropagation.
 * Output layer is LINEAR; classification uses softmax cross-entropy on its logits.
 */
public final class Mlp {
    public final List<Dense> layers = new ArrayList<>();
    public final int[] sizes;
    private final Random rnd;

    /**
     * @param sizes  layer widths, e.g. {256, 64, 4}
     * @param hidden activation of hidden layers
     */
    public Mlp(int[] sizes, Activation hidden, Init init, double dropout, long seed) {
        this.sizes = sizes.clone();
        this.rnd = new Random(seed);
        for (int i = 0; i + 1 < sizes.length; i++) {
            boolean last = i + 2 == sizes.length;
            Dense d = new Dense(sizes[i], sizes[i + 1], last ? Activation.LINEAR : hidden, init, rnd);
            if (!last) d.dropout = dropout;
            layers.add(d);
        }
    }

    public double[] forward(double[] x, boolean train) {
        double[] h = x;
        for (Dense d : layers) h = d.forward(h, train, rnd);
        return h;
    }

    public double[] backward(double[] dOut) {
        double[] g = dOut;
        for (int i = layers.size() - 1; i >= 0; i--) g = layers.get(i).backward(g);
        return g;
    }

    /** Forward + softmax-CE + backward for one sample; gradients are accumulated. */
    public double trainStepClassify(double[] x, int label) {
        double[] logits = forward(x, true);
        double[] grad = new double[logits.length];
        double loss = Loss.softmaxCrossEntropy(logits, label, grad);
        backward(grad);
        return loss;
    }

    /** Forward + MSE + backward for one sample. */
    public double trainStepRegress(double[] x, double[] target) {
        double[] y = forward(x, true);
        double[] grad = new double[y.length];
        double loss = Loss.mse(y, target, grad);
        backward(grad);
        return loss;
    }

    public int predict(double[] x) {
        double[] z = forward(x, false);
        int best = 0;
        for (int i = 1; i < z.length; i++) if (z[i] > z[best]) best = i;
        return best;
    }

    public double[] predictProba(double[] x) { return Loss.softmax(forward(x, false)); }

    public List<Param> params() {
        List<Param> ps = new ArrayList<>();
        for (Dense d : layers) ps.addAll(d.params());
        return ps;
    }

    public void zeroGrad() { for (Param p : params()) p.zeroGrad(); }

    /** Adds L2 penalty gradient lambda*W (weights only, not biases); returns 0.5*lambda*||W||^2. */
    public double addL2(double lambda) {
        if (lambda == 0) return 0;
        double pen = 0;
        for (Dense d : layers) {
            for (int i = 0; i < d.W.w.length; i++) {
                d.W.g[i] += lambda * d.W.w[i];
                pen += 0.5 * lambda * d.W.w[i] * d.W.w[i];
            }
        }
        return pen;
    }

    public int parameterCount() {
        int n = 0;
        for (Param p : params()) n += p.size();
        return n;
    }

    /** Learnable parameters (found by training) per block. */
    public Map<String, Integer> parameterTable() {
        Map<String, Integer> m = new LinkedHashMap<>();
        for (int i = 0; i < layers.size(); i++) {
            Dense d = layers.get(i);
            m.put("layer" + i + ".W (" + d.out + "x" + d.in + ")", d.W.size());
            m.put("layer" + i + ".b (" + d.out + ")", d.b.size());
        }
        return m;
    }
}
