package com.roadai.nn;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Hyperparameters: chosen by the engineer *before* training (contrast with
 * {@link Param}, which training learns). Logged with every experiment.
 */
public record HyperParams(int[] layerSizes, Activation hidden, Init init, String optimizer,
                          double learningRate, int batchSize, int epochs, double l2, double dropout,
                          boolean standardize, boolean augment, long seed) {

    public static HyperParams defaults(int in, int classes) {
        return new HyperParams(new int[]{in, 64, 32, classes}, Activation.RELU, Init.HE, "momentum",
                0.02, 32, 30, 1e-4, 0.0, true, false, 42L);
    }

    public HyperParams withOptimizer(String o, double lr, int batch) {
        return new HyperParams(layerSizes, hidden, init, o, lr, batch, epochs, l2, dropout, standardize, augment, seed);
    }
    public HyperParams withInit(Init i) {
        return new HyperParams(layerSizes, hidden, i, optimizer, learningRate, batchSize, epochs, l2, dropout, standardize, augment, seed);
    }
    public HyperParams withHidden(Activation a) {
        return new HyperParams(layerSizes, a, init, optimizer, learningRate, batchSize, epochs, l2, dropout, standardize, augment, seed);
    }
    public HyperParams withRegularization(double l2v, double drop) {
        return new HyperParams(layerSizes, hidden, init, optimizer, learningRate, batchSize, epochs, l2v, drop, standardize, augment, seed);
    }
    public HyperParams withStandardize(boolean s) {
        return new HyperParams(layerSizes, hidden, init, optimizer, learningRate, batchSize, epochs, l2, dropout, s, augment, seed);
    }
    public HyperParams withAugment(boolean a) {
        return new HyperParams(layerSizes, hidden, init, optimizer, learningRate, batchSize, epochs, l2, dropout, standardize, a, seed);
    }
    public HyperParams withEpochs(int e) {
        return new HyperParams(layerSizes, hidden, init, optimizer, learningRate, batchSize, e, l2, dropout, standardize, augment, seed);
    }

    public Map<String, String> table() {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("layer sizes", java.util.Arrays.toString(layerSizes));
        m.put("hidden activation", hidden.name());
        m.put("initialisation", init.name());
        m.put("optimizer", optimizer);
        m.put("learning rate", String.valueOf(learningRate));
        m.put("batch size", String.valueOf(batchSize));
        m.put("epochs", String.valueOf(epochs));
        m.put("L2 lambda", String.valueOf(l2));
        m.put("dropout", String.valueOf(dropout));
        m.put("standardize inputs", String.valueOf(standardize));
        m.put("augmentation", String.valueOf(augment));
        m.put("seed", String.valueOf(seed));
        return m;
    }
}
