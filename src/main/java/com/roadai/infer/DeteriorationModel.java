package com.roadai.infer;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * LSTM deterioration forecaster (trained in training/train_lstm.py, exported to ONNX).
 * Input  [1, T, F] with features per month: condition index (0..1), rainfall (normalised),
 * traffic (normalised), month-of-year sin, cos. Output [1, H]: condition index for the next H months.
 * Falls back to a damped linear trend if the model file is absent.
 */
public final class DeteriorationModel implements AutoCloseable {
    public static final int FEATURES = 5;
    private final OnnxModel model;

    public DeteriorationModel(Path onnx, int threads) throws Exception {
        this.model = onnx != null && Files.exists(onnx) ? new OnnxModel(onnx, threads) : null;
    }

    public boolean isLstm() { return model != null; }

    /** @param seq T x FEATURES history (oldest first) */
    public double[] forecast(double[][] seq, int horizon) throws Exception {
        if (model == null) return trend(seq, horizon);
        int t = seq.length;
        float[] in = new float[t * FEATURES];
        for (int i = 0; i < t; i++) for (int f = 0; f < FEATURES; f++) in[i * FEATURES + f] = (float) seq[i][f];
        List<OnnxModel.Output> o = model.run(in, new long[]{1, t, FEATURES});
        float[] y = o.get(0).floats();
        double[] out = new double[Math.min(horizon, y.length)];
        for (int i = 0; i < out.length; i++) out[i] = Math.max(0, Math.min(1, y[i]));
        return out;
    }

    static double[] trend(double[][] seq, int horizon) {
        int t = seq.length;
        int k = Math.min(6, t - 1);
        double slope = k > 0 ? (seq[t - 1][0] - seq[t - 1 - k][0]) / k : 0;
        double[] out = new double[horizon];
        double v = seq[t - 1][0];
        for (int i = 0; i < horizon; i++) { v += Math.max(0, slope) * Math.pow(0.95, i); out[i] = Math.min(1, v); }
        return out;
    }

    @Override public void close() throws Exception { if (model != null) model.close(); }
}
