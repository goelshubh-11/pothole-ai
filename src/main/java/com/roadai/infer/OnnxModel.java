package com.roadai.infer;

import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Thin wrapper around an ONNX Runtime session (CPU). All decoding logic lives elsewhere and is unit-tested. */
public final class OnnxModel implements AutoCloseable {
    /** A plain-Java copy of one output tensor. */
    public record Output(String name, long[] shape, float[] floats, long[] longs) {}

    private static final OrtEnvironment ENV = OrtEnvironment.getEnvironment();
    private final OrtSession session;
    private final String inputName;
    public final Path path;

    public OnnxModel(Path path, int threads) throws OrtException {
        if (!Files.exists(path)) throw new IllegalArgumentException("model not found: " + path.toAbsolutePath());
        this.path = path;
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        if (threads > 0) opts.setIntraOpNumThreads(threads);
        this.session = ENV.createSession(path.toString(), opts);
        this.inputName = session.getInputNames().iterator().next();
    }

    public List<Output> run(float[] input, long[] shape) throws OrtException {
        try (OnnxTensor t = OnnxTensor.createTensor(ENV, FloatBuffer.wrap(input), shape);
             OrtSession.Result res = session.run(Map.of(inputName, t))) {
            List<Output> outs = new ArrayList<>();
            for (Map.Entry<String, OnnxValue> e : res) {
                OnnxTensor ot = (OnnxTensor) e.getValue();
                TensorInfo info = (TensorInfo) ot.getInfo();
                long[] shp = info.getShape();
                float[] f = null;
                long[] l = null;
                if (info.type == OnnxJavaType.FLOAT) {
                    FloatBuffer fb = ot.getFloatBuffer();
                    f = new float[fb.remaining()];
                    fb.get(f);
                } else if (info.type == OnnxJavaType.INT64) {
                    java.nio.LongBuffer lb = ot.getLongBuffer();
                    l = new long[lb.remaining()];
                    lb.get(l);
                } else if (info.type == OnnxJavaType.INT32) {
                    java.nio.IntBuffer ib = ot.getIntBuffer();
                    l = new long[ib.remaining()];
                    for (int i = 0; i < l.length; i++) l[i] = ib.get();
                } else {
                    throw new IllegalStateException("unsupported output type " + info.type + " for " + e.getKey());
                }
                outs.add(new Output(e.getKey(), shp, f, l));
            }
            return outs;
        }
    }

    @Override public void close() throws OrtException { session.close(); }
}
