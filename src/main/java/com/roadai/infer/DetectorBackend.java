package com.roadai.infer;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;

/** A road-damage model that maps an image to detections (optionally with instance masks). */
public interface DetectorBackend extends AutoCloseable {
    List<Detection> detect(BufferedImage img) throws Exception;
    String name();
    boolean hasMasks();
    long modelBytes();

    /**
     * kind = "yolo" (Ultralytics det/seg ONNX) or "torchvision" (RetinaNet / Faster R-CNN export wrapper).
     */
    static DetectorBackend open(String name, String kind, Path onnx, int imgSize, double conf, double iou, int threads)
            throws Exception {
        OnnxModel m = new OnnxModel(onnx, threads);
        return switch (kind.toLowerCase()) {
            case "yolo" -> new YoloBackend(name, m, imgSize, conf, iou);
            case "torchvision" -> new TorchvisionBackend(name, m, imgSize, conf);
            default -> throw new IllegalArgumentException("unknown model kind " + kind);
        };
    }

    final class YoloBackend implements DetectorBackend {
        final String name; final OnnxModel m; final int size; final double conf, iou;
        boolean masks;
        YoloBackend(String name, OnnxModel m, int size, double conf, double iou) {
            this.name = name; this.m = m; this.size = size; this.conf = conf; this.iou = iou;
        }
        public List<Detection> detect(BufferedImage img) throws Exception {
            Letterbox lb = new Letterbox(img.getWidth(), img.getHeight(), size);
            List<OnnxModel.Output> o = m.run(lb.toTensor(img), new long[]{1, 3, size, size});
            OnnxModel.Output o0 = o.get(0);
            int rows = (int) o0.shape()[1], n = (int) o0.shape()[2];
            float[] protos = null;
            int nm = 0, mh = 0, mw = 0;
            if (o.size() > 1) {
                OnnxModel.Output o1 = o.get(1);
                nm = (int) o1.shape()[1]; mh = (int) o1.shape()[2]; mw = (int) o1.shape()[3];
                protos = o1.floats();
            }
            masks = protos != null;
            int nc = rows - 4 - nm;
            return YoloSegDecoder.decode(o0.floats(), rows, n, nc, protos, nm, mh, mw, lb, conf, iou, 100);
        }
        public String name() { return name; }
        public boolean hasMasks() { return masks || m.path.getFileName().toString().contains("seg"); }
        public long modelBytes() { return m.path.toFile().length(); }
        public void close() throws Exception { m.close(); }
    }

    final class TorchvisionBackend implements DetectorBackend {
        final String name; final OnnxModel m; final int size; final double conf;
        TorchvisionBackend(String name, OnnxModel m, int size, double conf) {
            this.name = name; this.m = m; this.size = size; this.conf = conf;
        }
        public List<Detection> detect(BufferedImage img) throws Exception {
            Letterbox lb = new Letterbox(img.getWidth(), img.getHeight(), size);
            List<OnnxModel.Output> o = m.run(lb.toTensor(img), new long[]{1, 3, size, size});
            float[] boxes = null, scores = null;
            long[] labels = null;
            for (OnnxModel.Output out : o) {
                switch (out.name()) {
                    case "boxes" -> boxes = out.floats();
                    case "scores" -> scores = out.floats();
                    case "labels" -> labels = out.longs();
                    default -> { }
                }
            }
            if (boxes == null || scores == null || labels == null)
                throw new IllegalStateException("expected outputs boxes/scores/labels in " + m.path);
            return TorchvisionDecoder.decode(boxes, scores, labels, lb, conf, 100);
        }
        public String name() { return name; }
        public boolean hasMasks() { return false; }
        public long modelBytes() { return m.path.toFile().length(); }
        public void close() throws Exception { m.close(); }
    }
}
