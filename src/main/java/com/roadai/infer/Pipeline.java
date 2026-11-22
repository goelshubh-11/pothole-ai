package com.roadai.infer;

import com.roadai.app.Config;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Main product pipeline: detector (e.g. RetinaNet-ResNet50) + optional instance-mask
 * model (YOLO-seg) -> mask assignment -> severity -> geotag.
 */
public final class Pipeline implements AutoCloseable {
    public final DetectorBackend detector;
    public final DetectorBackend segmenter; // may be null or same as detector
    public final Severity severity;
    public final Geo.Camera camera;

    public Pipeline(DetectorBackend detector, DetectorBackend segmenter, Severity severity, Geo.Camera camera) {
        this.detector = detector;
        this.segmenter = segmenter;
        this.severity = severity;
        this.camera = camera;
    }

    public static Pipeline fromConfig(Config c) throws Exception {
        String det = c.get("pipeline.detector");
        String seg = c.get("pipeline.segmenter", "none");
        DetectorBackend d = openModel(c, det);
        DetectorBackend s = null;
        if (!seg.equalsIgnoreCase("none") && !seg.equalsIgnoreCase(det)) s = openModel(c, seg);
        return new Pipeline(d, s, predSeverity(c, s == null ? det : "pipeline"), camera(c));
    }

    /**
     * Severity bands used for *predictions*: thresholds calibrated on the validation split for this model
     * (models/calibration.properties, written by the `calibrate` command) if present, else the dataset tertiles.
     * Ground truth always uses the dataset tertiles (severity.file) so the target definition never changes.
     */
    public static Severity predSeverity(Config c, String name) throws java.io.IOException {
        Severity base = Severity.load(c.path("severity.file"));
        String k = "calib." + name + ".sev.class0.t1";
        if (c.get(k, "").isEmpty()) return base;
        double[][] t = new double[2][2];
        for (int cls = 0; cls < 2; cls++) {
            t[cls][0] = c.getDouble("calib." + name + ".sev.class" + cls + ".t1");
            t[cls][1] = c.getDouble("calib." + name + ".sev.class" + cls + ".t2");
        }
        return new Severity(t, base.boxFill);
    }

    /** Confidence threshold for a model: calibrated value if present, else the global `conf`. */
    public static double conf(Config c, String name) {
        String v = c.get("calib." + name + ".conf", "");
        return v.isEmpty() ? c.getDouble("conf") : Double.parseDouble(v);
    }

    public static DetectorBackend openModel(Config c, String name) throws Exception {
        return openModel(c, name, conf(c, name));
    }

    public static DetectorBackend openModel(Config c, String name, double conf) throws Exception {
        return DetectorBackend.open(name, c.get("model." + name + ".kind"), c.path("model." + name + ".path"),
                c.getInt("img.size"), conf, c.getDouble("iou"), c.getInt("threads"));
    }

    public static Geo.Camera camera(Config c) {
        return new Geo.Camera(c.getDouble("camera.height_m"), c.getDouble("camera.pitch_deg"),
                c.getDouble("camera.hfov_deg"), c.getDouble("camera.vfov_deg"), 30);
    }

    public String describe() {
        return detector.name() + (segmenter != null ? " + masks from " + segmenter.name() : "");
    }

    /** @param pose {lat, lon, headingDeg} of the camera or null */
    public List<Detection> run(BufferedImage img, double[] pose) throws Exception {
        List<Detection> dets = detector.detect(img);
        if (segmenter != null) assignMasks(dets, segmenter.detect(img));
        for (Detection d : dets) {
            severity.apply(d, img.getWidth(), img.getHeight());
            if (pose != null) {
                double[] ll = Geo.locate(camera, pose[0], pose[1], pose[2], d, img.getWidth(), img.getHeight());
                d.lat = ll[0];
                d.lon = ll[1];
            }
        }
        return dets;
    }

    /** Give each detector box the mask of the best-overlapping same-class segmentation instance (IoU >= 0.3). */
    static void assignMasks(List<Detection> dets, List<Detection> segs) {
        List<Detection> free = new ArrayList<>(segs);
        for (Detection d : dets) {
            Detection best = null;
            double bi = 0.3;
            for (Detection s : free) {
                if (s.mask == null || s.cls != d.cls) continue;
                double i = Nms.iou(d, s);
                if (i >= bi) { bi = i; best = s; }
            }
            if (best != null) {
                d.mask = best.mask; d.maskW = best.maskW; d.maskH = best.maskH;
                free.remove(best);
            }
        }
    }

    @Override public void close() throws Exception {
        detector.close();
        if (segmenter != null) segmenter.close();
    }

    public static Path resolve(Config c, String key) { return c.path(key); }
}
