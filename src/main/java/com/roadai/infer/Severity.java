package com.roadai.infer;

import java.io.IOException;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

/**
 * Severity proxy shared with training/prepare_data.py: score = damaged-area fraction
 * of the image (mask pixels if a mask is available, else box area x fill factor),
 * banded into low / medium / high by per-class thresholds learned as tertiles on
 * the training split (data/processed/severity_thresholds.properties).
 */
public final class Severity {
    /** thresholds[cls] = {t_low_medium, t_medium_high} */
    public final double[][] thresholds;
    /** Typical mask-to-box fill ratio per class, used when no mask is predicted. */
    public final double[] boxFill;

    public Severity(double[][] thresholds, double[] boxFill) {
        this.thresholds = thresholds;
        this.boxFill = boxFill;
    }

    public static Severity defaults() {
        return new Severity(new double[][]{{0.01, 0.04}, {0.004, 0.015}}, new double[]{0.7, 0.25});
    }

    public static Severity load(Path p) throws IOException {
        if (!Files.exists(p)) return defaults();
        Properties pr = new Properties();
        try (Reader r = Files.newBufferedReader(p)) { pr.load(r); }
        double[][] t = new double[2][2];
        double[] fill = new double[2];
        for (int c = 0; c < 2; c++) {
            t[c][0] = Double.parseDouble(pr.getProperty("class" + c + ".t1"));
            t[c][1] = Double.parseDouble(pr.getProperty("class" + c + ".t2"));
            fill[c] = Double.parseDouble(pr.getProperty("class" + c + ".box_fill", c == 0 ? "0.7" : "0.25"));
        }
        return new Severity(t, fill);
    }

    public double score(Detection d, int imgW, int imgH) {
        double area = d.mask != null ? d.maskPixels() : d.area() * boxFill[Math.min(d.cls, 1)];
        return area / ((double) imgW * imgH);
    }

    public int level(int cls, double score) {
        double[] t = thresholds[Math.min(Math.max(cls, 0), 1)];
        return score < t[0] ? 0 : score < t[1] ? 1 : 2;
    }

    public void apply(Detection d, int imgW, int imgH) {
        d.severityScore = score(d, imgW, imgH);
        d.severity = level(d.cls, d.severityScore);
    }
}
