package com.roadai.infer;

/** One detected road defect in original-image pixel coordinates. */
public final class Detection {
    public static final String[] CLASS_NAMES = {"pothole", "crack"};
    public static final String[] SEVERITY = {"low", "medium", "high"};

    public double x1, y1, x2, y2;
    public double score;
    public int cls;
    /** Instance mask at original resolution (row-major, w*h) or null if the model has no mask head. */
    public boolean[] mask;
    public int maskW, maskH;
    public double severityScore = Double.NaN;
    public int severity = -1;
    public double lat = Double.NaN, lon = Double.NaN;

    public Detection(double x1, double y1, double x2, double y2, double score, int cls) {
        this.x1 = x1; this.y1 = y1; this.x2 = x2; this.y2 = y2; this.score = score; this.cls = cls;
    }

    public double width() { return Math.max(0, x2 - x1); }
    public double height() { return Math.max(0, y2 - y1); }
    public double area() { return width() * height(); }

    public long maskPixels() {
        if (mask == null) return 0;
        long n = 0;
        for (boolean b : mask) if (b) n++;
        return n;
    }

    public String className() { return cls >= 0 && cls < CLASS_NAMES.length ? CLASS_NAMES[cls] : "class" + cls; }
    public String severityName() { return severity >= 0 ? SEVERITY[severity] : "n/a"; }

    @Override public String toString() {
        return String.format("%s %.2f [%.0f,%.0f,%.0f,%.0f] sev=%s", className(), score, x1, y1, x2, y2, severityName());
    }
}
