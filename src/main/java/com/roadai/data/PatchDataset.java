package com.roadai.data;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * 16x16 grayscale road patches (256 features in [0,1]) with labels
 * 0 = intact road, 1 = pothole, 2 = crack.
 *
 * Real patches are exported by training/prepare_data.py into
 * data/processed/patches_{train,val,test}.csv (header: label,split_group,p0..p255),
 * cropped from the leakage-safe image splits. If those files are absent, a
 * procedural generator produces stand-in patches so the fundamentals module
 * and its tests run anywhere.
 */
public final class PatchDataset {
    public static final int SIDE = 16, DIM = SIDE * SIDE, CLASSES = 3;
    public static final String[] NAMES = {"intact", "pothole", "crack"};

    public final double[][] x;
    public final int[] y;
    public final String source;

    public PatchDataset(double[][] x, int[] y, String source) {
        this.x = x;
        this.y = y;
        this.source = source;
    }

    public int size() { return y.length; }

    /** Train / val / test triple. */
    public record Splits(PatchDataset train, PatchDataset val, PatchDataset test) {}

    /** Loads real patches if present under dir, else synthesises them. */
    public static Splits loadOrSynthesize(Path dir, int perClass, long seed) throws IOException {
        Path tr = dir.resolve("patches_train.csv"), va = dir.resolve("patches_val.csv"), te = dir.resolve("patches_test.csv");
        if (Files.exists(tr) && Files.exists(va) && Files.exists(te)) {
            return new Splits(readCsv(tr), readCsv(va), readCsv(te));
        }
        return synthesizeSplits(perClass, seed);
    }

    public static Splits synthesizeSplits(int perClass, long seed) {
        // independent seeds per split: no shared samples -> no leakage
        return new Splits(synthesize(perClass, seed), synthesize(Math.max(10, perClass / 4), seed + 1001),
                synthesize(Math.max(10, perClass / 4), seed + 2002));
    }

    public static PatchDataset readCsv(Path p) throws IOException {
        List<double[]> xs = new ArrayList<>();
        List<Integer> ys = new ArrayList<>();
        try (BufferedReader r = Files.newBufferedReader(p)) {
            String header = r.readLine();
            if (header == null) throw new IOException("empty " + p);
            int offset = header.startsWith("label,split_group") ? 2 : 1;
            String line;
            while ((line = r.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] t = line.split(",");
                double[] v = new double[DIM];
                for (int i = 0; i < DIM; i++) v[i] = Double.parseDouble(t[i + offset]);
                xs.add(v);
                ys.add(Integer.parseInt(t[0]));
            }
        }
        int[] y = ys.stream().mapToInt(Integer::intValue).toArray();
        return new PatchDataset(xs.toArray(new double[0][]), y, "real:" + p.getFileName());
    }

    /** Procedural stand-in patches. */
    public static PatchDataset synthesize(int perClass, long seed) {
        Random r = new Random(seed);
        int n = perClass * CLASSES;
        double[][] x = new double[n][];
        int[] y = new int[n];
        for (int i = 0; i < n; i++) {
            int c = i % CLASSES;
            y[i] = c;
            x[i] = renderPatch(c, r);
        }
        return new PatchDataset(x, y, "synthetic(seed=" + seed + ")");
    }

    static double[] renderPatch(int cls, Random r) {
        double[] p = new double[DIM];
        double base = 0.45 + r.nextGaussian() * 0.06;          // asphalt brightness
        for (int i = 0; i < DIM; i++) p[i] = base + r.nextGaussian() * 0.05; // aggregate texture
        if (r.nextDouble() < 0.3) {                              // shadow distractor on any class
            double sx = r.nextDouble() * SIDE;
            for (int yy = 0; yy < SIDE; yy++) for (int xx = 0; xx < SIDE; xx++) if (xx > sx) p[yy * SIDE + xx] -= 0.12;
        }
        if (cls == 1) { // pothole: dark irregular blob with bright rim
            double cx = 5 + r.nextDouble() * 6, cy = 5 + r.nextDouble() * 6;
            double rx = 2.5 + r.nextDouble() * 3, ry = 2 + r.nextDouble() * 3;
            for (int yy = 0; yy < SIDE; yy++) for (int xx = 0; xx < SIDE; xx++) {
                double d = Math.pow((xx - cx) / rx, 2) + Math.pow((yy - cy) / ry, 2);
                double wob = 0.15 * Math.sin(3 * Math.atan2(yy - cy, xx - cx) + r.nextDouble());
                if (d < 1 + wob) p[yy * SIDE + xx] -= 0.25 + 0.1 * (1 - d);
                else if (d < 1.5 + wob) p[yy * SIDE + xx] += 0.08;
            }
        } else if (cls == 2) { // crack: thin dark random walk
            double ang = r.nextDouble() * Math.PI;
            double px = r.nextDouble() * SIDE, py = 0;
            if (Math.abs(Math.cos(ang)) > 0.7) { px = 0; py = r.nextDouble() * SIDE; }
            for (int step = 0; step < 40; step++) {
                int ix = (int) px, iy = (int) py;
                if (ix >= 0 && ix < SIDE && iy >= 0 && iy < SIDE) p[iy * SIDE + ix] -= 0.3;
                ang += r.nextGaussian() * 0.3;
                px += Math.cos(ang) * 0.6 + (Math.abs(Math.cos(ang)) > 0.7 ? 0.2 : 0);
                py += Math.abs(Math.sin(ang)) * 0.6;
            }
        }
        for (int i = 0; i < DIM; i++) p[i] = Math.min(1, Math.max(0, p[i]));
        return p;
    }

    /** Hand-crafted 2-D descriptor [darkness, edge energy] used by the classic learning rules. */
    public static double[] descriptor(double[] patch) {
        double mean = 0;
        for (double v : patch) mean += v;
        mean /= DIM;
        double edge = 0;
        for (int yy = 0; yy < SIDE - 1; yy++) for (int xx = 0; xx < SIDE - 1; xx++) {
            double gx = patch[yy * SIDE + xx + 1] - patch[yy * SIDE + xx];
            double gy = patch[(yy + 1) * SIDE + xx] - patch[yy * SIDE + xx];
            edge += Math.sqrt(gx * gx + gy * gy);
        }
        double minv = 1;
        for (double v : patch) minv = Math.min(minv, v);
        return new double[]{1 - mean, edge / ((SIDE - 1) * (SIDE - 1)), 1 - minv};
    }

    /** Per-feature z-score statistics computed on the training split only (no leakage). */
    public record Standardizer(double[] mu, double[] sd) {
        public static Standardizer fit(double[][] x) {
            int d = x[0].length;
            double[] mu = new double[d], sd = new double[d];
            for (double[] r : x) for (int j = 0; j < d; j++) mu[j] += r[j] / x.length;
            for (double[] r : x) for (int j = 0; j < d; j++) sd[j] += (r[j] - mu[j]) * (r[j] - mu[j]) / x.length;
            for (int j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]) + 1e-6;
            return new Standardizer(mu, sd);
        }
        public double[][] apply(double[][] x) {
            double[][] o = new double[x.length][];
            for (int i = 0; i < x.length; i++) {
                o[i] = new double[x[i].length];
                for (int j = 0; j < x[i].length; j++) o[i][j] = (x[i][j] - mu[j]) / sd[j];
            }
            return o;
        }
    }

    /** Augmentation: random horizontal/vertical flip, brightness shift and noise. */
    public static double[] augment(double[] p, Random r) {
        double[] o = new double[DIM];
        boolean fh = r.nextBoolean(), fv = r.nextBoolean();
        double shift = r.nextGaussian() * 0.05;
        for (int yy = 0; yy < SIDE; yy++) for (int xx = 0; xx < SIDE; xx++) {
            int sx = fh ? SIDE - 1 - xx : xx, sy = fv ? SIDE - 1 - yy : yy;
            o[yy * SIDE + xx] = p[sy * SIDE + sx] + shift + r.nextGaussian() * 0.02;
        }
        return o;
    }

    /** Random subset of k samples per class (to create a small-data regime for overfitting studies). */
    public PatchDataset subsample(int perClass, long seed) {
        Random r = new Random(seed);
        List<Integer> idx = new ArrayList<>();
        for (int i = 0; i < y.length; i++) idx.add(i);
        java.util.Collections.shuffle(idx, r);
        int[] cnt = new int[CLASSES];
        List<double[]> xs = new ArrayList<>();
        List<Integer> ys = new ArrayList<>();
        for (int i : idx) if (cnt[y[i]] < perClass) { cnt[y[i]]++; xs.add(x[i]); ys.add(y[i]); }
        return new PatchDataset(xs.toArray(new double[0][]), ys.stream().mapToInt(Integer::intValue).toArray(),
                source + "/subsample" + perClass);
    }
}
