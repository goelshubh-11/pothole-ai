package com.roadai.eval;

import com.roadai.infer.Detection;
import com.roadai.infer.Severity;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.logging.Logger;

/**
 * Post-training calibration on the VALIDATION split (never the test split):
 * 1. confidence threshold that maximises detection F1 (IoU >= 0.5, class-aware);
 * 2. per-class severity band thresholds on the *predicted* damaged-area score that best reproduce
 *    the ground-truth severity bands (predicted masks / boxes are systematically smaller or larger
 *    than the annotated polygons, so the training-set tertiles cannot be reused unchanged).
 */
public final class Calibrator {
    private static final Logger LOG = Logger.getLogger(Calibrator.class.getName());

    public static final class Result {
        public String name;
        public double conf, f1, precision, recall;
        public double[] confGrid, f1Grid;
        public double[][] thresholds;       // [class][t1,t2]
        public double[] sevAccBefore = new double[2], sevAccAfter = new double[2];
        public int[] pairs = new int[2];
        public int images;
    }

    /**
     * @param runner     model run at a LOW confidence (e.g. 0.05) so the sweep can raise it
     * @param fixedConf  NaN to sweep; otherwise use this threshold (e.g. pipeline reusing its detector's value)
     */
    public static Result calibrate(String name, Evaluator.Runner runner, TestSet val, Severity gtSev, Severity base,
                                   double fixedConf) throws Exception {
        List<Metrics.ImageResult> res = new ArrayList<>();
        List<int[]> sizes = new ArrayList<>();
        int k = 0;
        for (TestSet.Item it : val.items) {
            BufferedImage img = ImageIO.read(it.image().toFile());
            if (img == null) continue;
            List<Detection> preds = runner.run(img);
            List<Detection> gt = GroundTruth.read(it.label(), img.getWidth(), img.getHeight());
            for (Detection g : gt) gtSev.apply(g, img.getWidth(), img.getHeight());
            for (Detection d : preds) d.severityScore = base.score(d, img.getWidth(), img.getHeight());
            res.add(new Metrics.ImageResult(it.image().getFileName().toString(), preds, gt));
            sizes.add(new int[]{img.getWidth(), img.getHeight()});
            if (++k % 25 == 0) LOG.info(name + ": calibration " + k + "/" + val.items.size());
        }
        Result r = new Result();
        r.name = name;
        r.images = res.size();

        // ---- 1. confidence sweep
        int steps = 19;
        r.confGrid = new double[steps];
        r.f1Grid = new double[steps];
        double best = -1;
        for (int s = 0; s < steps; s++) {
            double t = 0.05 + 0.05 * s;
            int[] c = counts(res, t);
            double p = c[0] + c[1] == 0 ? 0 : (double) c[0] / (c[0] + c[1]);
            double rc = c[0] + c[2] == 0 ? 0 : (double) c[0] / (c[0] + c[2]);
            double f1 = p + rc == 0 ? 0 : 2 * p * rc / (p + rc);
            r.confGrid[s] = t;
            r.f1Grid[s] = f1;
            boolean use = Double.isNaN(fixedConf) ? f1 > best : Math.abs(t - fixedConf) < 1e-9;
            if (use) { best = f1; r.conf = t; r.f1 = f1; r.precision = p; r.recall = rc; }
        }
        if (!Double.isNaN(fixedConf) && r.conf == 0) {   // fixed value not on the grid
            int[] c = counts(res, fixedConf);
            r.conf = fixedConf;
            r.precision = c[0] + c[1] == 0 ? 0 : (double) c[0] / (c[0] + c[1]);
            r.recall = c[0] + c[2] == 0 ? 0 : (double) c[0] / (c[0] + c[2]);
            r.f1 = r.precision + r.recall == 0 ? 0 : 2 * r.precision * r.recall / (r.precision + r.recall);
        }

        // ---- 2. severity thresholds from matched (prediction score, GT band) pairs
        r.thresholds = new double[2][];
        for (int cls = 0; cls < 2; cls++) {
            List<double[]> pairs = new ArrayList<>(); // {score, gtLevel}
            for (Metrics.ImageResult ir : res) {
                List<Detection> ps = ir.preds().stream().filter(d -> d.score >= r.conf).toList();
                int[] g2p = Metrics.match(ps, ir.gt(), 0.5, true);
                for (int g = 0; g < ir.gt().size(); g++)
                    if (ir.gt().get(g).cls == cls && g2p[g] >= 0)
                        pairs.add(new double[]{ps.get(g2p[g]).severityScore, ir.gt().get(g).severity});
            }
            r.pairs[cls] = pairs.size();
            double[] t0 = base.thresholds[cls].clone();
            r.sevAccBefore[cls] = accuracy(pairs, t0);
            if (pairs.size() < 15) {           // too few to fit reliably: keep dataset tertiles
                r.thresholds[cls] = t0;
                r.sevAccAfter[cls] = r.sevAccBefore[cls];
                continue;
            }
            double[] scores = pairs.stream().mapToDouble(v -> v[0]).sorted().toArray();
            double[] cand = new double[41];
            for (int i = 0; i <= 40; i++) cand[i] = Metrics.percentile(scores, i / 40.0);
            double bestAcc = -1;
            double[] bestT = t0;
            for (int a = 0; a < cand.length; a++) for (int b = a; b < cand.length; b++) {
                double[] t = {cand[a], cand[b] + 1e-12};
                double acc = accuracy(pairs, t);
                if (acc > bestAcc + 1e-12) { bestAcc = acc; bestT = t; }
            }
            r.thresholds[cls] = bestT;
            r.sevAccAfter[cls] = bestAcc;
        }
        LOG.info(String.format("%s: conf=%.2f F1=%.3f severity acc pothole %.2f->%.2f crack %.2f->%.2f", name, r.conf, r.f1,
                r.sevAccBefore[0], r.sevAccAfter[0], r.sevAccBefore[1], r.sevAccAfter[1]));
        return r;
    }

    /** {TP, FP, FN} over all images at a confidence threshold (class-aware, IoU >= 0.5). */
    static int[] counts(List<Metrics.ImageResult> res, double t) {
        int tp = 0, fp = 0, fn = 0;
        for (Metrics.ImageResult ir : res) {
            List<Detection> ps = ir.preds().stream().filter(d -> d.score >= t).toList();
            int[] g2p = Metrics.match(ps, ir.gt(), 0.5, true);
            int m = (int) Arrays.stream(g2p).filter(v -> v >= 0).count();
            tp += m;
            fn += ir.gt().size() - m;
            fp += ps.size() - m;
        }
        return new int[]{tp, fp, fn};
    }

    static double accuracy(List<double[]> pairs, double[] t) {
        if (pairs.isEmpty()) return Double.NaN;
        int ok = 0;
        for (double[] p : pairs) {
            int lvl = p[0] < t[0] ? 0 : p[0] < t[1] ? 1 : 2;
            if (lvl == (int) p[1]) ok++;
        }
        return (double) ok / pairs.size();
    }

    public static String toProperties(List<Result> rs) {
        StringBuilder sb = new StringBuilder("# Calibrated on the validation split by `java -jar pothole-ai.jar calibrate`. Do not tune on test.\n");
        for (Result r : rs) {
            sb.append(String.format(java.util.Locale.ROOT, "# %s: %d val images, F1=%.3f P=%.3f R=%.3f%n", r.name, r.images, r.f1, r.precision, r.recall));
            sb.append(String.format(java.util.Locale.ROOT, "calib.%s.conf=%.2f%n", r.name, r.conf));
            for (int c = 0; c < 2; c++) {
                sb.append(String.format(java.util.Locale.ROOT, "calib.%s.sev.class%d.t1=%.6f%n", r.name, c, r.thresholds[c][0]));
                sb.append(String.format(java.util.Locale.ROOT, "calib.%s.sev.class%d.t2=%.6f%n", r.name, c, r.thresholds[c][1]));
            }
        }
        return sb.toString();
    }
}
