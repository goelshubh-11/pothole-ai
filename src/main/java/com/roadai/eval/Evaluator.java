package com.roadai.eval;

import com.roadai.infer.Detection;
import com.roadai.infer.Geo;
import com.roadai.infer.Severity;
import com.roadai.viz.Overlay;
import com.roadai.viz.Png;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Logger;

/**
 * End-to-end evaluation of a model / pipeline on the held-out test split:
 * mAP, segmentation IoU, severity F1, geotag error, latency, memory,
 * robustness under corruptions, confusion matrix and error analysis.
 */
public final class Evaluator {
    private static final Logger LOG = Logger.getLogger(Evaluator.class.getName());
    public static final String[] CM_NAMES = {"pothole", "crack", "background/missed"};

    @FunctionalInterface
    public interface Runner { List<Detection> run(BufferedImage img) throws Exception; }

    public static final class Summary {
        public String name;
        public String failurePrefix = "";
        public int images, gtInstances, predInstances;
        public double map50, map5095, apPothole, apCrack;
        public double iouPothole, iouCrack, miou;
        public boolean masksFromModel;
        public double severityF1, severityAccMatched;
        public double geoMedian = Double.NaN, geoP90 = Double.NaN, geoMean = Double.NaN;
        public int geoN;
        public double latP50, latP95, latMean, peakHeapMb;
        public long modelBytes;
        public final Map<String, Double> robustMap50 = new LinkedHashMap<>();
        public double robustCleanMap50 = Double.NaN;
        public int[][] confusion = new int[3][3];
        public final Map<String, Integer> errors = new LinkedHashMap<>();
        public final List<String> failureImages = new ArrayList<>();

        public double worstRobustDrop() {
            double worst = 0;
            for (double v : robustMap50.values())
                if (robustCleanMap50 > 0) worst = Math.max(worst, (robustCleanMap50 - v) / robustCleanMap50);
            return worst;
        }
    }

    public record Options(int warmup, boolean robustness, int robustImages, int failureExamples, Path failureDir) {}

    public static Summary evaluate(String name, Runner runner, boolean masksFromModel, long modelBytes, TestSet ts,
                                   Severity sev, Geo.Camera cam, Options opt) throws Exception {
        return evaluate(name, runner, masksFromModel, modelBytes, ts, sev, sev, cam, opt);
    }

    /**
     * @param gtSev   severity definition applied to ground truth (dataset tertiles; fixed)
     * @param predSev severity bands applied to predictions (may be calibrated on the validation split)
     */
    public static Summary evaluate(String name, Runner runner, boolean masksFromModel, long modelBytes, TestSet ts,
                                   Severity gtSev, Severity predSev, Geo.Camera cam, Options opt) throws Exception {
        Summary s = new Summary();
        s.name = name;
        s.modelBytes = modelBytes;
        s.masksFromModel = masksFromModel;
        List<Metrics.ImageResult> results = new ArrayList<>();
        List<Double> lat = new ArrayList<>(), geo = new ArrayList<>();
        List<Integer> sevTrue = new ArrayList<>(), sevPred = new ArrayList<>();
        long[] inter = new long[2], union = new long[2];
        Runtime rt = Runtime.getRuntime();
        System.gc();
        double peak = 0;
        record Fail(int errs, Path img, List<Detection> p, List<Detection> g) {}
        List<Fail> fails = new ArrayList<>();
        String[] buckets = {"small(<1%)", "medium(1-5%)", "large(>5%)"};
        for (String b : buckets) { s.errors.put("FN pothole " + b, 0); s.errors.put("FN crack " + b, 0); }
        s.errors.put("FP pothole", 0);
        s.errors.put("FP crack", 0);
        s.errors.put("class confusion (box ok, wrong class)", 0);

        int idx = 0;
        for (TestSet.Item it : ts.items) {
            BufferedImage img = ImageIO.read(it.image().toFile());
            if (img == null) continue;
            int w = img.getWidth(), h = img.getHeight();
            if (idx < opt.warmup()) runner.run(img);
            long t0 = System.nanoTime();
            List<Detection> preds = runner.run(img);
            lat.add((System.nanoTime() - t0) / 1e6);
            peak = Math.max(peak, (rt.totalMemory() - rt.freeMemory()) / 1048576.0);
            List<Detection> gt = GroundTruth.read(it.label(), w, h);
            for (Detection d : preds) predSev.apply(d, w, h);
            for (Detection g : gt) gtSev.apply(g, w, h);
            results.add(new Metrics.ImageResult(it.image().getFileName().toString(), preds, gt));
            s.gtInstances += gt.size();
            s.predInstances += preds.size();

            // semantic IoU per class (dataset-level)
            for (int c = 0; c < 2; c++) {
                boolean[] pu = union(preds, c, w, h, masksFromModel), gu = union(gt, c, w, h, false);
                for (int i = 0; i < pu.length; i++) {
                    if (pu[i] && gu[i]) inter[c]++;
                    if (pu[i] || gu[i]) union[c]++;
                }
            }

            // class-aware matching: severity + geotag
            int[] g2p = Metrics.match(preds, gt, 0.5, true);
            for (int g = 0; g < gt.size(); g++) {
                sevTrue.add(gt.get(g).severity);
                sevPred.add(g2p[g] >= 0 ? preds.get(g2p[g]).severity : -1);
                if (g2p[g] >= 0 && it.meta() != null) {
                    TestSet.Meta m = it.meta();
                    double[] truth = Geo.locate(cam, m.trueLat(), m.trueLon(), m.heading(), gt.get(g), w, h);
                    double[] est = Geo.locate(cam, m.gpsLat(), m.gpsLon(), m.heading(), preds.get(g2p[g]), w, h);
                    geo.add(Geo.haversine(truth[0], truth[1], est[0], est[1]));
                }
            }

            // class-agnostic matching: confusion + error analysis
            int[] g2pAny = Metrics.match(preds, gt, 0.5, false);
            boolean[] predUsed = new boolean[preds.size()];
            int errs = 0;
            for (int g = 0; g < gt.size(); g++) {
                int gc = Math.min(gt.get(g).cls, 1);
                if (g2pAny[g] >= 0) {
                    predUsed[g2pAny[g]] = true;
                    int pc = Math.min(preds.get(g2pAny[g]).cls, 1);
                    s.confusion[gc][pc]++;
                    if (pc != gc) { s.errors.merge("class confusion (box ok, wrong class)", 1, Integer::sum); errs++; }
                } else {
                    s.confusion[gc][2]++;
                    double frac = gt.get(g).area() / ((double) w * h);
                    String b = frac < 0.01 ? buckets[0] : frac < 0.05 ? buckets[1] : buckets[2];
                    s.errors.merge("FN " + gt.get(g).className() + " " + b, 1, Integer::sum);
                    errs++;
                }
            }
            for (int p = 0; p < preds.size(); p++) {
                if (predUsed[p]) continue;
                s.confusion[2][Math.min(preds.get(p).cls, 1)]++;
                s.errors.merge("FP " + preds.get(p).className(), 1, Integer::sum);
                errs++;
            }
            if (errs > 0) fails.add(new Fail(errs, it.image(), preds, gt));
            idx++;
            if (idx % 25 == 0) LOG.info(name + ": evaluated " + idx + "/" + ts.items.size());
        }
        s.images = results.size();
        s.map50 = Metrics.meanAP(results, 2, 0.5);
        s.map5095 = Metrics.meanAP5095(results, 2);
        s.apPothole = Metrics.averagePrecision(results, 0, 0.5);
        s.apCrack = Metrics.averagePrecision(results, 1, 0.5);
        s.iouPothole = union[0] == 0 ? Double.NaN : (double) inter[0] / union[0];
        s.iouCrack = union[1] == 0 ? Double.NaN : (double) inter[1] / union[1];
        s.miou = nanMean(s.iouPothole, s.iouCrack);
        int[] st = sevTrue.stream().mapToInt(Integer::intValue).toArray();
        int[] sp = sevPred.stream().mapToInt(Integer::intValue).toArray();
        s.severityF1 = Metrics.macroF1(st, sp, 3);
        int ok = 0, matched = 0;
        for (int i = 0; i < st.length; i++) if (sp[i] >= 0) { matched++; if (sp[i] == st[i]) ok++; }
        s.severityAccMatched = matched == 0 ? Double.NaN : (double) ok / matched;
        double[] geoArr = geo.stream().mapToDouble(Double::doubleValue).toArray();
        s.geoN = geoArr.length;
        if (geoArr.length > 0) {
            s.geoMedian = Metrics.percentile(geoArr, 0.5);
            s.geoP90 = Metrics.percentile(geoArr, 0.9);
            s.geoMean = Metrics.mean(geoArr);
        }
        double[] la = lat.stream().mapToDouble(Double::doubleValue).toArray();
        s.latP50 = Metrics.percentile(la, 0.5);
        s.latP95 = Metrics.percentile(la, 0.95);
        s.latMean = Metrics.mean(la);
        s.peakHeapMb = peak;

        if (opt.failureDir() != null && opt.failureExamples() > 0) {
            fails.sort((a, b) -> b.errs() - a.errs());
            for (int i = 0; i < Math.min(opt.failureExamples(), fails.size()); i++) {
                Fail f = fails.get(i);
                BufferedImage img = ImageIO.read(f.img().toFile());
                String fn = "fail_" + (i + 1) + "_" + f.img().getFileName().toString().replaceFirst("\\.[^.]+$", "") + ".png";
                Png.save(Overlay.draw(img, f.p(), f.g()), opt.failureDir().resolve(fn));
                s.failureImages.add(fn);
            }
        }

        if (opt.robustness()) {
            List<TestSet.Item> sub = ts.items.subList(0, Math.min(opt.robustImages(), ts.items.size()));
            s.robustCleanMap50 = Metrics.meanAP(results.subList(0, Math.min(sub.size(), results.size())), 2, 0.5);
            for (String cname : Corruptions.NAMES) {
                List<Metrics.ImageResult> rr = new ArrayList<>();
                long seed = 1;
                for (TestSet.Item it : sub) {
                    BufferedImage img = ImageIO.read(it.image().toFile());
                    if (img == null) continue;
                    BufferedImage cimg = Corruptions.apply(cname, img, seed++);
                    rr.add(new Metrics.ImageResult(it.image().toString(), runner.run(cimg),
                            GroundTruth.read(it.label(), img.getWidth(), img.getHeight())));
                }
                s.robustMap50.put(cname, Metrics.meanAP(rr, 2, 0.5));
                LOG.info(name + ": robustness " + cname + " mAP50=" + String.format("%.3f", s.robustMap50.get(cname)));
            }
        }
        return s;
    }

    /** Class mask = union of instance masks; boxes are filled only for models without a mask head. */
    static boolean[] union(List<Detection> ds, int cls, int w, int h, boolean masksOnly) {
        boolean[] u = new boolean[w * h];
        for (Detection d : ds) {
            if (d.cls != cls) continue;
            if (masksOnly && d.mask == null) continue;
            if (d.mask != null && d.maskW == w && d.maskH == h) {
                for (int i = 0; i < u.length; i++) if (d.mask[i]) u[i] = true;
            } else {
                for (int y = (int) Math.max(0, d.y1); y < Math.min(h, d.y2); y++)
                    for (int x = (int) Math.max(0, d.x1); x < Math.min(w, d.x2); x++) u[y * w + x] = true;
            }
        }
        return u;
    }

    static double nanMean(double... v) {
        double s = 0;
        int k = 0;
        for (double x : v) if (!Double.isNaN(x)) { s += x; k++; }
        return k == 0 ? Double.NaN : s / k;
    }
}
