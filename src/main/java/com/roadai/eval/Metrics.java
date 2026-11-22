package com.roadai.eval;

import com.roadai.infer.Detection;
import com.roadai.infer.Nms;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Detection / segmentation / classification metrics. */
public final class Metrics {
    private Metrics() {}

    /** Predictions and ground truth for one image. */
    public record ImageResult(String id, List<Detection> preds, List<Detection> gt) {}

    /** VOC-style all-point interpolated average precision for one class at one IoU threshold. */
    public static double averagePrecision(List<ImageResult> results, int cls, double iouThr) {
        record Scored(double score, boolean tp) {}
        List<Scored> list = new ArrayList<>();
        int nGt = 0;
        for (ImageResult r : results) {
            List<Detection> gts = r.gt().stream().filter(g -> g.cls == cls).toList();
            nGt += gts.size();
            boolean[] used = new boolean[gts.size()];
            List<Detection> ps = new ArrayList<>(r.preds().stream().filter(p -> p.cls == cls).toList());
            ps.sort((a, b) -> Double.compare(b.score, a.score));
            for (Detection p : ps) {
                int best = -1;
                double bi = iouThr;
                for (int j = 0; j < gts.size(); j++) {
                    if (used[j]) continue;
                    double i = Nms.iou(p, gts.get(j));
                    if (i >= bi) { bi = i; best = j; }
                }
                if (best >= 0) used[best] = true;
                list.add(new Scored(p.score, best >= 0));
            }
        }
        if (nGt == 0) return Double.NaN;
        list.sort((a, b) -> Double.compare(b.score(), a.score()));
        double[] prec = new double[list.size()], rec = new double[list.size()];
        int tp = 0;
        for (int i = 0; i < list.size(); i++) {
            if (list.get(i).tp()) tp++;
            prec[i] = (double) tp / (i + 1);
            rec[i] = (double) tp / nGt;
        }
        return apFromPR(prec, rec);
    }

    static double apFromPR(double[] prec, double[] rec) {
        int n = prec.length;
        double[] mrec = new double[n + 2], mpre = new double[n + 2];
        mrec[0] = 0; mpre[0] = 1;
        for (int i = 0; i < n; i++) { mrec[i + 1] = rec[i]; mpre[i + 1] = prec[i]; }
        mrec[n + 1] = 1; mpre[n + 1] = 0;
        for (int i = n; i >= 0; i--) mpre[i] = Math.max(mpre[i], mpre[i + 1]);
        double ap = 0;
        for (int i = 1; i < n + 2; i++) ap += (mrec[i] - mrec[i - 1]) * mpre[i];
        return ap;
    }

    public static double meanAP(List<ImageResult> results, int classes, double iouThr) {
        double s = 0;
        int k = 0;
        for (int c = 0; c < classes; c++) {
            double ap = averagePrecision(results, c, iouThr);
            if (!Double.isNaN(ap)) { s += ap; k++; }
        }
        return k == 0 ? Double.NaN : s / k;
    }

    /** COCO-style mAP averaged over IoU 0.50:0.05:0.95. */
    public static double meanAP5095(List<ImageResult> results, int classes) {
        double s = 0;
        for (int i = 0; i < 10; i++) s += meanAP(results, classes, 0.5 + 0.05 * i);
        return s / 10;
    }

    /** Macro F1 over `k` labels, given true/pred label arrays (pred may contain -1 = missed). */
    public static double macroF1(int[] truth, int[] pred, int k) {
        double sum = 0;
        int counted = 0;
        for (int c = 0; c < k; c++) {
            int tp = 0, fp = 0, fn = 0;
            for (int i = 0; i < truth.length; i++) {
                if (pred[i] == c && truth[i] == c) tp++;
                else if (pred[i] == c) fp++;
                else if (truth[i] == c) fn++;
            }
            if (tp + fp + fn == 0) continue;
            sum += tp == 0 ? 0 : 2.0 * tp / (2.0 * tp + fp + fn);
            counted++;
        }
        return counted == 0 ? Double.NaN : sum / counted;
    }

    public static double percentile(double[] v, double q) {
        if (v.length == 0) return Double.NaN;
        double[] s = v.clone();
        Arrays.sort(s);
        double pos = q * (s.length - 1);
        int lo = (int) Math.floor(pos), hi = (int) Math.ceil(pos);
        return s[lo] + (s[hi] - s[lo]) * (pos - lo);
    }

    public static double mean(double[] v) {
        double s = 0;
        for (double x : v) s += x;
        return v.length == 0 ? Double.NaN : s / v.length;
    }

    /** Greedy one-to-one matching of predictions to GT by IoU (class-agnostic if classAware=false). */
    public static int[] match(List<Detection> preds, List<Detection> gt, double thr, boolean classAware) {
        int[] gtToPred = new int[gt.size()];
        Arrays.fill(gtToPred, -1);
        boolean[] used = new boolean[preds.size()];
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < preds.size(); i++) order.add(i);
        order.sort((a, b) -> Double.compare(preds.get(b).score, preds.get(a).score));
        for (int pi : order) {
            int best = -1;
            double bi = thr;
            for (int g = 0; g < gt.size(); g++) {
                if (gtToPred[g] >= 0) continue;
                if (classAware && gt.get(g).cls != preds.get(pi).cls) continue;
                double i = Nms.iou(preds.get(pi), gt.get(g));
                if (i >= bi) { bi = i; best = g; }
            }
            if (best >= 0) { gtToPred[best] = pi; used[pi] = true; }
        }
        return gtToPred;
    }
}
