package com.roadai.infer;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** Greedy class-aware non-maximum suppression. */
public final class Nms {
    private Nms() {}

    public static double iou(double ax1, double ay1, double ax2, double ay2, double bx1, double by1, double bx2, double by2) {
        double iw = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
        double ih = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
        double inter = iw * ih;
        double uni = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
        return uni <= 0 ? 0 : inter / uni;
    }

    public static double iou(Detection a, Detection b) { return iou(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2); }

    /** @return indices of kept items, sorted by descending score */
    public static List<Integer> run(List<Detection> dets, double iouThr, int maxDet) {
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < dets.size(); i++) order.add(i);
        order.sort(Comparator.comparingDouble((Integer i) -> -dets.get(i).score));
        boolean[] dead = new boolean[dets.size()];
        List<Integer> keep = new ArrayList<>();
        for (int a = 0; a < order.size() && keep.size() < maxDet; a++) {
            int i = order.get(a);
            if (dead[i]) continue;
            keep.add(i);
            for (int b = a + 1; b < order.size(); b++) {
                int j = order.get(b);
                if (!dead[j] && dets.get(i).cls == dets.get(j).cls && iou(dets.get(i), dets.get(j)) > iouThr) dead[j] = true;
            }
        }
        return keep;
    }
}
