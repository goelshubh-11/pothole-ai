package com.roadai.infer;

import java.util.ArrayList;
import java.util.List;

/**
 * Decodes Ultralytics YOLOv8/YOLO11 segmentation ONNX output.
 * output0: [1, 4 + nc + nm, N] rows = (cx, cy, w, h, class scores..., mask coeffs...) in input pixels.
 * output1: [1, nm, mh, mw] mask prototypes. Instance mask = sigmoid(coeffs . protos), cropped to box.
 * Also works for detection-only YOLO models (nm = 0, protos = null).
 */
public final class YoloSegDecoder {
    private YoloSegDecoder() {}

    public static List<Detection> decode(float[] out0, int rows, int n, int nc,
                                         float[] protos, int nm, int mh, int mw,
                                         Letterbox lb, double conf, double iouThr, int maxDet) {
        List<Detection> cand = new ArrayList<>();
        List<float[]> coeffs = new ArrayList<>();
        for (int j = 0; j < n; j++) {
            int best = -1;
            double bs = conf;
            for (int c = 0; c < nc; c++) {
                double s = out0[(4 + c) * n + j];
                if (s > bs) { bs = s; best = c; }
            }
            if (best < 0) continue;
            double cx = out0[j], cy = out0[n + j], w = out0[2 * n + j], h = out0[3 * n + j];
            Detection d = new Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, bs, best);
            cand.add(d);
            float[] k = new float[nm];
            for (int m = 0; m < nm; m++) k[m] = out0[(4 + nc + m) * n + j];
            coeffs.add(k);
        }
        List<Integer> keep = Nms.run(cand, iouThr, maxDet);
        List<Detection> out = new ArrayList<>();
        for (int idx : keep) {
            Detection d = cand.get(idx);
            boolean[] maskSrc = null;
            if (protos != null && nm > 0) maskSrc = instanceMask(coeffs.get(idx), protos, nm, mh, mw, d, lb);
            // map box from letterboxed input space to source image
            d.x1 = lb.toSrcX(d.x1); d.x2 = lb.toSrcX(d.x2);
            d.y1 = lb.toSrcY(d.y1); d.y2 = lb.toSrcY(d.y2);
            if (maskSrc != null) { d.mask = maskSrc; d.maskW = lb.srcW; d.maskH = lb.srcH; }
            out.add(d);
        }
        return out;
    }

    /** Build the mask directly at source resolution by sampling the prototype grid (bilinear). */
    static boolean[] instanceMask(float[] k, float[] protos, int nm, int mh, int mw, Detection dIn, Letterbox lb) {
        // logits on the prototype grid
        int plane = mh * mw;
        float[] logit = new float[plane];
        for (int m = 0; m < nm; m++) {
            float c = k[m];
            int off = m * plane;
            for (int i = 0; i < plane; i++) logit[i] += c * protos[off + i];
        }
        boolean[] mask = new boolean[lb.srcW * lb.srcH];
        double sx = (double) mw / lb.size, sy = (double) mh / lb.size;
        for (int y = 0; y < lb.srcH; y++) {
            double iy = y * lb.scale + lb.padY;               // input-space y
            if (iy < dIn.y1 || iy > dIn.y2) continue;           // crop to box
            for (int x = 0; x < lb.srcW; x++) {
                double ix = x * lb.scale + lb.padX;
                if (ix < dIn.x1 || ix > dIn.x2) continue;
                double v = bilinear(logit, mw, mh, ix * sx - 0.5, iy * sy - 0.5);
                mask[y * lb.srcW + x] = v > 0; // sigmoid(v) > 0.5
            }
        }
        return mask;
    }

    static double bilinear(float[] g, int w, int h, double x, double y) {
        x = Math.max(0, Math.min(w - 1, x));
        y = Math.max(0, Math.min(h - 1, y));
        int x0 = (int) x, y0 = (int) y, x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
        double fx = x - x0, fy = y - y0;
        return g[y0 * w + x0] * (1 - fx) * (1 - fy) + g[y0 * w + x1] * fx * (1 - fy)
                + g[y1 * w + x0] * (1 - fx) * fy + g[y1 * w + x1] * fx * fy;
    }
}
