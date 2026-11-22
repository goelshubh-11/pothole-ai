package com.roadai.infer;

import java.util.ArrayList;
import java.util.List;

/**
 * Decodes torchvision detection models exported by training/export_onnx.py
 * (RetinaNet / Faster R-CNN, ResNet-50-FPN). The export wrapper already applies
 * score filtering + NMS, so outputs are boxes [N,4] (x1,y1,x2,y2 in input px),
 * scores [N], labels [N] with label 1 = pothole, 2 = crack (0 is background).
 */
public final class TorchvisionDecoder {
    private TorchvisionDecoder() {}

    public static List<Detection> decode(float[] boxes, float[] scores, long[] labels, Letterbox lb, double conf, int maxDet) {
        List<Detection> out = new ArrayList<>();
        for (int i = 0; i < scores.length && out.size() < maxDet; i++) {
            if (scores[i] < conf || labels[i] < 1) continue;
            out.add(new Detection(lb.toSrcX(boxes[4 * i]), lb.toSrcY(boxes[4 * i + 1]),
                    lb.toSrcX(boxes[4 * i + 2]), lb.toSrcY(boxes[4 * i + 3]), scores[i], (int) labels[i] - 1));
        }
        return out;
    }
}
