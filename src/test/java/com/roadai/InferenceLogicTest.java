package com.roadai;

import com.roadai.app.UrgencyRanker;
import com.roadai.eval.GroundTruth;
import com.roadai.eval.Metrics;
import com.roadai.infer.Detection;
import com.roadai.infer.Geo;
import com.roadai.infer.Letterbox;
import com.roadai.infer.Nms;
import com.roadai.infer.Severity;
import com.roadai.infer.TorchvisionDecoder;
import com.roadai.infer.YoloSegDecoder;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class InferenceLogicTest {
    @Test void letterboxMapsBackToSource() {
        Letterbox lb = new Letterbox(1280, 720, 512);
        assertEquals(0.4, lb.scale, 1e-9);
        assertEquals(0, lb.padX);
        assertEquals((512 - 288) / 2, lb.padY);
        assertEquals(640, lb.toSrcX(256), 1e-9);
        assertEquals(360, lb.toSrcY(256), 1e-9);
    }

    @Test void nmsSuppressesOverlapsOfSameClassOnly() {
        List<Detection> d = new ArrayList<>(List.of(new Detection(0, 0, 10, 10, 0.9, 0),
                new Detection(1, 1, 11, 11, 0.8, 0), new Detection(1, 1, 11, 11, 0.7, 1), new Detection(50, 50, 60, 60, 0.6, 0)));
        assertEquals(List.of(0, 2, 3), Nms.run(d, 0.5, 10));
        assertEquals(1.0 / 7, Nms.iou(0, 0, 2, 2, 1, 1, 3, 3), 1e-12);
    }

    @Test void yoloDecoderReadsColumnMajorOutputAndMasks() {
        int nc = 2, nm = 1, n = 3, rows = 4 + nc + nm, mh = 4, mw = 4;
        float[] out = new float[rows * n];
        // anchor 1: pothole at centre (32,32) size 16 in a 64x64 input
        float[][] cols = {{10, 10, 4, 4, 0.1f, 0.05f, 1}, {32, 32, 16, 16, 0.9f, 0.1f, 1}, {50, 50, 8, 8, 0.2f, 0.6f, -1}};
        for (int j = 0; j < n; j++) for (int r = 0; r < rows; r++) out[r * n + j] = cols[j][r];
        float[] protos = new float[mh * mw];
        java.util.Arrays.fill(protos, 2f); // positive logits everywhere
        Letterbox lb = new Letterbox(64, 64, 64);
        List<Detection> d = YoloSegDecoder.decode(out, rows, n, nc, protos, nm, mh, mw, lb, 0.25, 0.5, 10);
        assertEquals(2, d.size());
        Detection p = d.get(0);
        assertEquals(0, p.cls);
        assertEquals(24, p.x1, 1e-6);
        assertEquals(40, p.y2, 1e-6);
        assertNotNull(p.mask);
        assertTrue(p.mask[32 * 64 + 32]);
        assertTrue(!p.mask[2 * 64 + 2], "mask must be cropped to the box");
        assertEquals(1, d.get(1).cls);
        assertTrue(d.get(1).maskPixels() == 0, "negative coefficient -> empty mask");
    }

    @Test void torchvisionDecoderShiftsLabelsAndFilters() {
        Letterbox lb = new Letterbox(100, 100, 100);
        List<Detection> d = TorchvisionDecoder.decode(new float[]{0, 0, 10, 10, 5, 5, 20, 20}, new float[]{0.9f, 0.1f},
                new long[]{2, 1}, lb, 0.3, 10);
        assertEquals(1, d.size());
        assertEquals(1, d.get(0).cls);
    }

    @Test void averagePrecisionKnownCases() {
        Detection g1 = new Detection(0, 0, 10, 10, 1, 0), g2 = new Detection(20, 20, 30, 30, 1, 0);
        List<Metrics.ImageResult> perfect = List.of(new Metrics.ImageResult("a",
                List.of(new Detection(0, 0, 10, 10, 0.9, 0), new Detection(20, 20, 30, 30, 0.8, 0)), List.of(g1, g2)));
        assertEquals(1.0, Metrics.averagePrecision(perfect, 0, 0.5), 1e-12);
        // one TP at high score, one FP, second GT missed -> AP = 0.5
        List<Metrics.ImageResult> half = List.of(new Metrics.ImageResult("b",
                List.of(new Detection(0, 0, 10, 10, 0.9, 0), new Detection(60, 60, 70, 70, 0.8, 0)), List.of(g1, g2)));
        assertEquals(0.5, Metrics.averagePrecision(half, 0, 0.5), 1e-12);
        assertTrue(Double.isNaN(Metrics.averagePrecision(half, 1, 0.5)));
    }

    @Test void macroF1AndPercentile() {
        assertEquals(1.0, Metrics.macroF1(new int[]{0, 1, 2}, new int[]{0, 1, 2}, 3), 1e-12);
        assertEquals(2.0 / 3, Metrics.macroF1(new int[]{0, 1, 2}, new int[]{0, 1, -1}, 3), 1e-12);
        assertEquals(2.5, Metrics.percentile(new double[]{1, 2, 3, 4}, 0.5), 1e-12);
    }

    @Test void haversineAndOffsetsAgree() {
        double[] p = Geo.offset(30.3165, 78.0322, 90, 100, 0); // 100 m east
        assertEquals(100, Geo.haversine(30.3165, 78.0322, p[0], p[1]), 0.05);
        double[] q = Geo.offset(30.3165, 78.0322, 0, 0, 50);   // 50 m right of north = east
        assertTrue(q[1] > 78.0322);
        Geo.Camera cam = Geo.Camera.dashcam();
        double[] near = cam.groundPoint(0.5, 1.0), far = cam.groundPoint(0.5, 0.6);
        assertTrue(near[0] < far[0], "lower pixels are closer to the camera");
        assertEquals(0, near[1], 1e-9);
    }

    @Test void severityBandsAndRasterisation() throws Exception {
        Severity s = Severity.defaults();
        assertEquals(0, s.level(0, 0.005));
        assertEquals(1, s.level(0, 0.02));
        assertEquals(2, s.level(0, 0.2));
        Path dir = Files.createTempDirectory("gt");
        Path lab = dir.resolve("a.txt");
        Files.writeString(lab, "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n1 0.5 0.5 0.2 0.2\n");
        List<Detection> gt = GroundTruth.read(lab, 100, 100);
        assertEquals(2, gt.size());
        assertEquals(2500, gt.get(0).maskPixels(), 120);
        assertEquals(0.25, s.score(gt.get(0), 100, 100), 0.02);
        assertEquals(40, gt.get(1).x1, 1e-9);
    }

    @Test void urgencyPrefersSevereArterialRoads() {
        Detection high = new Detection(0, 0, 1, 1, 0.9, 0);
        high.severity = 2;
        assertTrue(UrgencyRanker.currentIndex(List.of(high)) > UrgencyRanker.currentIndex(List.of()));
        assertTrue(UrgencyRanker.trafficWeight("arterial") > UrgencyRanker.trafficWeight("local"));
        assertTrue(UrgencyRanker.priority(80).startsWith("P1"));
    }
}
