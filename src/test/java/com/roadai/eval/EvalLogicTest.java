package com.roadai.eval;

import com.roadai.infer.Detection;
import com.roadai.infer.Severity;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EvalLogicTest {
    @Test void interleaveKeepsClassMixInEveryPrefix() {
        List<TestSet.Item> all = new ArrayList<>();
        for (int i = 0; i < 199; i++) all.add(new TestSet.Item(Path.of("crack_" + i + ".jpg"), null, null));
        for (int i = 0; i < 44; i++) all.add(new TestSet.Item(Path.of("pothole_" + i + ".jpg"), null, null));
        List<TestSet.Item> out = TestSet.interleave(all);
        assertEquals(243, out.size());
        long potholesIn60 = out.subList(0, 60).stream().filter(it -> it.image().toString().startsWith("pothole")).count();
        assertTrue(potholesIn60 >= 10 && potholesIn60 <= 12, "expected ~11 potholes in first 60, got " + potholesIn60);
        long potholesIn200 = out.subList(0, 200).stream().filter(it -> it.image().toString().startsWith("pothole")).count();
        assertTrue(potholesIn200 >= 35, "subset of 200 must keep the pothole share, got " + potholesIn200);
    }

    @Test void confidenceSweepPicksTheThresholdThatRemovesFalsePositives() throws Exception {
        // every image: one GT box found with score 0.8 and a false positive with score 0.3
        TestSet ts = new TestSet();
        List<Metrics.ImageResult> res = new ArrayList<>();
        for (int i = 0; i < 20; i++) {
            Detection gt = new Detection(10, 10, 40, 40, 1, 0);
            res.add(new Metrics.ImageResult("x", List.of(new Detection(11, 10, 41, 40, 0.8, 0), new Detection(60, 60, 90, 90, 0.3, 0)), List.of(gt)));
        }
        int[] low = Calibrator.counts(res, 0.25), high = Calibrator.counts(res, 0.5);
        assertEquals(20, low[0]); assertEquals(20, low[1]); assertEquals(0, low[2]);
        assertEquals(20, high[0]); assertEquals(0, high[1]);
        assertTrue(ts.items.isEmpty());
    }

    @Test void severityAccuracyUsesBands() {
        List<double[]> pairs = List.of(new double[]{0.001, 0}, new double[]{0.01, 1}, new double[]{0.05, 2}, new double[]{0.05, 1});
        assertEquals(0.75, Calibrator.accuracy(pairs, new double[]{0.005, 0.02}), 1e-12);
        assertEquals(0.5, Calibrator.accuracy(pairs, new double[]{0.02, 0.1}), 1e-12);
        assertEquals(0.75, Calibrator.accuracy(pairs, Severity.defaults().thresholds[0]), 1e-12);
    }
}
