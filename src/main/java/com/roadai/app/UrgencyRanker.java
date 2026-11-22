package com.roadai.app;

import com.roadai.eval.TestSet;
import com.roadai.infer.DeteriorationModel;
import com.roadai.infer.Detection;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Maintenance-urgency ranking per road segment:
 * urgency = 100 * (0.45 * current condition from today's detections
 *                + 0.35 * LSTM-forecast condition in 6 months
 *                + 0.20 * traffic importance of the road class).
 */
public final class UrgencyRanker {
    public static final int HORIZON = 6;

    public record SegmentRank(String segmentId, String roadClass, double lat, double lon, int detections,
                              int worstSeverity, double current, double forecast6, double urgency, String priority) {}

    public static double trafficWeight(String roadClass) {
        return switch (roadClass.toLowerCase()) {
            case "arterial" -> 1.0;
            case "collector" -> 0.7;
            default -> 0.4;
        };
    }

    /** Damage weight per severity band (low, medium, high). */
    static final double[] SEV_WEIGHT = {0.1, 0.25, 0.5};

    /**
     * Condition index in [0,1] from today's detections: 1 - exp(-sum of severity weights).
     * One high-severity defect -> 0.39, two -> 0.63, five -> 0.92; never saturates abruptly,
     * so segments with more / worse damage keep ranking higher.
     */
    public static double currentIndex(List<Detection> dets) {
        double s = 0;
        for (Detection d : dets) s += d.severity >= 0 ? SEV_WEIGHT[d.severity] : SEV_WEIGHT[0];
        return 1 - Math.exp(-s);
    }

    public static String priority(double urgency) {
        return urgency >= 70 ? "P1 repair within 48 h" : urgency >= 50 ? "P2 repair within 2 weeks" : "P3 planned maintenance";
    }

    /** segment_id -> T x 5 history (condition, rainfall, traffic, month_sin, month_cos), oldest first. */
    public static Map<String, double[][]> readHistory(Path csv) throws IOException {
        Map<String, List<double[]>> tmp = new HashMap<>();
        if (!Files.exists(csv)) return new HashMap<>();
        List<String> lines = Files.readAllLines(csv);
        for (int i = 1; i < lines.size(); i++) {
            String[] t = lines.get(i).split(",");
            if (t.length < 7) continue;
            tmp.computeIfAbsent(t[0], k -> new ArrayList<>()).add(new double[]{
                    Double.parseDouble(t[2]), Double.parseDouble(t[3]), Double.parseDouble(t[4]),
                    Double.parseDouble(t[5]), Double.parseDouble(t[6])});
        }
        Map<String, double[][]> out = new HashMap<>();
        tmp.forEach((k, v) -> out.put(k, v.toArray(new double[0][])));
        return out;
    }

    public static List<SegmentRank> rank(Map<String, List<Detection>> detsBySegment, Map<String, TestSet.Meta> metaBySegment,
                                         Map<String, double[][]> history, DeteriorationModel lstm) throws Exception {
        List<SegmentRank> out = new ArrayList<>();
        for (var e : metaBySegment.entrySet()) {
            String seg = e.getKey();
            TestSet.Meta m = e.getValue();
            List<Detection> dets = detsBySegment.getOrDefault(seg, List.of());
            double cur = currentIndex(dets);
            double[][] hist = history.get(seg);
            double f6;
            if (hist != null && hist.length > 1) {
                // forecast condition index in 6 months (do-nothing scenario)
                // The LSTM forecasts from the segment's inspection/condition history, climate and traffic;
                // today's detections enter through `cur`. Keeping the two separate avoids mixing scales.
                double[] f = lstm.forecast(hist, HORIZON);
                f6 = f[f.length - 1];
            } else {
                f6 = Math.min(1, cur * 1.2);
            }
            double urg = 100 * (0.45 * cur + 0.35 * f6 + 0.20 * trafficWeight(m.roadClass()));
            int worst = dets.stream().mapToInt(d -> d.severity).max().orElse(-1);
            out.add(new SegmentRank(seg, m.roadClass(), m.trueLat(), m.trueLon(), dets.size(), worst, cur, f6, urg, priority(urg)));
        }
        out.sort((a, b) -> a.urgency() != b.urgency() ? Double.compare(b.urgency(), a.urgency())
                : Integer.compare(b.detections(), a.detections()));
        return out;
    }

    public static void writeCsv(List<SegmentRank> r, Path p) throws IOException {
        StringBuilder sb = new StringBuilder("rank,segment_id,road_class,lat,lon,detections,worst_severity,current_index,forecast_6m,urgency,priority\n");
        int k = 1;
        for (SegmentRank s : r) {
            sb.append(String.format(java.util.Locale.ROOT, "%d,%s,%s,%.6f,%.6f,%d,%s,%.3f,%.3f,%.1f,%s%n", k++, s.segmentId(), s.roadClass(),
                    s.lat(), s.lon(), s.detections(), s.worstSeverity() >= 0 ? Detection.SEVERITY[s.worstSeverity()] : "none",
                    s.current(), s.forecast6(), s.urgency(), s.priority()));
        }
        Files.createDirectories(p.toAbsolutePath().getParent());
        Files.writeString(p, sb.toString());
    }
}
