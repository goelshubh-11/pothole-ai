package com.roadai.eval;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/** Test images + YOLO labels + simulated GPS metadata (written by training/prepare_data.py). */
public final class TestSet {
    public record Meta(String image, String segmentId, String roadClass, double trueLat, double trueLon,
                       double gpsLat, double gpsLon, double heading) {}

    public record Item(Path image, Path label, Meta meta) {}

    public final List<Item> items = new ArrayList<>();

    public static TestSet load(Path imagesDir, Path labelsDir, Path metaCsv, int max) throws IOException {
        if (!Files.isDirectory(imagesDir)) throw new IOException("test images not found: " + imagesDir.toAbsolutePath()
                + " (run training/prepare_data.py first)");
        Map<String, Meta> meta = readMeta(metaCsv);
        TestSet ts = new TestSet();
        List<Item> all = new ArrayList<>();
        try (Stream<Path> s = Files.list(imagesDir)) {
            for (Path p : s.sorted().toList()) {
                String fn = p.getFileName().toString().toLowerCase();
                if (!(fn.endsWith(".jpg") || fn.endsWith(".jpeg") || fn.endsWith(".png"))) continue;
                String stem = p.getFileName().toString().replaceFirst("\\.[^.]+$", "");
                all.add(new Item(p, labelsDir.resolve(stem + ".txt"), meta.get(p.getFileName().toString())));
            }
        }
        // Proportional interleave by source (file-name prefix, e.g. pothole_ / crack_) so that any prefix of
        // the list - a max_images subset or the robustness subset - keeps the class mix of the full split.
        ts.items.addAll(interleave(all));
        if (max > 0 && ts.items.size() > max) ts.items.subList(max, ts.items.size()).clear();
        return ts;
    }

    static List<Item> interleave(List<Item> all) {
        Map<String, List<Item>> bySrc = new java.util.TreeMap<>();
        for (Item it : all) {
            String n = it.image().getFileName().toString();
            String src = n.contains("_") ? n.substring(0, n.indexOf('_')) : "all";
            bySrc.computeIfAbsent(src, k -> new ArrayList<>()).add(it);
        }
        List<Item> out = new ArrayList<>();
        Map<String, Integer> taken = new HashMap<>();
        while (out.size() < all.size()) {
            String best = null;
            double lag = Double.NEGATIVE_INFINITY;
            for (var e : bySrc.entrySet()) {
                int t = taken.getOrDefault(e.getKey(), 0);
                if (t >= e.getValue().size()) continue;
                double want = (out.size() + 1.0) * e.getValue().size() / all.size() - t; // how far behind its share
                if (want > lag) { lag = want; best = e.getKey(); }
            }
            int t = taken.getOrDefault(best, 0);
            out.add(bySrc.get(best).get(t));
            taken.put(best, t + 1);
        }
        return out;
    }

    /** Source counts, e.g. {crack=199, pothole=44}. */
    public Map<String, Integer> sourceCounts() {
        Map<String, Integer> m = new java.util.TreeMap<>();
        for (Item it : items) {
            String n = it.image().getFileName().toString();
            m.merge(n.contains("_") ? n.substring(0, n.indexOf('_')) : "all", 1, Integer::sum);
        }
        return m;
    }

    public static Map<String, Meta> readMeta(Path csv) throws IOException {
        Map<String, Meta> m = new HashMap<>();
        if (csv == null || !Files.exists(csv)) return m;
        List<String> lines = Files.readAllLines(csv);
        for (int i = 1; i < lines.size(); i++) {
            String[] t = lines.get(i).split(",");
            if (t.length < 8) continue;
            m.put(t[0], new Meta(t[0], t[1], t[2], Double.parseDouble(t[3]), Double.parseDouble(t[4]),
                    Double.parseDouble(t[5]), Double.parseDouble(t[6]), Double.parseDouble(t[7])));
        }
        return m;
    }
}
