package com.roadai.app;

import com.roadai.data.PatchDataset;
import com.roadai.eval.Calibrator;
import com.roadai.eval.Evaluator;
import com.roadai.eval.TestSet;
import com.roadai.experiments.FundamentalsStudy;
import com.roadai.experiments.SandboxDemo;
import com.roadai.infer.DeteriorationModel;
import com.roadai.infer.Detection;
import com.roadai.infer.DetectorBackend;
import com.roadai.infer.Pipeline;
import com.roadai.infer.Severity;
import com.roadai.viz.Overlay;
import com.roadai.viz.Png;
import com.roadai.viz.Report;
import com.roadai.viz.Svg;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.logging.FileHandler;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.logging.SimpleFormatter;
import java.util.stream.Stream;

/** Command-line entry point. Run without arguments for help. */
public final class Main {
    private static final Logger LOG = Logger.getLogger("roadai");

    static final String HELP = """
            Urban Pothole and Road Damage Assessment System

            usage: java -jar pothole-ai.jar <command> [options] [--key=value ...]

            commands
              fundamentals            tensor sandbox, SVD, gradient checks, neurons, MLP, optimisers,
                                      ablations, Hebbian/competitive/error-correction/RBM  (no models needed)
              infer --input PATH      detect + segment + severity on an image or a folder of frames
                    [--gps CSV]       optional CSV: image,lat,lon,heading  -> geotagged detections
                    [--out DIR]
              evaluate                evaluate the configured pipeline on the test split
              benchmark               evaluate every model in benchmark.models + the pipeline, go/no-go
              calibrate               tune confidence + severity thresholds per model on the VALIDATION split
                                      (writes models/calibration.properties; used by all later commands)
              rank                    rank road segments by maintenance urgency (detections + LSTM forecast)
              gui                     lightweight Swing viewer
              all                     [calibrate if needed] + fundamentals + benchmark + rank + reports/index.html

            options
              --config=PATH           properties file (default config/app.properties)
              --key=value             override any config key, e.g. --pipeline.detector=yoloseg --conf=0.3
            """;

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        if (args.length == 0 || args[0].equals("-h") || args[0].equals("--help")) {
            System.out.println(HELP);
            return;
        }
        String cmd = args[0];
        Map<String, String> named = new HashMap<>();
        List<String> overrides = new ArrayList<>();
        Path configPath = Path.of("config/app.properties");
        for (int i = 1; i < args.length; i++) {
            String a = args[i];
            if (a.startsWith("--config=")) configPath = Path.of(a.substring(9));
            else if (a.contains("=")) overrides.add(a);
            else if (a.startsWith("--") && i + 1 < args.length) named.put(a.substring(2), args[++i]);
        }
        Config cfg = Config.load(configPath, overrides);
        Path out = cfg.path("out.dir");
        setupLogging(out);
        writeRunInfo(cfg, out, cmd);
        switch (cmd) {
            case "fundamentals" -> fundamentals(cfg, out.resolve("fundamentals"));
            case "infer" -> infer(cfg, Path.of(required(named, "input")), named.get("gps"),
                    Path.of(named.getOrDefault("out", out.resolve("inference").toString())));
            case "evaluate" -> evaluate(cfg, out.resolve("evaluation"));
            case "benchmark" -> benchmark(cfg, out.resolve("benchmark"));
            case "rank" -> rank(cfg, out.resolve("ranking"));
            case "gui" -> GuiViewer.launch(cfg);
            case "calibrate" -> calibrate(cfg, out.resolve("calibration"));
            case "all" -> {
                if (Files.isDirectory(cfg.path("data.val.images")) && !Files.exists(Path.of(cfg.get("calibration.file")))) {
                    calibrate(cfg, out.resolve("calibration"));
                    cfg = Config.load(configPath, overrides);   // pick up the calibrated thresholds
                }
                fundamentals(cfg, out.resolve("fundamentals"));
                benchmark(cfg, out.resolve("benchmark"));
                rank(cfg, out.resolve("ranking"));
                index(out);
            }
            default -> { System.err.println("unknown command " + cmd); System.out.println(HELP); System.exit(2); }
        }
    }

    static String required(Map<String, String> m, String k) {
        if (!m.containsKey(k)) throw new IllegalArgumentException("missing --" + k);
        return m.get(k);
    }

    // ------------------------------------------------------------------ fundamentals
    static void fundamentals(Config cfg, Path dir) throws IOException {
        LOG.info("running fundamentals module -> " + dir);
        Report rep = new Report("Neural-network fundamentals (pure Java)");
        SandboxDemo.run(dir, rep);
        PatchDataset.Splits data = PatchDataset.loadOrSynthesize(cfg.path("data.dir"),
                cfg.getInt("fundamentals.synthetic_per_class"), cfg.getInt("seed"));
        new FundamentalsStudy(dir, rep, data, cfg.getInt("fundamentals.epochs")).runAll();
        rep.write(dir, "index");
        LOG.info("fundamentals report: " + dir.resolve("index.html"));
    }

    // ------------------------------------------------------------------ inference
    static void infer(Config cfg, Path input, String gpsCsv, Path outDir) throws Exception {
        Map<String, double[]> poses = new HashMap<>();
        if (gpsCsv != null) {
            List<String> lines = Files.readAllLines(Path.of(gpsCsv));
            for (int i = 1; i < lines.size(); i++) {
                String[] t = lines.get(i).split(",");
                poses.put(t[0], new double[]{Double.parseDouble(t[1]), Double.parseDouble(t[2]),
                        t.length > 3 ? Double.parseDouble(t[3]) : 0});
            }
        }
        List<Path> imgs = new ArrayList<>();
        if (Files.isDirectory(input)) {
            try (Stream<Path> s = Files.list(input)) {
                s.filter(p -> p.toString().matches("(?i).*\\.(jpg|jpeg|png)$")).sorted().forEach(imgs::add);
            }
        } else imgs.add(input);
        Files.createDirectories(outDir);
        StringBuilder csv = new StringBuilder("image,class,score,x1,y1,x2,y2,severity,severity_score,lat,lon\n");
        try (Pipeline pl = Pipeline.fromConfig(cfg)) {
            LOG.info("pipeline: " + pl.describe());
            for (Path p : imgs) {
                BufferedImage img = ImageIO.read(p.toFile());
                if (img == null) { LOG.warning("unreadable image " + p); continue; }
                long t0 = System.nanoTime();
                List<Detection> dets = pl.run(img, poses.get(p.getFileName().toString()));
                double ms = (System.nanoTime() - t0) / 1e6;
                String stem = p.getFileName().toString().replaceFirst("\\.[^.]+$", "");
                Png.save(Overlay.draw(img, dets, null), outDir.resolve(stem + "_pred.png"));
                for (Detection d : dets) {
                    csv.append(String.format("%s,%s,%.3f,%.1f,%.1f,%.1f,%.1f,%s,%.5f,%s,%s%n", p.getFileName(), d.className(),
                            d.score, d.x1, d.y1, d.x2, d.y2, d.severityName(), d.severityScore,
                            Double.isNaN(d.lat) ? "" : String.format("%.7f", d.lat), Double.isNaN(d.lon) ? "" : String.format("%.7f", d.lon)));
                }
                System.out.printf("%s: %d defects in %.1f ms %s%n", p.getFileName(), dets.size(), ms, dets);
            }
        }
        Files.writeString(outDir.resolve("detections.csv"), csv.toString());
        LOG.info("wrote " + outDir.resolve("detections.csv"));
    }

    // ------------------------------------------------------------------ evaluation
    static Evaluator.Options options(Config cfg, Path failureDir) {
        return new Evaluator.Options(cfg.getInt("eval.latency_warmup"), cfg.getBool("eval.robustness"), 60,
                cfg.getInt("eval.failure_examples"), failureDir);
    }

    static TestSet testSet(Config cfg) throws IOException {
        return TestSet.load(cfg.path("data.test.images"), cfg.path("data.test.labels"), cfg.path("data.meta"),
                cfg.getInt("eval.max_images"));
    }

    static Evaluator.Summary evaluatePipeline(Config cfg, TestSet ts, Path failureDir) throws Exception {
        try (Pipeline pl = Pipeline.fromConfig(cfg)) {
            long bytes = pl.detector.modelBytes() + (pl.segmenter != null ? pl.segmenter.modelBytes() : 0);
            return Evaluator.evaluate("PIPELINE " + pl.describe(), img -> pl.run(img, null),
                    pl.detector.hasMasks() || pl.segmenter != null, bytes, ts, Severity.load(cfg.path("severity.file")),
                    pl.severity, pl.camera, options(cfg, failureDir));
        }
    }

    static void calibrate(Config cfg, Path dir) throws Exception {
        TestSet val = TestSet.load(cfg.path("data.val.images"), cfg.path("data.val.labels"), null, cfg.getInt("calib.max_images"));
        LOG.info("calibrating on " + val.items.size() + " validation images " + val.sourceCounts());
        Severity gtSev = Severity.load(cfg.path("severity.file"));
        List<Calibrator.Result> rs = new ArrayList<>();
        for (String name : cfg.list("benchmark.models")) {
            if (!Files.exists(cfg.path("model." + name + ".path"))) continue;
            try (DetectorBackend m = Pipeline.openModel(cfg, name, 0.05)) {
                rs.add(Calibrator.calibrate(name, m::detect, val, gtSev, gtSev, Double.NaN));
            }
        }
        // pipeline: detector keeps its calibrated confidence; severity bands are fitted on the fused output
        String det = cfg.get("pipeline.detector"), seg = cfg.get("pipeline.segmenter", "none");
        if (!seg.equalsIgnoreCase("none") && !seg.equalsIgnoreCase(det)) {
            double dConf = rs.stream().filter(r -> r.name.equals(det)).mapToDouble(r -> r.conf).findFirst().orElse(cfg.getDouble("conf"));
            double sConf = rs.stream().filter(r -> r.name.equals(seg)).mapToDouble(r -> r.conf).findFirst().orElse(cfg.getDouble("conf"));
            try (DetectorBackend d = Pipeline.openModel(cfg, det, dConf); DetectorBackend s = Pipeline.openModel(cfg, seg, sConf)) {
                Pipeline pl = new Pipeline(d, s, gtSev, Pipeline.camera(cfg));
                rs.add(Calibrator.calibrate("pipeline", img -> pl.run(img, null), val, gtSev, gtSev, dConf));
            }
        }
        Path file = Path.of(cfg.get("calibration.file"));
        Files.createDirectories(file.toAbsolutePath().getParent());
        Files.writeString(file, Calibrator.toProperties(rs));
        Report rep = new Report("Calibration on the validation split");
        rep.p("Validation images: " + val.items.size() + " " + val.sourceCounts() + ". The test split is not used here, so test metrics stay unbiased. "
                + "Confidence = argmax detection F1 (IoU>=0.5); severity bands = thresholds on the predicted damaged-area fraction that best "
                + "reproduce the ground-truth bands (dataset tertiles) on matched detections.");
        List<List<String>> rows = new ArrayList<>();
        List<Svg.Series> curves = new ArrayList<>();
        for (Calibrator.Result r : rs) {
            rows.add(List.of(r.name, String.format("%.2f", r.conf), f3(r.f1), f3(r.precision), f3(r.recall),
                    r.pairs[0] + " / " + r.pairs[1],
                    f2(r.sevAccBefore[0]) + " -> " + f2(r.sevAccAfter[0]), f2(r.sevAccBefore[1]) + " -> " + f2(r.sevAccAfter[1]),
                    String.format("%.4f / %.4f", r.thresholds[0][0], r.thresholds[0][1]),
                    String.format("%.4f / %.4f", r.thresholds[1][0], r.thresholds[1][1])));
            curves.add(new Svg.Series(r.name, r.confGrid, r.f1Grid));
        }
        rep.table(List.of("model", "conf", "F1", "precision", "recall", "matched pairs pothole/crack", "severity acc pothole",
                "severity acc crack", "pothole t1/t2", "crack t1/t2"), rows);
        Svg.save(Svg.line("Validation detection F1 vs confidence threshold", "confidence", "F1", curves, false), dir.resolve("f1_vs_conf.svg"));
        rep.img("f1_vs_conf.svg", "Chosen threshold = maximum of each curve");
        rep.pre(Calibrator.toProperties(rs));
        rep.write(dir, "index");
        LOG.info("calibration written to " + file);
    }

    static void evaluate(Config cfg, Path dir) throws Exception {
        TestSet ts = testSet(cfg);
        Evaluator.Summary s = evaluatePipeline(cfg, ts, dir.resolve("failures"));
        s.failurePrefix = "failures/";
        Report rep = new Report("Pipeline evaluation");
        summaryReport(rep, s, dir);
        goNoGo(rep, cfg, s, List.of(s));
        rep.write(dir, "index");
    }

    static void benchmark(Config cfg, Path dir) throws Exception {
        TestSet ts = testSet(cfg);
        LOG.info("benchmark on " + ts.items.size() + " test images");
        Severity sev = Severity.load(cfg.path("severity.file"));
        List<Evaluator.Summary> all = new ArrayList<>();
        for (String name : cfg.list("benchmark.models")) {
            Path p = cfg.path("model." + name + ".path");
            if (!Files.exists(p)) { LOG.warning("skip " + name + ": " + p + " not found"); continue; }
            try (DetectorBackend m = Pipeline.openModel(cfg, name)) {
                LOG.info("benchmarking " + name);
                Evaluator.Summary s = Evaluator.evaluate(name, m::detect, m.hasMasks(), m.modelBytes(), ts, sev,
                        Pipeline.predSeverity(cfg, name), Pipeline.camera(cfg), options(cfg, dir.resolve("failures_" + name)));
                s.failurePrefix = "failures_" + name + "/";
                all.add(s);
            }
        }
        Evaluator.Summary pipe = evaluatePipeline(cfg, ts, dir.resolve("pipeline_failures"));
        pipe.failurePrefix = "pipeline_failures/";
        all.add(pipe);

        Report rep = new Report("Benchmark and industry-readiness evaluation");
        rep.p("All numbers below are computed by the Java application on the held-out test split ("
                + ts.items.size() + " images, " + ts.sourceCounts() + ") with ONNX Runtime on CPU, i.e. on the deployment runtime. "
                + (cfg.get("calib." + cfg.get("pipeline.detector") + ".conf", "").isEmpty()
                ? "No calibration file: global conf=" + cfg.get("conf") + " and dataset severity tertiles are used."
                : "Confidence and severity thresholds were calibrated on the validation split (reports/calibration)."));
        List<List<String>> thr = new ArrayList<>();
        for (String name : cfg.list("benchmark.models")) thr.add(List.of(name, String.format("%.2f", Pipeline.conf(cfg, name))));
        rep.table(List.of("model", "confidence threshold used"), thr);
        rep.h2("Model comparison");
        List<List<String>> rows = new ArrayList<>();
        for (Evaluator.Summary s : all) {
            rows.add(List.of(s.name, f3(s.map50), f3(s.map5095), f3(s.apPothole), f3(s.apCrack), f3(s.miou) + (s.masksFromModel ? "" : " (box)"),
                    f3(s.severityF1), f2(s.geoMedian), f1(s.latP50), f1(s.latP95), String.format("%.1f", s.modelBytes / 1048576.0),
                    f3(s.worstRobustDrop())));
        }
        rep.table(List.of("model", "mAP@.5", "mAP@.5:.95", "AP pothole", "AP crack", "seg mIoU", "severity F1",
                "geotag median m", "lat p50 ms", "lat p95 ms", "size MB", "worst robust drop"), rows);
        String[] names = all.stream().map(s -> s.name.length() > 18 ? s.name.substring(0, 18) : s.name).toArray(String[]::new);
        Svg.save(Svg.bar("mAP@0.5 by model", "mAP@0.5", names, all.stream().mapToDouble(s -> s.map50).toArray()), dir.resolve("map50.svg"));
        Svg.save(Svg.bar("CPU latency p95 by model", "ms", names, all.stream().mapToDouble(s -> s.latP95).toArray()), dir.resolve("latency.svg"));
        List<Svg.Series> pts = new ArrayList<>();
        for (Evaluator.Summary s : all) pts.add(new Svg.Series(s.name.length() > 22 ? s.name.substring(0, 22) : s.name,
                new double[]{s.latP95}, new double[]{s.map50}));
        Svg.save(Svg.scatter("Accuracy vs latency trade-off", "latency p95 (ms)", "mAP@0.5", pts), dir.resolve("tradeoff.svg"));
        rep.img("map50.svg", "Detection accuracy");
        rep.img("latency.svg", "Edge latency (CPU, single image)");
        rep.img("tradeoff.svg", "Accuracy / latency trade-off");
        includePythonResults(rep, Path.of(cfg.get("results.dir", "results")));
        for (Evaluator.Summary s : all) {
            rep.h2("Details: " + s.name);
            summaryReport(rep, s, dir);
        }
        goNoGo(rep, cfg, pipe, all);
        rep.write(dir, "index");
        LOG.info("benchmark report: " + dir.resolve("index.html"));
    }

    /** Tables written by the Python training scripts (classification, LSTM, VAE/GAN, training logs). */
    static void includePythonResults(Report rep, Path resultsDir) throws IOException {
        if (!Files.isDirectory(resultsDir)) return;
        try (Stream<Path> s = Files.list(resultsDir)) {
            for (Path p : s.sorted().toList()) {
                if (!p.toString().endsWith(".md")) continue;
                rep.h2("Training-side results: " + p.getFileName());
                rep.pre(Files.readString(p));
            }
        }
    }

    static void summaryReport(Report rep, Evaluator.Summary s, Path dir) throws IOException {
        Map<String, String> m = new LinkedHashMap<>();
        m.put("images / GT instances / predictions", s.images + " / " + s.gtInstances + " / " + s.predInstances);
        m.put("mAP@0.5 (pothole, crack)", f3(s.map50) + "  (" + f3(s.apPothole) + ", " + f3(s.apCrack) + ")");
        m.put("mAP@0.5:0.95", f3(s.map5095));
        m.put("semantic IoU pothole / crack / mean", f3(s.iouPothole) + " / " + f3(s.iouCrack) + " / " + f3(s.miou)
                + (s.masksFromModel ? " (model masks)" : " (filled boxes - model has no mask head)"));
        m.put("severity macro-F1 (missed = wrong) / accuracy on matched", f3(s.severityF1) + " / " + f3(s.severityAccMatched));
        m.put("geotag error median / p90 / mean (m), n", f2(s.geoMedian) + " / " + f2(s.geoP90) + " / " + f2(s.geoMean) + ", n=" + s.geoN);
        m.put("latency p50 / p95 / mean (ms)", f1(s.latP50) + " / " + f1(s.latP95) + " / " + f1(s.latMean));
        m.put("peak JVM heap (MB) / model size (MB)", f1(s.peakHeapMb) + " / " + String.format("%.1f", s.modelBytes / 1048576.0));
        rep.kv(m);
        String safe = s.name.replaceAll("[^A-Za-z0-9]+", "_");
        Svg.save(Svg.matrix("Confusion (rows = truth, IoU>=0.5 class-agnostic)", Evaluator.CM_NAMES, s.confusion), dir.resolve("cm_" + safe + ".svg"));
        rep.img("cm_" + safe + ".svg", "Confusion matrix; 'background/missed' row = false positives, column = missed defects");
        List<List<String>> er = new ArrayList<>();
        s.errors.forEach((k, v) -> er.add(List.of(k, String.valueOf(v))));
        rep.table(List.of("error type", "count"), er);
        if (!s.robustMap50.isEmpty()) {
            List<List<String>> rr = new ArrayList<>();
            rr.add(List.of("clean (same subset)", f3(s.robustCleanMap50), "-"));
            s.robustMap50.forEach((k, v) -> rr.add(List.of(k, f3(v),
                    String.format("%+.1f%%", 100 * (v - s.robustCleanMap50) / Math.max(1e-9, s.robustCleanMap50)))));
            rep.table(List.of("corruption", "mAP@0.5", "change"), rr);
        }
        if (!s.failureImages.isEmpty()) {
            rep.p("Worst failure cases (green = ground truth, coloured = predictions by severity):");
            for (String f : s.failureImages.subList(0, Math.min(4, s.failureImages.size()))) rep.img(s.failurePrefix + f, f);
        }
    }

    static void goNoGo(Report rep, Config cfg, Evaluator.Summary s, List<Evaluator.Summary> all) {
        rep.h2("Go / no-go recommendation");
        record Check(String name, double value, double thr, boolean higherBetter, boolean critical) {
            boolean pass() { return !Double.isNaN(value) && (higherBetter ? value >= thr : value <= thr); }
        }
        List<Check> checks = List.of(
                new Check("mAP@0.5", s.map50, cfg.getDouble("accept.map50"), true, true),
                new Check("severity macro-F1", s.severityF1, cfg.getDouble("accept.severity_f1"), true, true),
                new Check("segmentation mIoU", s.miou, cfg.getDouble("accept.seg_miou"), true, false),
                new Check("geotag median error (m)", s.geoMedian, cfg.getDouble("accept.geotag_median_m"), false, false),
                new Check("latency p95 (ms, CPU)", s.latP95, cfg.getDouble("accept.latency_p95_ms"), false, false),
                new Check("worst robustness mAP drop", s.worstRobustDrop(), cfg.getDouble("accept.robust_max_drop"), false, false));
        List<List<String>> rows = new ArrayList<>();
        int critFail = 0, otherFail = 0;
        for (Check c : checks) {
            rows.add(List.of(c.name(), f3(c.value()), (c.higherBetter() ? ">= " : "<= ") + c.thr(), c.critical() ? "yes" : "no",
                    c.pass() ? "PASS" : "FAIL"));
            if (!c.pass()) { if (c.critical()) critFail++; else otherFail++; }
        }
        rep.table(List.of("acceptance test", "measured", "required", "critical", "result"), rows);
        String verdict = critFail > 0 ? "NO-GO" : otherFail == 0 ? "GO" : otherFail <= 2 ? "CONDITIONAL GO" : "NO-GO";
        StringBuilder why = new StringBuilder("Verdict for '" + s.name + "': " + verdict + ". ");
        if (verdict.equals("GO")) why.append("All acceptance tests pass; recommend a supervised pilot on one ward with inspector review of P1 tickets.");
        else if (verdict.equals("CONDITIONAL GO")) why.append("Critical accuracy tests pass; deploy as decision support only (inspector confirms every ticket) while the failing non-critical items are fixed.");
        else why.append("At least one critical accuracy test fails; do not deploy - collect more local data and retrain.");
        Evaluator.Summary fastest = null;
        for (Evaluator.Summary a : all)
            if (a.map50 >= cfg.getDouble("accept.map50") && (fastest == null || a.latP95 < fastest.latP95)) fastest = a;
        if (fastest != null) why.append(" Fastest configuration meeting the mAP target: ").append(fastest.name)
                .append(String.format(" (p95 %.0f ms).", fastest.latP95));
        rep.p(why.toString());
        rep.p("Responsible-use limits: severity is an area-based proxy (no depth sensing); GPS geotags are simulated for the public "
                + "test images and must be re-validated with real dashcam + GNSS logs; the system ranks work for human inspectors and must "
                + "not auto-close complaints or be used to evaluate individual contractors without audit.");
        LOG.info("go/no-go: " + verdict);
    }

    // ------------------------------------------------------------------ ranking
    static void rank(Config cfg, Path dir) throws Exception {
        TestSet ts = testSet(cfg);
        Map<String, List<Detection>> bySeg = new HashMap<>();
        Map<String, TestSet.Meta> metaBySeg = new LinkedHashMap<>();
        try (Pipeline pl = Pipeline.fromConfig(cfg)) {
            for (TestSet.Item it : ts.items) {
                if (it.meta() == null) continue;
                BufferedImage img = ImageIO.read(it.image().toFile());
                if (img == null) continue;
                List<Detection> d = pl.run(img, new double[]{it.meta().gpsLat(), it.meta().gpsLon(), it.meta().heading()});
                bySeg.computeIfAbsent(it.meta().segmentId(), k -> new ArrayList<>()).addAll(d);
                metaBySeg.putIfAbsent(it.meta().segmentId(), it.meta());
            }
        }
        List<UrgencyRanker.SegmentRank> ranked;
        boolean lstmUsed;
        try (DeteriorationModel lstm = new DeteriorationModel(cfg.path("model.lstm.path"), cfg.getInt("threads"))) {
            lstmUsed = lstm.isLstm();
            ranked = UrgencyRanker.rank(bySeg, metaBySeg, UrgencyRanker.readHistory(cfg.path("data.segments")), lstm);
        }
        UrgencyRanker.writeCsv(ranked, dir.resolve("urgency_ranking.csv"));
        Report rep = new Report("Maintenance urgency ranking");
        rep.p("Forecaster: " + (lstmUsed ? "LSTM (ONNX)" : "damped linear trend (LSTM model not found)")
                + ". urgency = 100 x (0.45 current condition + 0.35 forecast condition at +6 months + 0.20 road-class traffic weight).");
        List<List<String>> rows = new ArrayList<>();
        for (int i = 0; i < Math.min(20, ranked.size()); i++) {
            UrgencyRanker.SegmentRank r = ranked.get(i);
            rows.add(List.of(String.valueOf(i + 1), r.segmentId(), r.roadClass(), String.valueOf(r.detections()),
                    r.worstSeverity() >= 0 ? Detection.SEVERITY[r.worstSeverity()] : "none", f2(r.current()), f2(r.forecast6()),
                    f1(r.urgency()), r.priority()));
        }
        rep.table(List.of("rank", "segment", "road class", "defects", "worst", "current", "forecast +6m", "urgency", "priority"), rows);
        List<Svg.Series> bands = new ArrayList<>();
        for (String band : new String[]{"P1", "P2", "P3"}) {
            List<Double> x = new ArrayList<>(), y = new ArrayList<>();
            for (UrgencyRanker.SegmentRank r : ranked) if (r.priority().startsWith(band)) { x.add(r.lon()); y.add(r.lat()); }
            bands.add(new Svg.Series(band, Svg.toArray(x), Svg.toArray(y)));
        }
        Svg.save(Svg.scatter("Road segments by priority", "longitude", "latitude", bands), dir.resolve("priority_map.svg"));
        rep.img("priority_map.svg", "Segment locations coloured by priority band");
        rep.write(dir, "index");
        LOG.info("ranking written: " + dir.resolve("urgency_ranking.csv"));
    }

    static void index(Path out) throws IOException {
        Report rep = new Report("Urban Pothole and Road Damage Assessment System - reports");
        for (String[] s : new String[][]{{"fundamentals/index.html", "Neural-network fundamentals (Java)"},
                {"calibration/index.html", "Validation-split calibration"}, {"benchmark/index.html", "Benchmark, evaluation and go/no-go"}, {"ranking/index.html", "Maintenance urgency ranking"}})
            rep.p(s[1] + ": " + s[0]);
        rep.write(out, "index");
    }

    // ------------------------------------------------------------------ infrastructure
    static void setupLogging(Path out) throws IOException {
        System.setProperty("java.util.logging.SimpleFormatter.format", "%1$tT %4$-7s %3$s - %5$s%6$s%n");
        Path logs = out.resolve("logs");
        Files.createDirectories(logs);
        String ts = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss"));
        FileHandler fh = new FileHandler(logs.resolve("run_" + ts + ".log").toString());
        fh.setFormatter(new SimpleFormatter());
        Logger root = Logger.getLogger("");
        root.addHandler(fh);
        root.setLevel(Level.INFO);
    }

    /** Reproducibility record: config, JVM/OS and model checksums. */
    static void writeRunInfo(Config cfg, Path out, String cmd) throws Exception {
        StringBuilder sb = new StringBuilder();
        sb.append("command=").append(cmd).append('\n');
        sb.append("time=").append(LocalDateTime.now()).append('\n');
        sb.append("java=").append(System.getProperty("java.version")).append(' ').append(System.getProperty("java.vendor")).append('\n');
        sb.append("os=").append(System.getProperty("os.name")).append(' ').append(System.getProperty("os.arch")).append('\n');
        sb.append("cpus=").append(Runtime.getRuntime().availableProcessors()).append('\n');
        for (var e : cfg.snapshot().entrySet()) {
            sb.append("config.").append(e.getKey()).append('=').append(e.getValue()).append('\n');
            if (e.getKey().startsWith("model.") && e.getKey().endsWith(".path")) {
                Path p = Path.of(e.getValue());
                if (Files.exists(p)) sb.append("sha256.").append(e.getKey()).append('=').append(sha256(p)).append('\n');
            }
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run_info_" + cmd + ".txt"), sb.toString());
    }

    static String sha256(Path p) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (var in = Files.newInputStream(p)) {
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        return HexFormat.of().formatHex(md.digest());
    }

    static String f1(double v) { return Double.isNaN(v) ? "n/a" : String.format("%.1f", v); }
    static String f2(double v) { return Double.isNaN(v) ? "n/a" : String.format("%.2f", v); }
    static String f3(double v) { return Double.isNaN(v) ? "n/a" : String.format("%.3f", v); }
}
