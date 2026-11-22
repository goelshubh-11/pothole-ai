package com.roadai.app;

import java.io.IOException;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.TreeMap;

/** Layered configuration: built-in defaults < config file < --key=value CLI overrides. */
public final class Config {
    private final Properties p = new Properties();

    public static Config load(Path file, List<String> overrides) throws IOException {
        Config c = new Config();
        try (var in = Config.class.getResourceAsStream("/default.properties")) {
            if (in != null) c.p.load(in);
        }
        if (file != null && Files.exists(file)) {
            try (Reader r = Files.newBufferedReader(file)) { c.p.load(r); }
        }
        Path calib = Path.of(c.p.getProperty("calibration.file", "models/calibration.properties"));
        if (Files.exists(calib)) {
            try (Reader r = Files.newBufferedReader(calib)) { c.p.load(r); }
        }
        for (String o : overrides) {
            String s = o.startsWith("--") ? o.substring(2) : o;
            int eq = s.indexOf('=');
            if (eq > 0) c.p.setProperty(s.substring(0, eq), s.substring(eq + 1));
        }
        return c;
    }

    public String get(String k) {
        String v = p.getProperty(k);
        if (v == null) throw new IllegalArgumentException("missing config key: " + k);
        return v.trim();
    }
    public String get(String k, String def) { return p.getProperty(k, def).trim(); }
    public int getInt(String k) { return Integer.parseInt(get(k)); }
    public double getDouble(String k) { return Double.parseDouble(get(k)); }
    public boolean getBool(String k) { return Boolean.parseBoolean(get(k)); }
    public Path path(String k) { return Path.of(get(k)); }
    public void set(String k, String v) { p.setProperty(k, v); }

    public List<String> list(String k) {
        List<String> out = new ArrayList<>();
        for (String s : get(k, "").split(",")) if (!s.isBlank()) out.add(s.trim());
        return out;
    }

    public Map<String, String> snapshot() {
        Map<String, String> m = new TreeMap<>();
        for (String k : p.stringPropertyNames()) m.put(k, p.getProperty(k));
        return m;
    }
}
