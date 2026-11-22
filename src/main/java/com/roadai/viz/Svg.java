package com.roadai.viz;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/** Dependency-free SVG charts: line, scatter, bar and matrix (confusion) plots. */
public final class Svg {
    private Svg() {}

    public static final String[] PALETTE = {"#2a6fdb", "#e0533d", "#2e9e5b", "#9b51e0", "#e2a400", "#16a3b8", "#7a7a7a"};
    static final int W = 640, H = 400, L = 64, R = 150, T = 40, B = 50;

    public record Series(String name, double[] x, double[] y) {}

    public static void save(String svg, Path p) throws IOException {
        Files.createDirectories(p.toAbsolutePath().getParent());
        Files.writeString(p, svg);
    }

    static String esc(String s) { return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"); }
    static String f(double v) { return String.format(Locale.ROOT, "%.2f", v); }

    public static String line(String title, String xl, String yl, List<Series> series, boolean logY) {
        return plot(title, xl, yl, series, logY, false, null);
    }

    public static String scatter(String title, String xl, String yl, List<Series> series) {
        return plot(title, xl, yl, series, false, true, null);
    }

    private static String plot(String title, String xl, String yl, List<Series> series, boolean logY, boolean points, int[] unused) {
        double x0 = Double.MAX_VALUE, x1 = -Double.MAX_VALUE, y0 = Double.MAX_VALUE, y1 = -Double.MAX_VALUE;
        for (Series s : series) for (int i = 0; i < s.x.length; i++) {
            double yv = logY ? Math.log10(Math.max(s.y[i], 1e-12)) : s.y[i];
            if (!Double.isFinite(yv) || !Double.isFinite(s.x[i])) continue;
            x0 = Math.min(x0, s.x[i]); x1 = Math.max(x1, s.x[i]);
            y0 = Math.min(y0, yv); y1 = Math.max(y1, yv);
        }
        if (x1 <= x0) x1 = x0 + 1;
        if (y1 <= y0) y1 = y0 + 1;
        double pad = (y1 - y0) * 0.05; y0 -= pad; y1 += pad;
        StringBuilder sb = header(title);
        axes(sb, xl, yl + (logY ? " (log10)" : ""), x0, x1, y0, y1);
        int k = 0;
        for (Series s : series) {
            String col = PALETTE[k % PALETTE.length];
            if (points) {
                for (int i = 0; i < s.x.length; i++)
                    sb.append("<circle cx='").append(f(px(s.x[i], x0, x1))).append("' cy='")
                      .append(f(py(s.y[i], y0, y1))).append("' r='2.5' fill='").append(col).append("' fill-opacity='0.7'/>");
            } else {
                sb.append("<polyline fill='none' stroke='").append(col).append("' stroke-width='2' points='");
                for (int i = 0; i < s.x.length; i++) {
                    double yv = logY ? Math.log10(Math.max(s.y[i], 1e-12)) : s.y[i];
                    if (!Double.isFinite(yv)) continue;
                    sb.append(f(px(s.x[i], x0, x1))).append(',').append(f(py(yv, y0, y1))).append(' ');
                }
                sb.append("'/>");
            }
            legend(sb, k, s.name, col);
            k++;
        }
        return sb.append("</svg>").toString();
    }

    public static String bar(String title, String yl, String[] labels, double[] values) {
        double mx = 0;
        for (double v : values) mx = Math.max(mx, v);
        if (mx <= 0) mx = 1;
        StringBuilder sb = header(title);
        axes(sb, "", yl, 0, labels.length, 0, mx * 1.1);
        double bw = (W - L - R) / (double) labels.length;
        for (int i = 0; i < labels.length; i++) {
            double x = L + i * bw + bw * 0.15, y = py(values[i], 0, mx * 1.1);
            sb.append("<rect x='").append(f(x)).append("' y='").append(f(y)).append("' width='").append(f(bw * 0.7))
              .append("' height='").append(f(H - B - y)).append("' fill='").append(PALETTE[i % PALETTE.length]).append("'/>");
            sb.append("<text x='").append(f(x + bw * 0.35)).append("' y='").append(f(y - 4)).append("' font-size='11' text-anchor='middle'>")
              .append(String.format(Locale.ROOT, "%.3f", values[i])).append("</text>");
            sb.append("<text x='").append(f(x + bw * 0.35)).append("' y='").append(H - B + 16).append("' font-size='10' text-anchor='middle'>")
              .append(esc(labels[i])).append("</text>");
        }
        return sb.append("</svg>").toString();
    }

    public static String matrix(String title, String[] names, int[][] m) {
        int n = names.length, cell = 52, ox = 120, oy = 70;
        int w = ox + n * cell + 20, h = oy + n * cell + 30;
        int mx = 1;
        for (int[] r : m) for (int v : r) mx = Math.max(mx, v);
        StringBuilder sb = new StringBuilder("<svg xmlns='http://www.w3.org/2000/svg' width='" + w + "' height='" + h + "' font-family='sans-serif'>");
        sb.append("<rect width='100%' height='100%' fill='white'/>");
        sb.append("<text x='10' y='22' font-size='15' font-weight='bold'>").append(esc(title)).append("</text>");
        sb.append("<text x='").append(ox).append("' y='48' font-size='11'>predicted &#8594;</text>");
        for (int i = 0; i < n; i++) {
            sb.append("<text x='").append(ox - 6).append("' y='").append(oy + i * cell + cell / 2 + 4)
              .append("' font-size='11' text-anchor='end'>").append(esc(names[i])).append("</text>");
            sb.append("<text x='").append(ox + i * cell + cell / 2).append("' y='").append(oy - 6)
              .append("' font-size='10' text-anchor='middle'>").append(esc(names[i])).append("</text>");
            for (int j = 0; j < n; j++) {
                double t = (double) m[i][j] / mx;
                int c = (int) (255 - 200 * t);
                sb.append("<rect x='").append(ox + j * cell).append("' y='").append(oy + i * cell).append("' width='").append(cell)
                  .append("' height='").append(cell).append("' fill='rgb(").append(c).append(',').append(c).append(",255)' stroke='#ccc'/>");
                sb.append("<text x='").append(ox + j * cell + cell / 2).append("' y='").append(oy + i * cell + cell / 2 + 4)
                  .append("' font-size='12' text-anchor='middle' fill='").append(t > 0.6 ? "white" : "black").append("'>").append(m[i][j]).append("</text>");
            }
        }
        return sb.append("</svg>").toString();
    }

    static StringBuilder header(String title) {
        StringBuilder sb = new StringBuilder("<svg xmlns='http://www.w3.org/2000/svg' width='" + W + "' height='" + H + "' font-family='sans-serif'>");
        sb.append("<rect width='100%' height='100%' fill='white'/>");
        sb.append("<text x='").append(L).append("' y='24' font-size='15' font-weight='bold'>").append(esc(title)).append("</text>");
        return sb;
    }

    static double px(double x, double x0, double x1) { return L + (x - x0) / (x1 - x0) * (W - L - R); }
    static double py(double y, double y0, double y1) { return H - B - (y - y0) / (y1 - y0) * (H - T - B); }

    static void axes(StringBuilder sb, String xl, String yl, double x0, double x1, double y0, double y1) {
        sb.append("<line x1='").append(L).append("' y1='").append(H - B).append("' x2='").append(W - R).append("' y2='").append(H - B).append("' stroke='#333'/>");
        sb.append("<line x1='").append(L).append("' y1='").append(T).append("' x2='").append(L).append("' y2='").append(H - B).append("' stroke='#333'/>");
        for (int i = 0; i <= 4; i++) {
            double yv = y0 + (y1 - y0) * i / 4, y = py(yv, y0, y1);
            sb.append("<line x1='").append(L).append("' x2='").append(W - R).append("' y1='").append(f(y)).append("' y2='").append(f(y)).append("' stroke='#eee'/>");
            sb.append("<text x='").append(L - 6).append("' y='").append(f(y + 4)).append("' font-size='10' text-anchor='end'>").append(String.format(Locale.ROOT, "%.3g", yv)).append("</text>");
            if (!xl.isEmpty()) {
                double xv = x0 + (x1 - x0) * i / 4;
                sb.append("<text x='").append(f(px(xv, x0, x1))).append("' y='").append(H - B + 16).append("' font-size='10' text-anchor='middle'>").append(String.format(Locale.ROOT, "%.3g", xv)).append("</text>");
            }
        }
        sb.append("<text x='").append((L + W - R) / 2).append("' y='").append(H - 12).append("' font-size='12' text-anchor='middle'>").append(esc(xl)).append("</text>");
        sb.append("<text x='16' y='").append((T + H - B) / 2).append("' font-size='12' text-anchor='middle' transform='rotate(-90 16 ").append((T + H - B) / 2).append(")'>").append(esc(yl)).append("</text>");
    }

    static void legend(StringBuilder sb, int k, String name, String col) {
        int y = T + 10 + k * 18;
        sb.append("<rect x='").append(W - R + 12).append("' y='").append(y - 9).append("' width='12' height='12' fill='").append(col).append("'/>");
        sb.append("<text x='").append(W - R + 30).append("' y='").append(y + 1).append("' font-size='11'>").append(esc(name)).append("</text>");
    }

    public static double[] range(int n) {
        double[] r = new double[n];
        for (int i = 0; i < n; i++) r[i] = i + 1;
        return r;
    }

    public static double[] toArray(List<Double> l) { return l.stream().mapToDouble(Double::doubleValue).toArray(); }
}
