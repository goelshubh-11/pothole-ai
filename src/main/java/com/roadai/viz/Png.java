package com.roadai.viz;

import javax.imageio.ImageIO;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** PNG helpers: grayscale grids, heatmaps and annotated images. */
public final class Png {
    private Png() {}

    public static void save(BufferedImage img, Path p) throws IOException {
        Files.createDirectories(p.toAbsolutePath().getParent());
        ImageIO.write(img, "png", p.toFile());
    }

    /** Grid of grayscale tiles; each tile is min-max normalised unless fixedRange. */
    public static BufferedImage grid(double[][] tiles, int side, int cols, int scale, boolean fixedRange, String[] captions) {
        int rows = (tiles.length + cols - 1) / cols;
        int cap = captions == null ? 0 : 14;
        int cell = side * scale + 4;
        BufferedImage img = new BufferedImage(cols * cell, rows * (cell + cap), BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, img.getWidth(), img.getHeight());
        g.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 10));
        for (int t = 0; t < tiles.length; t++) {
            double[] v = tiles[t];
            double lo = 0, hi = 1;
            if (!fixedRange) {
                lo = Double.MAX_VALUE; hi = -Double.MAX_VALUE;
                for (double d : v) { lo = Math.min(lo, d); hi = Math.max(hi, d); }
                if (hi - lo < 1e-12) hi = lo + 1;
            }
            int ox = (t % cols) * cell + 2, oy = (t / cols) * (cell + cap) + 2;
            for (int y = 0; y < side; y++) for (int x = 0; x < side; x++) {
                int c = (int) Math.round(255 * Math.min(1, Math.max(0, (v[y * side + x] - lo) / (hi - lo))));
                g.setColor(new Color(c, c, c));
                g.fillRect(ox + x * scale, oy + y * scale, scale, scale);
            }
            if (captions != null && t < captions.length) {
                g.setColor(Color.DARK_GRAY);
                g.drawString(captions[t], ox, oy + side * scale + 12);
            }
        }
        g.dispose();
        return img;
    }

    /** Diverging blue-white-red heatmap for a matrix (e.g. weights, gate activations). */
    public static BufferedImage heatmap(double[][] m, int scale) {
        int h = m.length, w = m[0].length;
        double mx = 1e-12;
        for (double[] r : m) for (double v : r) mx = Math.max(mx, Math.abs(v));
        BufferedImage img = new BufferedImage(w * scale, h * scale, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            double t = m[y][x] / mx;
            int r = t > 0 ? 255 : (int) (255 * (1 + t));
            int b = t < 0 ? 255 : (int) (255 * (1 - t));
            int gg = (int) (255 * (1 - Math.abs(t)));
            g.setColor(new Color(r, gg, b));
            g.fillRect(x * scale, y * scale, scale, scale);
        }
        g.dispose();
        return img;
    }

    public static Graphics2D graphics(BufferedImage img) {
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setStroke(new BasicStroke(2f));
        g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 13));
        return g;
    }

    public static BufferedImage copy(BufferedImage src) {
        BufferedImage img = new BufferedImage(src.getWidth(), src.getHeight(), BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.drawImage(src, 0, 0, null);
        g.dispose();
        return img;
    }
}
