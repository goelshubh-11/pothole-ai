package com.roadai.eval;

import javax.imageio.IIOImage;
import javax.imageio.ImageIO;
import javax.imageio.ImageWriteParam;
import javax.imageio.ImageWriter;
import javax.imageio.stream.MemoryCacheImageOutputStream;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.Random;

/** Image corruptions for robustness testing (deterministic given the seed). */
public final class Corruptions {
    private Corruptions() {}

    public static final String[] NAMES = {"gaussian_noise", "motion_blur", "low_light", "rain_occlusion", "jpeg_q15"};

    public static BufferedImage apply(String name, BufferedImage src, long seed) throws IOException {
        return switch (name) {
            case "gaussian_noise" -> perPixel(src, seed, 0.08, 1.0, 0);
            case "low_light" -> perPixel(src, seed, 0.02, 0.35, 0);
            case "motion_blur" -> motionBlur(src, Math.max(5, src.getWidth() / 60));
            case "rain_occlusion" -> rain(src, seed);
            case "jpeg_q15" -> jpeg(src, 0.15f);
            default -> throw new IllegalArgumentException(name);
        };
    }

    static BufferedImage perPixel(BufferedImage s, long seed, double noise, double gain, double bias) {
        Random r = new Random(seed);
        BufferedImage o = new BufferedImage(s.getWidth(), s.getHeight(), BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < s.getHeight(); y++) for (int x = 0; x < s.getWidth(); x++) {
            int p = s.getRGB(x, y);
            int[] c = {(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff};
            double n = r.nextGaussian() * noise * 255;
            for (int k = 0; k < 3; k++) c[k] = clamp(c[k] * gain + bias + n);
            o.setRGB(x, y, (c[0] << 16) | (c[1] << 8) | c[2]);
        }
        return o;
    }

    static BufferedImage motionBlur(BufferedImage s, int k) {
        int w = s.getWidth(), h = s.getHeight();
        int[] in = s.getRGB(0, 0, w, h, null, 0, w);
        int[] out = new int[in.length];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int r = 0, g = 0, b = 0, n = 0;
            for (int d = -k / 2; d <= k / 2; d++) {
                int xx = Math.min(w - 1, Math.max(0, x + d));
                int p = in[y * w + xx];
                r += (p >> 16) & 0xff; g += (p >> 8) & 0xff; b += p & 0xff; n++;
            }
            out[y * w + x] = ((r / n) << 16) | ((g / n) << 8) | (b / n);
        }
        BufferedImage o = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        o.setRGB(0, 0, w, h, out, 0, w);
        return o;
    }

    static BufferedImage rain(BufferedImage s, long seed) {
        Random r = new Random(seed);
        BufferedImage o = com.roadai.viz.Png.copy(s);
        Graphics2D g = o.createGraphics();
        g.setStroke(new BasicStroke(Math.max(1, s.getWidth() / 400f)));
        g.setColor(new Color(200, 200, 210, 150));
        for (int i = 0; i < 250; i++) {
            int x = r.nextInt(s.getWidth()), y = r.nextInt(s.getHeight());
            g.drawLine(x, y, x + s.getWidth() / 80, y + s.getHeight() / 20);
        }
        g.setColor(new Color(40, 40, 40)); // wiper / windscreen occlusion blob
        g.fillOval(r.nextInt(s.getWidth()), r.nextInt(s.getHeight()), s.getWidth() / 6, s.getHeight() / 8);
        g.dispose();
        return o;
    }

    static BufferedImage jpeg(BufferedImage s, float q) throws IOException {
        ImageWriter w = ImageIO.getImageWritersByFormatName("jpg").next();
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        try (MemoryCacheImageOutputStream ios = new MemoryCacheImageOutputStream(bos)) {
            w.setOutput(ios);
            ImageWriteParam p = w.getDefaultWriteParam();
            p.setCompressionMode(ImageWriteParam.MODE_EXPLICIT);
            p.setCompressionQuality(q);
            w.write(null, new IIOImage(com.roadai.viz.Png.copy(s), null, null), p);
        } finally {
            w.dispose();
        }
        return ImageIO.read(new ByteArrayInputStream(bos.toByteArray()));
    }

    static int clamp(double v) { return (int) Math.max(0, Math.min(255, Math.round(v))); }
}
