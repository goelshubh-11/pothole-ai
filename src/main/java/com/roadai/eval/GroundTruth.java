package com.roadai.eval;

import com.roadai.infer.Detection;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.geom.Path2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Reads YOLO-format labels (polygon segmentation rows or plain box rows) as ground-truth instances. */
public final class GroundTruth {
    private GroundTruth() {}

    public static List<Detection> read(Path labelFile, int imgW, int imgH) throws IOException {
        List<Detection> out = new ArrayList<>();
        if (!Files.exists(labelFile)) return out;
        for (String line : Files.readAllLines(labelFile)) {
            String[] t = line.trim().split("\\s+");
            if (t.length < 5) continue;
            int cls = Integer.parseInt(t[0]);
            Detection d;
            if (t.length == 5) {
                double cx = Double.parseDouble(t[1]) * imgW, cy = Double.parseDouble(t[2]) * imgH;
                double w = Double.parseDouble(t[3]) * imgW, h = Double.parseDouble(t[4]) * imgH;
                d = new Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, 1, cls);
                d.mask = rasterBox(d, imgW, imgH);
            } else {
                int n = (t.length - 1) / 2;
                double[] xs = new double[n], ys = new double[n];
                double x1 = 1e9, y1 = 1e9, x2 = -1, y2 = -1;
                for (int i = 0; i < n; i++) {
                    xs[i] = Double.parseDouble(t[1 + 2 * i]) * imgW;
                    ys[i] = Double.parseDouble(t[2 + 2 * i]) * imgH;
                    x1 = Math.min(x1, xs[i]); y1 = Math.min(y1, ys[i]);
                    x2 = Math.max(x2, xs[i]); y2 = Math.max(y2, ys[i]);
                }
                d = new Detection(x1, y1, x2, y2, 1, cls);
                d.mask = rasterPolygon(xs, ys, imgW, imgH);
            }
            d.maskW = imgW;
            d.maskH = imgH;
            out.add(d);
        }
        return out;
    }

    public static boolean[] rasterPolygon(double[] xs, double[] ys, int w, int h) {
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = img.createGraphics();
        Path2D.Double path = new Path2D.Double();
        path.moveTo(xs[0], ys[0]);
        for (int i = 1; i < xs.length; i++) path.lineTo(xs[i], ys[i]);
        path.closePath();
        g.setColor(Color.WHITE);
        g.fill(path);
        g.dispose();
        byte[] px = ((java.awt.image.DataBufferByte) img.getRaster().getDataBuffer()).getData();
        boolean[] m = new boolean[w * h];
        for (int i = 0; i < m.length; i++) m[i] = px[i] != 0;
        return m;
    }

    public static boolean[] rasterBox(Detection d, int w, int h) {
        boolean[] m = new boolean[w * h];
        for (int y = (int) Math.max(0, d.y1); y < Math.min(h, d.y2); y++)
            for (int x = (int) Math.max(0, d.x1); x < Math.min(w, d.x2); x++) m[y * w + x] = true;
        return m;
    }
}
