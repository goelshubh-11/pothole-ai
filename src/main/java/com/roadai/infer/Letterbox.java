package com.roadai.infer;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;

/**
 * Aspect-preserving resize + grey (114) padding to a square model input, exactly
 * as used during training (Ultralytics LetterBox / training/common.py letterbox()).
 */
public final class Letterbox {
    public final int size, srcW, srcH, padX, padY, newW, newH;
    public final double scale;

    public Letterbox(int srcW, int srcH, int size) {
        this.size = size;
        this.srcW = srcW;
        this.srcH = srcH;
        this.scale = Math.min((double) size / srcW, (double) size / srcH);
        this.newW = (int) Math.round(srcW * scale);
        this.newH = (int) Math.round(srcH * scale);
        this.padX = (size - newW) / 2;
        this.padY = (size - newH) / 2;
    }

    /** CHW float tensor in [0,1], RGB order. */
    public float[] toTensor(BufferedImage img) {
        BufferedImage canvas = new BufferedImage(size, size, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = canvas.createGraphics();
        g.setColor(new Color(114, 114, 114));
        g.fillRect(0, 0, size, size);
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(img, padX, padY, newW, newH, null);
        g.dispose();
        float[] t = new float[3 * size * size];
        int plane = size * size;
        int[] rgb = canvas.getRGB(0, 0, size, size, null, 0, size);
        for (int i = 0; i < plane; i++) {
            int p = rgb[i];
            t[i] = ((p >> 16) & 0xff) / 255f;
            t[plane + i] = ((p >> 8) & 0xff) / 255f;
            t[2 * plane + i] = (p & 0xff) / 255f;
        }
        return t;
    }

    public double toSrcX(double x) { return clamp((x - padX) / scale, srcW); }
    public double toSrcY(double y) { return clamp((y - padY) / scale, srcH); }

    static double clamp(double v, int max) { return Math.max(0, Math.min(max, v)); }
}
