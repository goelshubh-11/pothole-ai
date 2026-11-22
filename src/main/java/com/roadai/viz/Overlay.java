package com.roadai.viz;

import com.roadai.infer.Detection;

import java.awt.AlphaComposite;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.List;

/** Draws masks, boxes, class/severity labels (predictions) and optional ground truth. */
public final class Overlay {
    private Overlay() {}

    static final Color[] SEV = {new Color(255, 210, 0), new Color(255, 120, 0), new Color(220, 20, 30)};

    public static BufferedImage draw(BufferedImage src, List<Detection> preds, List<Detection> gt) {
        BufferedImage img = Png.copy(src);
        int w = img.getWidth(), h = img.getHeight();
        for (Detection d : preds) {
            if (d.mask == null) continue;
            Color c = d.severity >= 0 ? SEV[d.severity] : Color.MAGENTA;
            int tint = c.getRGB();
            for (int y = 0; y < Math.min(h, d.maskH); y++) for (int x = 0; x < Math.min(w, d.maskW); x++) {
                if (!d.mask[y * d.maskW + x]) continue;
                int p = img.getRGB(x, y);
                int r = (((p >> 16) & 0xff) + ((tint >> 16) & 0xff)) / 2;
                int g = (((p >> 8) & 0xff) + ((tint >> 8) & 0xff)) / 2;
                int b = ((p & 0xff) + (tint & 0xff)) / 2;
                img.setRGB(x, y, (r << 16) | (g << 8) | b);
            }
        }
        Graphics2D g = Png.graphics(img);
        if (gt != null) {
            g.setColor(new Color(0, 200, 80));
            for (Detection d : gt) g.drawRect((int) d.x1, (int) d.y1, (int) d.width(), (int) d.height());
        }
        for (Detection d : preds) {
            Color c = d.severity >= 0 ? SEV[d.severity] : Color.MAGENTA;
            g.setColor(c);
            g.drawRect((int) d.x1, (int) d.y1, (int) d.width(), (int) d.height());
            String label = String.format("%s %.2f %s", d.className(), d.score, d.severity >= 0 ? d.severityName() : "");
            int ty = (int) Math.max(14, d.y1 - 4);
            g.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER, 0.7f));
            g.fillRect((int) d.x1, ty - 13, g.getFontMetrics().stringWidth(label) + 6, 16);
            g.setComposite(AlphaComposite.SrcOver);
            g.setColor(Color.BLACK);
            g.drawString(label, (int) d.x1 + 3, ty);
        }
        g.dispose();
        return img;
    }
}
