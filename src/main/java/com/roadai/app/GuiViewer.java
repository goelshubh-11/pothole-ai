package com.roadai.app;

import com.roadai.eval.GroundTruth;
import com.roadai.eval.TestSet;
import com.roadai.infer.Detection;
import com.roadai.infer.DetectorBackend;
import com.roadai.infer.Geo;
import com.roadai.infer.Pipeline;
import com.roadai.infer.Severity;
import com.roadai.viz.Overlay;

import javax.imageio.ImageIO;
import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.DefaultListCellRenderer;
import javax.swing.DefaultListModel;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JSlider;
import javax.swing.JTable;
import javax.swing.ListSelectionModel;
import javax.swing.SwingConstants;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import javax.swing.TransferHandler;
import javax.swing.UIManager;
import javax.swing.filechooser.FileNameExtensionFilter;
import javax.swing.table.DefaultTableCellRenderer;
import javax.swing.table.DefaultTableModel;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Component;
import java.awt.Cursor;
import java.awt.Desktop;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.GridLayout;
import java.awt.RenderingHints;
import java.awt.datatransfer.DataFlavor;
import java.awt.image.BufferedImage;
import java.io.File;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Stream;

/**
 * Road-damage viewer: browse images, switch models, tune the confidence threshold live,
 * compare with ground truth, inspect every detection, open its location in a map and save the result.
 */
public final class GuiViewer {
    static final Color BG = new Color(0x1C2024), PANEL = new Color(0x252A30), PANEL2 = new Color(0x2E343B);
    static final Color TEXT = new Color(0xE8E4DA), MUTED = new Color(0x9AA3AD), AMBER = new Color(0xF2B705);
    static final Color GT = new Color(0x3DDC84), BORDER = new Color(0x3A424A);
    static final Color[] SEV = {new Color(0xF2C94C), new Color(0xF2994A), new Color(0xEB5757)};
    static final Map<String, String> NICE = Map.of("yoloseg", "YOLOv8n-seg", "retinanet", "RetinaNet · ResNet-50",
            "fasterrcnn", "Faster R-CNN · ResNet-50");

    /** Opens a model at a low confidence; the slider then filters in the UI without re-running it. */
    @FunctionalInterface
    public interface ModelOpener { DetectorBackend open(String name) throws Exception; }

    private final Config cfg;
    private final ModelOpener opener;
    private final Map<String, DetectorBackend> models = new HashMap<>();
    private final Map<String, List<Detection>> cache = new HashMap<>();
    private final Map<String, Double> timeCache = new HashMap<>();
    private final Map<String, TestSet.Meta> meta;
    private final Geo.Camera cam;
    private final AtomicInteger request = new AtomicInteger();
    private String model;
    private Severity severity;

    private JFrame frame;
    private final DefaultListModel<Path> files = new DefaultListModel<>();
    private JList<Path> list;
    private ImagePane canvas;
    private JSlider slider;
    private JComponent sidebar;
    private JLabel sliderValue, status, cardFound, cardWorst, cardTime, cardTruth, folderLabel;
    private JCheckBox cbMask, cbBox, cbLabel, cbGt;
    private JComboBox<String> modelBox;
    private DefaultTableModel table;
    private JTable jtable;
    private JButton mapsBtn;

    private BufferedImage img;
    private Path imgPath;
    private List<Detection> all = List.of(), shown = List.of(), gt = List.of();
    private double lastMs = Double.NaN;
    private int selected = -1;

    public GuiViewer(Config cfg, ModelOpener opener) throws Exception {
        this.cfg = cfg;
        this.opener = opener;
        this.meta = TestSet.readMeta(cfg.path("data.meta"));
        this.cam = Pipeline.camera(cfg);
        this.model = cfg.get("pipeline.detector");
    }

    public static void launch(Config cfg) throws Exception {
        GuiViewer v = new GuiViewer(cfg, name -> Pipeline.openModel(cfg, name, 0.05));
        SwingUtilities.invokeLater(() -> {
            try { v.show(); } catch (Exception e) { throw new RuntimeException(e); }
        });
    }

    static void theme() {
        try {
            UIManager.put("control", PANEL);
            UIManager.put("info", PANEL2);
            UIManager.put("nimbusBase", new Color(0x14181C));
            UIManager.put("nimbusBlueGrey", PANEL2);
            UIManager.put("nimbusFocus", AMBER);
            UIManager.put("nimbusLightBackground", PANEL);
            UIManager.put("nimbusSelectionBackground", new Color(0x44515F));
            UIManager.put("nimbusSelectedText", Color.WHITE);
            UIManager.put("nimbusDisabledText", MUTED);
            UIManager.put("text", TEXT);
            UIManager.put("defaultFont", new Font(Font.SANS_SERIF, Font.PLAIN, 14));
            UIManager.setLookAndFeel("javax.swing.plaf.nimbus.NimbusLookAndFeel");
        } catch (Exception ignored) {
            // fall back to the platform look and feel
        }
    }

    // ------------------------------------------------------------------ layout
    public JFrame show() throws Exception {
        theme();
        frame = new JFrame("Road Damage Assessment");
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        frame.getContentPane().setBackground(BG);
        frame.setLayout(new BorderLayout());
        frame.add(topBar(), BorderLayout.NORTH);
        sidebar = sidebar();
        sidebar.setVisible(false);              // shown only after a folder is opened
        frame.add(sidebar, BorderLayout.WEST);
        canvas = new ImagePane();
        canvas.setTransferHandler(dropHandler());
        JPanel center = new JPanel(new BorderLayout());
        center.setBackground(BG);
        center.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
        center.add(canvas, BorderLayout.CENTER);
        JPanel view = new JPanel(new FlowLayout(FlowLayout.CENTER, 14, 2));
        view.setOpaque(false);
        view.add(label("Show:", 13, MUTED));
        for (JCheckBox c : new JCheckBox[]{cbMask, cbBox, cbLabel, cbGt}) view.add(c);
        center.add(view, BorderLayout.SOUTH);
        frame.add(center, BorderLayout.CENTER);
        frame.add(details(), BorderLayout.EAST);
        status = label(" ", 13, MUTED);
        status.setBorder(BorderFactory.createEmptyBorder(6, 14, 8, 14));
        frame.add(status, BorderLayout.SOUTH);
        frame.setSize(1480, 900);
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
        // set gui.autoload_test=true in config/app.properties to open the test split on start-up
        Path test = cfg.path("data.test.images");
        if (Boolean.parseBoolean(cfg.get("gui.autoload_test", "false")) && Files.isDirectory(test)) loadFolder(test);
        switchModel(model);
        return frame;
    }

    JComponent topBar() {
        JPanel bar = new JPanel(new BorderLayout());
        bar.setBackground(PANEL);
        bar.setBorder(BorderFactory.createCompoundBorder(BorderFactory.createMatteBorder(0, 0, 1, 0, BORDER),
                BorderFactory.createEmptyBorder(10, 16, 10, 16)));
        JPanel left = new JPanel(new FlowLayout(FlowLayout.LEFT, 10, 0));
        left.setOpaque(false);
        JLabel dot = label("●", 22, AMBER);
        JLabel title = label("Road Damage Assessment", 19, TEXT);
        title.setFont(title.getFont().deriveFont(Font.BOLD));
        left.add(dot);
        left.add(title);
        left.add(Box.createHorizontalStrut(18));
        left.add(label("Model", 13, MUTED));
        List<String> names = new ArrayList<>();
        for (String n : cfg.list("benchmark.models")) if (Files.exists(cfg.path("model." + n + ".path"))) names.add(n);
        if (names.isEmpty()) names.add(model);
        if (!names.contains(model)) model = names.get(0);
        modelBox = new JComboBox<>(names.toArray(new String[0]));
        modelBox.setRenderer(new DefaultListCellRenderer() {
            @Override public Component getListCellRendererComponent(JList<?> l, Object v, int i, boolean s, boolean f) {
                return super.getListCellRendererComponent(l, NICE.getOrDefault(String.valueOf(v), String.valueOf(v)), i, s, f);
            }
        });
        modelBox.setSelectedItem(model);
        modelBox.addActionListener(e -> switchModel((String) modelBox.getSelectedItem()));
        left.add(modelBox);
        left.add(Box.createHorizontalStrut(14));
        left.add(label("Confidence", 13, MUTED));
        slider = new JSlider(5, 95, 40);
        slider.setOpaque(false);
        slider.setPreferredSize(new Dimension(170, 26));
        sliderValue = label("0.40", 14, AMBER);
        slider.addChangeListener(e -> { sliderValue.setText(String.format(Locale.ROOT, "%.2f", slider.getValue() / 100.0)); refresh(); });
        left.add(slider);
        left.add(sliderValue);
        left.add(Box.createHorizontalStrut(10));
        cbMask = toggle("Masks", true);
        cbBox = toggle("Boxes", true);
        cbLabel = toggle("Labels", true);
        cbGt = toggle("Ground truth", false);
        bar.add(left, BorderLayout.WEST);

        JPanel right = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        right.setOpaque(false);
        JButton openImg = button("Open image");
        openImg.addActionListener(e -> chooseImage());
        JButton openDir = button("Open folder");
        openDir.addActionListener(e -> chooseFolder());
        JButton save = button("Save result");
        save.addActionListener(e -> saveResult());
        right.add(openImg);
        right.add(openDir);
        right.add(save);
        bar.add(right, BorderLayout.EAST);
        return bar;
    }

    JComponent sidebar() {
        JPanel side = new JPanel(new BorderLayout());
        side.setBackground(PANEL);
        side.setPreferredSize(new Dimension(250, 10));
        side.setBorder(BorderFactory.createMatteBorder(0, 0, 0, 1, BORDER));
        folderLabel = label("Images", 13, MUTED);
        folderLabel.setBorder(BorderFactory.createEmptyBorder(12, 14, 8, 14));
        side.add(folderLabel, BorderLayout.NORTH);
        list = new JList<>(files);
        list.setBackground(PANEL);
        list.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);
        list.setCellRenderer(new DefaultListCellRenderer() {
            @Override public Component getListCellRendererComponent(JList<?> l, Object v, int i, boolean s, boolean f) {
                Path p = (Path) v;
                String name = p.getFileName().toString();
                String kind = name.startsWith("pothole") ? "pothole" : name.startsWith("crack") ? "crack" : "image";
                String shortName = name.replaceFirst("^(pothole|crack)_", "").replaceFirst("\\.rf\\..*", "").replaceFirst("\\.[^.]+$", "");
                if (shortName.length() > 22) shortName = shortName.substring(0, 22) + "…";
                JLabel c = (JLabel) super.getListCellRendererComponent(l, "<html><span style='color:"
                        + (kind.equals("pothole") ? "#F2994A" : kind.equals("crack") ? "#56CCF2" : "#9AA3AD") + "'>● </span>"
                        + shortName + "</html>", i, s, f);
                c.setBorder(BorderFactory.createEmptyBorder(6, 14, 6, 10));
                c.setBackground(s ? new Color(0x44515F) : PANEL);
                c.setForeground(TEXT);
                return c;
            }
        });
        list.addListSelectionListener(e -> {
            if (!e.getValueIsAdjusting() && list.getSelectedValue() != null) openImage(list.getSelectedValue());
        });
        JScrollPane sp = new JScrollPane(list);
        sp.setBorder(null);
        side.add(sp, BorderLayout.CENTER);
        JLabel hint = label("<html>↑ ↓ to browse · Open image to view a single photo</html>", 12, MUTED);
        hint.setBorder(BorderFactory.createEmptyBorder(8, 14, 12, 14));
        side.add(hint, BorderLayout.SOUTH);
        return side;
    }

    JComponent details() {
        JPanel p = new JPanel(new BorderLayout(0, 12));
        p.setBackground(PANEL);
        p.setPreferredSize(new Dimension(400, 10));
        p.setBorder(BorderFactory.createCompoundBorder(BorderFactory.createMatteBorder(0, 1, 0, 0, BORDER),
                BorderFactory.createEmptyBorder(14, 14, 14, 14)));
        JPanel cards = new JPanel(new GridLayout(2, 2, 10, 10));
        cards.setOpaque(false);
        cardFound = cardValue();
        cardWorst = cardValue();
        cardTime = cardValue();
        cardTruth = cardValue();
        cards.add(card("Defects found", cardFound));
        cards.add(card("Worst severity", cardWorst));
        cards.add(card("Inference time", cardTime));
        cards.add(card("Ground truth labels", cardTruth));
        p.add(cards, BorderLayout.NORTH);

        table = new DefaultTableModel(new String[]{"#", "Class", "Conf.", "Severity", "Area %"}, 0) {
            @Override public boolean isCellEditable(int r, int c) { return false; }
        };
        jtable = new JTable(table);
        jtable.setRowHeight(28);
        jtable.setShowGrid(false);
        jtable.setBackground(PANEL);
        jtable.setFillsViewportHeight(true);
        jtable.setSelectionBackground(new Color(0x44515F));
        jtable.setSelectionForeground(Color.WHITE);
        jtable.setForeground(TEXT);
        jtable.getTableHeader().setReorderingAllowed(false);
        jtable.getColumnModel().getColumn(0).setMaxWidth(36);
        jtable.getColumnModel().getColumn(3).setCellRenderer(new DefaultTableCellRenderer() {
            @Override public Component getTableCellRendererComponent(JTable t, Object v, boolean s, boolean f, int r, int c) {
                JLabel l = (JLabel) super.getTableCellRendererComponent(t, v, s, f, r, c);
                int k = List.of(Detection.SEVERITY).indexOf(String.valueOf(v));
                l.setForeground(k >= 0 ? SEV[k] : TEXT);
                l.setFont(l.getFont().deriveFont(Font.BOLD));
                return l;
            }
        });
        jtable.getSelectionModel().addListSelectionListener(e -> {
            selected = jtable.getSelectedRow();
            mapsBtn.setEnabled(selected >= 0 && selected < shown.size() && !Double.isNaN(shown.get(selected).lat));
            canvas.repaint();
        });
        JScrollPane sp = new JScrollPane(jtable);
        sp.setBorder(BorderFactory.createLineBorder(BORDER));
        JPanel tableBox = new JPanel(new BorderLayout(0, 6));
        tableBox.setOpaque(false);
        tableBox.add(label("Detections (click a row to highlight it)", 13, MUTED), BorderLayout.NORTH);
        tableBox.add(sp, BorderLayout.CENTER);
        p.add(tableBox, BorderLayout.CENTER);

        JPanel bottom = new JPanel();
        bottom.setOpaque(false);
        bottom.setLayout(new BoxLayout(bottom, BoxLayout.Y_AXIS));
        mapsBtn = button("Open selected defect in Maps");
        mapsBtn.setEnabled(false);
        mapsBtn.setAlignmentX(Component.LEFT_ALIGNMENT);
        mapsBtn.addActionListener(e -> openMaps());
        JPanel legend = new JPanel(new FlowLayout(FlowLayout.LEFT, 10, 4));
        legend.setOpaque(false);
        legend.setAlignmentX(Component.LEFT_ALIGNMENT);
        for (int i = 0; i < 3; i++) legend.add(label("■ " + Detection.SEVERITY[i], 13, SEV[i]));
        legend.add(label("■ ground truth", 13, GT));
        bottom.add(legend);
        bottom.add(Box.createVerticalStrut(6));
        bottom.add(mapsBtn);
        p.add(bottom, BorderLayout.SOUTH);
        return p;
    }

    // ------------------------------------------------------------------ actions
    void switchModel(String name) {
        model = name;
        int id = request.incrementAndGet();
        status.setText("Loading " + NICE.getOrDefault(name, name) + " …");
        new SwingWorker<DetectorBackend, Void>() {
            @Override protected DetectorBackend doInBackground() throws Exception {
                DetectorBackend b = models.get(name);
                if (b == null) { b = opener.open(name); models.put(name, b); }
                return b;
            }
            @Override protected void done() {
                try {
                    get();
                    severity = Pipeline.predSeverity(cfg, name);
                    slider.setValue((int) Math.round(Pipeline.conf(cfg, name) * 100));
                    if (id == request.get()) detect();
                } catch (Exception ex) {
                    status.setText("Could not load model " + name + ": " + rootMessage(ex));
                }
            }
        }.execute();
    }

    void openImage(Path p) {
        try {
            BufferedImage im = ImageIO.read(p.toFile());
            if (im == null) { status.setText("Not an image: " + p.getFileName()); return; }
            img = im;
            imgPath = p;
            gt = readGroundTruth(p, im);
            all = List.of();
            selected = -1;
            refresh();
            detect();
        } catch (Exception ex) {
            status.setText("Cannot open " + p + ": " + rootMessage(ex));
        }
    }

    void detect() {
        if (img == null || models.get(model) == null) return;
        String key = model + "|" + imgPath;
        if (cache.containsKey(key)) {
            all = cache.get(key);
            lastMs = timeCache.get(key);
            refresh();
            return;
        }
        int id = request.incrementAndGet();
        BufferedImage im = img;
        Path path = imgPath;
        DetectorBackend b = models.get(model);
        Severity sev = severity;
        frame.setCursor(Cursor.getPredefinedCursor(Cursor.WAIT_CURSOR));
        status.setText("Detecting with " + NICE.getOrDefault(model, model) + " …");
        new SwingWorker<List<Detection>, Void>() {
            double ms;
            @Override protected List<Detection> doInBackground() throws Exception {
                long t0 = System.nanoTime();
                List<Detection> d = b.detect(im);
                ms = (System.nanoTime() - t0) / 1e6;
                TestSet.Meta m = meta.get(path.getFileName().toString());
                for (Detection x : d) {
                    sev.apply(x, im.getWidth(), im.getHeight());
                    if (m != null) {
                        double[] ll = Geo.locate(cam, m.gpsLat(), m.gpsLon(), m.heading(), x, im.getWidth(), im.getHeight());
                        x.lat = ll[0];
                        x.lon = ll[1];
                    }
                }
                d.sort((a, c) -> Double.compare(c.score, a.score));
                return d;
            }
            @Override protected void done() {
                frame.setCursor(Cursor.getDefaultCursor());
                try {
                    List<Detection> d = get();
                    cache.put(key, d);
                    timeCache.put(key, ms);
                    if (id != request.get()) return;
                    all = d;
                    lastMs = ms;
                    selected = -1;
                    refresh();
                } catch (Exception ex) {
                    status.setText("Detection failed: " + rootMessage(ex));
                }
            }
        }.execute();
    }

    void refresh() {
        double t = slider.getValue() / 100.0;
        List<Detection> s = new ArrayList<>();
        for (Detection d : all) if (d.score >= t) s.add(d);
        shown = s;
        table.setRowCount(0);
        int potholes = 0, cracks = 0, worst = -1;
        for (int i = 0; i < s.size(); i++) {
            Detection d = s.get(i);
            if (d.cls == 0) potholes++; else cracks++;
            worst = Math.max(worst, d.severity);
            table.addRow(new Object[]{i + 1, d.className(), String.format(Locale.ROOT, "%.2f", d.score), d.severityName(),
                    String.format(Locale.ROOT, "%.2f", 100 * d.severityScore)});
        }
        cardFound.setText(img == null ? "–" : counts(potholes, cracks));
        cardWorst.setText(worst < 0 ? "none" : Detection.SEVERITY[worst]);
        cardWorst.setForeground(worst < 0 ? TEXT : SEV[worst]);
        cardTime.setText(Double.isNaN(lastMs) || all.isEmpty() && img == null ? "–" : String.format(Locale.ROOT, "%.0f ms", lastMs));
        long gp = gt.stream().filter(g -> g.cls == 0).count(), gc = gt.size() - gp;
        cardTruth.setText(gt.isEmpty() ? "no labels" : counts((int) gp, (int) gc));
        mapsBtn.setEnabled(false);
        canvas.rebuild();
        if (imgPath != null) {
            TestSet.Meta m = meta.get(imgPath.getFileName().toString());
            DetectorBackend b = models.get(model);
            status.setText(String.format(Locale.ROOT, "%s  ·  %d×%d  ·  %s  ·  threshold %.2f  ·  model %.1f MB%s",
                    imgPath.getFileName(), img.getWidth(), img.getHeight(), NICE.getOrDefault(model, model), t,
                    b == null ? 0 : b.modelBytes() / 1048576.0,
                    m == null ? "" : String.format(Locale.ROOT, "  ·  road segment %s (%s), GPS %.5f, %.5f", m.segmentId(), m.roadClass(), m.gpsLat(), m.gpsLon())));
        }
    }

    static String counts(int potholes, int cracks) {
        List<String> parts = new ArrayList<>();
        if (potholes > 0) parts.add(potholes + " pothole" + (potholes == 1 ? "" : "s"));
        if (cracks > 0) parts.add(cracks + " crack" + (cracks == 1 ? "" : "s"));
        return parts.isEmpty() ? "none" : String.join(", ", parts);
    }

    List<Detection> readGroundTruth(Path p, BufferedImage im) {
        try {
            String s = p.toAbsolutePath().toString();
            int k = s.lastIndexOf(File.separator + "images" + File.separator);
            if (k < 0) return List.of();
            Path lab = Path.of(s.substring(0, k) + File.separator + "labels" + File.separator + s.substring(k + 8).replaceFirst("\\.[^.]+$", ".txt"));
            return GroundTruth.read(lab, im.getWidth(), im.getHeight());
        } catch (Exception e) {
            return List.of();
        }
    }

    void loadFolder(Path dir) throws Exception {
        files.clear();
        List<Path> ps;
        try {
            ps = TestSet.load(dir, dir, null, 0).items.stream().map(TestSet.Item::image).toList();  // interleaved classes
        } catch (Exception e) {
            try (Stream<Path> st = Files.list(dir)) {
                ps = st.filter(p -> p.toString().matches("(?i).*\\.(jpg|jpeg|png)$")).sorted().toList();
            }
        }
        for (Path p : ps) files.addElement(p);
        folderLabel.setText(dir.getFileName() + "  ·  " + ps.size() + " images");
        sidebar.setVisible(!ps.isEmpty());
        frame.revalidate();
        if (!ps.isEmpty()) list.setSelectedIndex(0);
    }

    void chooseImage() {
        JFileChooser fc = new JFileChooser(imgPath != null ? imgPath.getParent().toFile() : new File("."));
        fc.setFileFilter(new FileNameExtensionFilter("Images", "jpg", "jpeg", "png"));
        if (fc.showOpenDialog(frame) == JFileChooser.APPROVE_OPTION) openImage(fc.getSelectedFile().toPath());
    }

    void chooseFolder() {
        JFileChooser fc = new JFileChooser(new File("."));
        fc.setFileSelectionMode(JFileChooser.DIRECTORIES_ONLY);
        if (fc.showOpenDialog(frame) == JFileChooser.APPROVE_OPTION) {
            try { loadFolder(fc.getSelectedFile().toPath()); } catch (Exception ex) { status.setText(rootMessage(ex)); }
        }
    }

    void saveResult() {
        if (img == null) return;
        JFileChooser fc = new JFileChooser(new File("."));
        String stem = imgPath.getFileName().toString().replaceFirst("\\.[^.]+$", "");
        fc.setSelectedFile(new File(stem + "_result.png"));
        if (fc.showSaveDialog(frame) != JFileChooser.APPROVE_OPTION) return;
        try {
            ImageIO.write(Overlay.draw(img, shown, cbGt.isSelected() ? gt : null), "png", fc.getSelectedFile());
            status.setText("Saved " + fc.getSelectedFile());
        } catch (Exception ex) {
            status.setText("Save failed: " + rootMessage(ex));
        }
    }

    void openMaps() {
        if (selected < 0 || selected >= shown.size()) return;
        Detection d = shown.get(selected);
        try {
            Desktop.getDesktop().browse(new URI(String.format(Locale.ROOT, "https://www.google.com/maps?q=%.6f,%.6f", d.lat, d.lon)));
        } catch (Exception ex) {
            status.setText(String.format(Locale.ROOT, "Defect location: %.6f, %.6f", d.lat, d.lon));
        }
    }

    TransferHandler dropHandler() {
        return new TransferHandler() {
            @Override public boolean canImport(TransferSupport s) { return s.isDataFlavorSupported(DataFlavor.javaFileListFlavor); }
            @Override @SuppressWarnings("unchecked")
            public boolean importData(TransferSupport s) {
                try {
                    List<File> fs = (List<File>) s.getTransferable().getTransferData(DataFlavor.javaFileListFlavor);
                    if (fs.isEmpty()) return false;
                    File f = fs.get(0);
                    if (f.isDirectory()) loadFolder(f.toPath()); else openImage(f.toPath());
                    return true;
                } catch (Exception e) {
                    return false;
                }
            }
        };
    }

    // ------------------------------------------------------------------ canvas
    final class ImagePane extends JComponent {
        private BufferedImage maskLayer;

        void rebuild() {
            maskLayer = null;
            if (img != null) {
                int w = img.getWidth(), h = img.getHeight();
                int[] px = new int[w * h];
                boolean any = false;
                for (Detection d : shown) {
                    if (d.mask == null || d.maskW != w || d.maskH != h) continue;
                    Color c = d.severity >= 0 ? SEV[d.severity] : AMBER;
                    int argb = (120 << 24) | (c.getRGB() & 0xFFFFFF);
                    for (int i = 0; i < px.length; i++) if (d.mask[i]) { px[i] = argb; any = true; }
                }
                if (any) {
                    maskLayer = new BufferedImage(w, h, BufferedImage.TYPE_INT_ARGB);
                    maskLayer.setRGB(0, 0, w, h, px, 0, w);
                }
            }
            repaint();
        }

        @Override protected void paintComponent(Graphics g0) {
            Graphics2D g = (Graphics2D) g0.create();
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.setColor(new Color(0x15181B));
            g.fillRoundRect(0, 0, getWidth(), getHeight(), 16, 16);
            if (img == null) {
                g.setColor(MUTED);
                g.setFont(getFont().deriveFont(18f));
                String s = "Click Open image or Open folder, or drop a road photo here";
                g.drawString(s, (getWidth() - g.getFontMetrics().stringWidth(s)) / 2, getHeight() / 2);
                g.dispose();
                return;
            }
            double sc = Math.min((getWidth() - 32.0) / img.getWidth(), (getHeight() - 32.0) / img.getHeight());
            int dw = (int) (img.getWidth() * sc), dh = (int) (img.getHeight() * sc);
            int ox = (getWidth() - dw) / 2, oy = (getHeight() - dh) / 2;
            g.drawImage(img, ox, oy, dw, dh, null);
            if (cbMask.isSelected() && maskLayer != null) g.drawImage(maskLayer, ox, oy, dw, dh, null);
            if (cbGt.isSelected()) {
                g.setColor(GT);
                g.setStroke(new BasicStroke(2f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER, 10f, new float[]{8f, 6f}, 0f));
                for (Detection d : gt)
                    g.drawRect(ox + (int) (d.x1 * sc), oy + (int) (d.y1 * sc), (int) (d.width() * sc), (int) (d.height() * sc));
            }
            g.setFont(getFont().deriveFont(Font.BOLD, 13f));
            FontMetrics fm = g.getFontMetrics();
            for (int i = 0; i < shown.size(); i++) {
                Detection d = shown.get(i);
                Color c = d.severity >= 0 ? SEV[d.severity] : AMBER;
                int x = ox + (int) (d.x1 * sc), y = oy + (int) (d.y1 * sc), w = (int) (d.width() * sc), h = (int) (d.height() * sc);
                if (cbBox.isSelected() || i == selected) {
                    if (i == selected) {
                        g.setColor(Color.WHITE);
                        g.setStroke(new BasicStroke(5f));
                        g.drawRect(x - 2, y - 2, w + 4, h + 4);
                    }
                    g.setColor(c);
                    g.setStroke(new BasicStroke(2.5f));
                    g.drawRect(x, y, w, h);
                }
                if (cbLabel.isSelected()) {
                    String t = (i + 1) + "  " + d.className() + " " + String.format(Locale.ROOT, "%.2f", d.score) + " · " + d.severityName();
                    int tw = fm.stringWidth(t) + 12, th = 20;
                    int ly = y - th - 2 < oy ? y + 2 : y - th - 2;
                    g.setColor(c);
                    g.fillRoundRect(x, ly, tw, th, 8, 8);
                    g.setColor(new Color(0x1C2024));
                    g.drawString(t, x + 6, ly + 15);
                }
            }
            g.dispose();
        }
    }

    // ------------------------------------------------------------------ widgets
    static JLabel label(String s, int size, Color c) {
        JLabel l = new JLabel(s);
        l.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, size));
        l.setForeground(c);
        return l;
    }

    static JLabel cardValue() {
        JLabel l = label("–", 16, TEXT);
        l.setFont(l.getFont().deriveFont(Font.BOLD));
        return l;
    }

    static JPanel card(String title, JLabel value) {
        JPanel p = new JPanel(new BorderLayout(0, 4));
        p.setBackground(PANEL2);
        p.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));
        p.add(label(title, 12, MUTED), BorderLayout.NORTH);
        value.setHorizontalAlignment(SwingConstants.LEFT);
        p.add(value, BorderLayout.CENTER);
        return p;
    }

    JCheckBox toggle(String s, boolean on) {
        JCheckBox c = new JCheckBox(s, on);
        c.setOpaque(false);
        c.setForeground(TEXT);
        c.addActionListener(e -> canvas.repaint());
        return c;
    }

    static JButton button(String s) {
        JButton b = new JButton(s);
        b.setFocusPainted(false);
        return b;
    }

    static String rootMessage(Throwable t) {
        while (t.getCause() != null) t = t.getCause();
        return t.getClass().getSimpleName() + ": " + t.getMessage();
    }

    /** Model sizes etc. for tests / harnesses. */
    Map<String, DetectorBackend> loadedModels() { return new LinkedHashMap<>(models); }
}
