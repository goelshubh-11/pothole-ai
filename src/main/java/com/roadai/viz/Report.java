package com.roadai.viz;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/** Accumulates a Markdown + HTML report for an experiment run. */
public final class Report {
    private final StringBuilder md = new StringBuilder();
    private final StringBuilder html = new StringBuilder();
    private final String title;

    public Report(String title) {
        this.title = title;
        md.append("# ").append(title).append("\n\n");
    }

    public Report h2(String s) { md.append("\n## ").append(s).append("\n\n"); html.append("<h2>").append(Svg.esc(s)).append("</h2>\n"); return this; }
    public Report p(String s) { md.append(s).append("\n\n"); html.append("<p>").append(Svg.esc(s)).append("</p>\n"); return this; }
    public Report pre(String s) { md.append("```\n").append(s).append("\n```\n\n"); html.append("<pre>").append(Svg.esc(s)).append("</pre>\n"); return this; }

    public Report img(String relPath, String caption) {
        md.append("![").append(caption).append("](").append(relPath).append(")\n\n");
        html.append("<figure><img src='").append(relPath).append("' style='max-width:100%'><figcaption>")
            .append(Svg.esc(caption)).append("</figcaption></figure>\n");
        return this;
    }

    public Report table(List<String> header, List<List<String>> rows) {
        md.append("| ").append(String.join(" | ", header)).append(" |\n|");
        for (int i = 0; i < header.size(); i++) md.append("---|");
        md.append('\n');
        for (List<String> r : rows) md.append("| ").append(String.join(" | ", r)).append(" |\n");
        md.append('\n');
        html.append("<table><tr>");
        for (String h : header) html.append("<th>").append(Svg.esc(h)).append("</th>");
        html.append("</tr>");
        for (List<String> r : rows) {
            html.append("<tr>");
            for (String c : r) html.append("<td>").append(Svg.esc(c)).append("</td>");
            html.append("</tr>");
        }
        html.append("</table>\n");
        return this;
    }

    public Report kv(Map<String, ?> m) {
        List<List<String>> rows = new java.util.ArrayList<>();
        m.forEach((k, v) -> rows.add(List.of(k, String.valueOf(v))));
        return table(List.of("key", "value"), rows);
    }

    public void write(Path dir, String baseName) throws IOException {
        Files.createDirectories(dir);
        Files.writeString(dir.resolve(baseName + ".md"), md.toString());
        String page = "<!DOCTYPE html><html><head><meta charset='utf-8'><title>" + Svg.esc(title) + "</title><style>"
                + "body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222}"
                + "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;font-size:13px}"
                + "th{background:#f3f3f3}pre{background:#f7f7f7;padding:10px;overflow:auto;font-size:12px}"
                + "figcaption{font-size:12px;color:#555}</style></head><body><h1>" + Svg.esc(title) + "</h1>\n"
                + html + "</body></html>";
        Files.writeString(dir.resolve(baseName + ".html"), page);
    }
}
