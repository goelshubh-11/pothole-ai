package com.roadai.infer;

/** Geodesy + flat-ground pinhole projection used to geotag detections. */
public final class Geo {
    private Geo() {}
    public static final double R = 6_371_008.8;

    public static double haversine(double lat1, double lon1, double lat2, double lon2) {
        double p1 = Math.toRadians(lat1), p2 = Math.toRadians(lat2);
        double dp = p2 - p1, dl = Math.toRadians(lon2 - lon1);
        double a = Math.sin(dp / 2) * Math.sin(dp / 2) + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) * Math.sin(dl / 2);
        return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
    }

    /** Move from (lat, lon) by `forward` metres along heading (deg, clockwise from north) and `right` metres to the right. */
    public static double[] offset(double lat, double lon, double headingDeg, double forward, double right) {
        double h = Math.toRadians(headingDeg);
        double north = forward * Math.cos(h) - right * Math.sin(h);
        double east = forward * Math.sin(h) + right * Math.cos(h);
        double dLat = north / R, dLon = east / (R * Math.cos(Math.toRadians(lat)));
        return new double[]{lat + Math.toDegrees(dLat), lon + Math.toDegrees(dLon)};
    }

    /**
     * Pinhole camera looking down at flat ground. Pixel (u,v) normalised to [0,1] maps to a ground point
     * (forward, right) in metres from the camera. Rays at or above the horizon are clamped to maxRange.
     */
    public record Camera(double heightM, double pitchDeg, double hfovDeg, double vfovDeg, double maxRange) {
        public static Camera dashcam() { return new Camera(1.4, 12, 70, 45, 30); }

        public double[] groundPoint(double uNorm, double vNorm) {
            double below = Math.toRadians(pitchDeg + (vNorm - 0.5) * vfovDeg);
            double fwd = below <= Math.toRadians(1) ? maxRange : Math.min(maxRange, heightM / Math.tan(below));
            double right = fwd * Math.tan(Math.toRadians((uNorm - 0.5) * hfovDeg));
            return new double[]{fwd, right};
        }
    }

    /** Geotag of a box: project its bottom-centre (contact point with the road) from the camera pose. */
    public static double[] locate(Camera cam, double lat, double lon, double heading, Detection d, int imgW, int imgH) {
        double[] g = cam.groundPoint((d.x1 + d.x2) / 2 / imgW, d.y2 / imgH);
        return offset(lat, lon, heading, g[0], g[1]);
    }
}
