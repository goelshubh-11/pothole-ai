package com.roadai.experiments;

import com.roadai.data.PatchDataset;
import com.roadai.nn.Activation;
import com.roadai.nn.Init;
import com.roadai.nn.Mlp;
import com.roadai.nn.Param;
import com.roadai.tensor.GradCheck;
import com.roadai.tensor.Linalg;
import com.roadai.tensor.Tensor;
import com.roadai.viz.Png;
import com.roadai.viz.Report;
import com.roadai.viz.Svg;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Mathematical sandbox (project step 3): tensors, broadcasting, inner
 * products, reshaping, SVD and numerical gradient checking, each with a
 * printed/visual explanation.
 */
public final class SandboxDemo {
    private SandboxDemo() {}

    public static void run(Path out, Report rep) throws IOException {
        rep.h2("1. Tensor sandbox");

        // --- reshape
        Tensor a = Tensor.arange(2, 3, 4);
        Tensor r = a.reshape(4, -1);
        rep.p("Reshape re-interprets the same row-major buffer with new strides. arange(24) as shape [2,3,4] "
                + "has strides " + java.util.Arrays.toString(a.strides) + "; reshape(4,-1) infers -1 = 6 with no copy:");
        rep.pre(r.toString());

        // --- broadcasting: per-channel normalisation of an image batch
        Tensor img = Tensor.arange(3, 2, 2);                         // C x H x W
        Tensor mean = new Tensor(new double[]{1.5, 5.5, 9.5}, 3, 1, 1);  // per-channel mean
        Tensor norm = img.sub(mean);
        rep.p("Broadcasting: image [3,2,2] minus per-channel mean [3,1,1] -> [3,2,2]. The size-1 dims get "
                + "stride 0, so each channel mean is reused over H and W (exactly how ImageNet normalisation is applied "
                + "before the ResNet backbone).");
        rep.pre("image =\n" + img + "mean =\n" + mean + "image - mean =\n" + norm);
        Tensor row = new Tensor(new double[]{10, 20, 30}, 1, 3), col = new Tensor(new double[]{1, 2}, 2, 1);
        rep.pre("[2,1] + [1,3] -> outer sum [2,3]\n" + col.add(row));

        // --- inner products: cosine similarity between road patches
        PatchDataset ds = PatchDataset.synthesize(4, 11);
        Tensor p0 = new Tensor(ds.x[1], 256), p1 = new Tensor(ds.x[4], 256), c0 = new Tensor(ds.x[2], 256);
        double cosPP = cos(p0, p1), cosPC = cos(p0, c0);
        rep.p(String.format("Inner product <a,b> = sum a_i b_i. Cosine similarity of mean-centred patches: "
                + "pothole-vs-pothole = %.3f, pothole-vs-crack = %.3f. A dense layer computes exactly these inner "
                + "products between its weight rows and the input.", cosPP, cosPC));

        // --- matmul as a batch of inner products
        Tensor w = Tensor.randn(new Random(1), 0.1, 4, 256);
        Tensor xb = new Tensor(concat(ds.x[0], ds.x[1], ds.x[2]), 3, 256);
        Tensor z = xb.matmul(w.transpose());
        rep.p("Dense layer as matmul: X[3,256] x W^T[256,4] = Z[3,4]; Z[i,j] is the inner product of sample i with neuron j.");
        rep.pre(z.toString());

        // --- SVD of a road image
        PatchDataset big = PatchDataset.synthesize(30, 5);
        double[][] imgRows = new double[64][64];
        Random rr = new Random(3);
        for (int ty = 0; ty < 4; ty++) for (int tx = 0; tx < 4; tx++) {
            double[] tile = big.x[rr.nextInt(big.size())];
            for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) imgRows[ty * 16 + y][tx * 16 + x] = tile[y * 16 + x];
        }
        Tensor road = Tensor.matrix(imgRows);
        Linalg.Svd svd = Linalg.svd(road);
        int[] ranks = {1, 4, 8, 16, 32, 64};
        double[][] tiles = new double[ranks.length + 1][];
        String[] caps = new String[ranks.length + 1];
        tiles[0] = road.data; caps[0] = "original";
        List<List<String>> rows = new ArrayList<>();
        for (int i = 0; i < ranks.length; i++) {
            Tensor rec = svd.reconstruct(ranks[i]);
            tiles[i + 1] = rec.data;
            double err = rec.sub(road).norm() / road.norm();
            caps[i + 1] = "rank " + ranks[i];
            rows.add(List.of(String.valueOf(ranks[i]), String.format("%.4f", svd.energy(ranks[i])), String.format("%.4f", err)));
        }
        Png.save(Png.grid(tiles, 64, 7, 2, true, caps), out.resolve("svd_reconstruction.png"));
        double[] sv = svd.s();
        Svg.save(Svg.line("Singular value spectrum of a 64x64 road mosaic", "index", "sigma", List.of(
                new Svg.Series("singular values", Svg.range(sv.length), sv)), true), out.resolve("svd_spectrum.svg"));
        rep.p("SVD A = U S V^T (one-sided Jacobi, implemented in Linalg.svd). Keeping the top-k singular values gives the "
                + "best rank-k approximation (Eckart-Young). Road texture is high-rank noise, while potholes and cracks are "
                + "captured by the leading components.");
        rep.table(List.of("rank k", "energy kept", "relative error"), rows);
        rep.img("svd_reconstruction.png", "Rank-k reconstructions of a road mosaic");
        rep.img("svd_spectrum.svg", "Singular value spectrum (log scale)");
        Tensor recon = svd.reconstruct(64);
        rep.p(String.format("Full-rank reconstruction error ||A - USV^T|| / ||A|| = %.2e (sanity check).",
                recon.sub(road).norm() / road.norm()));

        // --- gradient check of an MLP
        rep.h2("2. Numerical gradient checking");
        Mlp net = new Mlp(new int[]{256, 16, 3}, Activation.TANH, Init.XAVIER, 0, 9);
        double[] x = ds.x[1];
        int label = ds.y[1];
        net.zeroGrad();
        net.trainStepClassify(x, label);
        List<List<String>> gc = new ArrayList<>();
        for (Param p : net.params()) {
            double[] analytic = p.g.clone();
            GradCheck.Result res = GradCheck.check(p.w, analytic, () -> {
                double[] logits = net.forward(x, false);
                return com.roadai.nn.Loss.softmaxCrossEntropy(logits, label, new double[logits.length]);
            }, 1e-5, 200);
            gc.add(List.of(p.name, String.valueOf(res.checked()), String.format("%.2e", res.maxRelError()),
                    res.passed(1e-5) ? "PASS" : "FAIL"));
        }
        rep.p("Analytic backprop gradients vs central differences (L(w+h)-L(w-h))/2h with h=1e-5, MLP 256-16-3 (tanh):");
        rep.table(List.of("parameter", "coords checked", "max relative error", "result (<1e-5)"), gc);
    }

    static double cos(Tensor a, Tensor b) {
        Tensor ac = a.sub(new Tensor(new double[]{a.mean()}, 1));
        Tensor bc = b.sub(new Tensor(new double[]{b.mean()}, 1));
        return ac.dot(bc) / (ac.norm() * bc.norm());
    }

    static double[] concat(double[]... arrs) {
        int n = 0;
        for (double[] a : arrs) n += a.length;
        double[] o = new double[n];
        int k = 0;
        for (double[] a : arrs) { System.arraycopy(a, 0, o, k, a.length); k += a.length; }
        return o;
    }
}
