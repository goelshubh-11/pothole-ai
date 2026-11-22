package com.roadai.nn;

import java.util.Random;

/** Weight initialisation schemes compared in the ablation study. */
public enum Init {
    ZERO, SMALL_RANDOM, XAVIER, HE;

    public void fill(double[] w, int fanIn, int fanOut, Random rnd) {
        double std = switch (this) {
            case ZERO -> 0.0;
            case SMALL_RANDOM -> 0.01;
            case XAVIER -> Math.sqrt(2.0 / (fanIn + fanOut));
            case HE -> Math.sqrt(2.0 / fanIn);
        };
        for (int i = 0; i < w.length; i++) w[i] = rnd.nextGaussian() * std;
    }
}
