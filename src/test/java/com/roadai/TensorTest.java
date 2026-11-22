package com.roadai;

import com.roadai.tensor.Linalg;
import com.roadai.tensor.Tensor;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TensorTest {
    @Test void reshapeInfersDimensionAndSharesData() {
        Tensor a = Tensor.arange(2, 3, 4);
        Tensor b = a.reshape(4, -1);
        assertArrayEquals(new int[]{4, 6}, b.shape);
        b.data[0] = 99;
        assertEquals(99, a.get(0, 0, 0), 0);
        assertThrows(IllegalArgumentException.class, () -> a.reshape(5, -1));
    }

    @Test void broadcastingFollowsNumpyRules() {
        Tensor col = new Tensor(new double[]{1, 2}, 2, 1), row = new Tensor(new double[]{10, 20, 30}, 1, 3);
        Tensor s = col.add(row);
        assertArrayEquals(new int[]{2, 3}, s.shape);
        assertEquals(32, s.get(1, 2), 1e-12);
        Tensor img = Tensor.arange(3, 2, 2), mean = new Tensor(new double[]{1, 2, 3}, 3, 1, 1);
        assertEquals(img.get(2, 1, 1) - 3, img.sub(mean).get(2, 1, 1), 1e-12);
        assertArrayEquals(new int[]{3, 4}, Tensor.broadcastShape(new int[]{3, 1}, new int[]{4}));
        assertThrows(IllegalArgumentException.class, () -> Tensor.broadcastShape(new int[]{3}, new int[]{4}));
    }

    @Test void matmulAndInnerProduct() {
        Tensor a = Tensor.matrix(new double[][]{{1, 2}, {3, 4}}), b = Tensor.matrix(new double[][]{{5, 6}, {7, 8}});
        assertTrue(a.matmul(b).allClose(Tensor.matrix(new double[][]{{19, 22}, {43, 50}}), 1e-12));
        assertEquals(1 * 5 + 2 * 6 + 3 * 7 + 4 * 8, a.dot(b), 1e-12);
        assertTrue(a.transpose().transpose().allClose(a, 0));
        assertEquals(4, a.sumAxis(0).get(0, 0), 1e-12);
    }

    @Test void svdReconstructsAndIsOrthonormal() {
        Random r = new Random(1);
        for (int[] shp : new int[][]{{8, 5}, {5, 8}, {12, 12}}) {
            Tensor a = Tensor.randn(r, 1, shp);
            Linalg.Svd s = Linalg.svd(a);
            Tensor rec = s.reconstruct(Math.min(shp[0], shp[1]));
            assertTrue(rec.allClose(a, 1e-9), "reconstruction " + java.util.Arrays.toString(shp));
            for (int i = 1; i < s.s().length; i++) assertTrue(s.s()[i - 1] >= s.s()[i] - 1e-12);
            Tensor vtv = s.v().transpose().matmul(s.v());
            for (int i = 0; i < vtv.shape[0]; i++) assertEquals(1, vtv.get(i, i), 1e-9);
        }
        // rank-1 matrix has one non-zero singular value
        Tensor u = new Tensor(new double[]{1, 2, 3}, 3, 1), v = new Tensor(new double[]{4, 5}, 1, 2);
        Linalg.Svd s1 = Linalg.svd(u.matmul(v));
        assertEquals(Math.sqrt(14) * Math.sqrt(41), s1.s()[0], 1e-9);
        assertEquals(0, s1.s()[1], 1e-9);
    }
}
