import unittest
import mlx.core as mx
import numpy as np
from refine import refine


class RefineTest(unittest.TestCase):
    def test_roundtrip(self):
        # Include a partial final chunk, zero group, constant group and outlier.
        rng = np.random.default_rng(42)
        x = rng.normal(0,.01,(17,5,128)).astype(np.float32)
        x[0,0,:64] = 0
        x[0,0,64:] = .07
        x[1,2,43] = 1.
        w = mx.array(x).astype(mx.bfloat16)
        initial = mx.quantize(w.astype(mx.float16),bits=8,group_size=64)
        packed = refine(w)
        def mse(data):
            q,s,b = data
            self.assertEqual((q.dtype,s.dtype,b.dtype),(mx.uint32,mx.float16,mx.float16))
            y = mx.dequantize(q,s.astype(mx.float32),b.astype(mx.float32),bits=8,group_size=64)
            self.assertEqual(y.shape,w.shape)
            return np.mean(np.square(np.asarray(y-w.astype(mx.float32))).reshape(-1,64),axis=1)
        before,after = mse(initial),mse(packed)
        self.assertTrue(np.all(after<=before+1e-14))
        self.assertLess(float(after.mean()),float(before.mean()))

    def test_overflow(self):
        with self.assertRaises(ValueError):
            refine(mx.full((1,1,64),1e20,dtype=mx.bfloat16))


if __name__=='__main__':
    unittest.main()
