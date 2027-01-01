import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import fidelity


class FidelityTest(unittest.TestCase):
    def test_constant_offset_and_extreme_logits(self):
        x = np.array([[10000.,9999.,-10000.], [1.,2.,3.]])
        s = fidelity.score(x,x+5000)
        self.assertEqual((s['mean_kl'],s['fidelity_pct'],s['top1']),(0.,100.,2))

    def test_forward_kl_and_top1(self):
        # P=(3/4,1/4) vs Q=(1/2,1/2); second row has a Top-1 mismatch.
        x = np.log([[.75,.25],[.5,.5]])
        y = np.log([[.5,.5],[.25,.75]])
        report = fidelity.score(x,y)
        self.assertAlmostEqual(report['rows'][0]['kl'],.75*np.log(1.5)+.25*np.log(.5))
        mean = (.75*np.log(1.5)+.25*np.log(.5)+.5*np.log(4/3))/2
        self.assertAlmostEqual(report['mean_kl'],mean)
        self.assertAlmostEqual(report['fidelity_pct'],100*np.exp(-mean))
        self.assertEqual(report['top1'],1)

    def test_invalid_values(self):
        x = np.zeros((2,3))
        for bad in (x[:1], x[:,:2], x+np.nan, x+np.inf):
            with self.assertRaises(ValueError):
                fidelity.score(x,bad)

    def test_oracle_and_tokens(self):
        ids = np.array([[1,2],[3,-1]],dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp, patch.object(fidelity,'VOCAB',3):
            path = Path(tmp)/'logits.npz'
            np.savez(path,revision=fidelity.REV,variant='BF16',input_ids=ids,
                     logits=np.ones((2,3),np.float32))
            self.assertEqual(fidelity.load(path,ids,True)[0],'BF16')
            for wrong,oracle in [(ids,False),(ids[::-1],True),(ids+1,True)]:
                with self.assertRaises(ValueError):
                    fidelity.load(path,wrong,oracle)


if __name__=='__main__':
    unittest.main()
