import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from analysis_core import *
class TestAnalysis(unittest.TestCase):
    def test_fft(self):
        t=np.arange(2000)/1000; f,y=get_fft(np.sin(2*np.pi*50*t),1000)
        self.assertAlmostEqual(f[np.argmax(y)],50,places=6)
        self.assertAlmostEqual(y.max(),1,places=2)
    def test_reproducibility(self):
        for x,y in zip(simulate('normal',42),simulate('normal',42)):np.testing.assert_array_equal(x,y)
    def test_csv(self):
        t,a,p=simulate('normal',42);T,A,P,fs=parse_csv(as_csv(t,a,p))
        self.assertAlmostEqual(fs,1000,places=5);np.testing.assert_allclose(t,T,atol=1e-8);np.testing.assert_allclose(a,A,atol=1e-7)
    def test_bad_csv(self):
        for s in ['abc,def\n1,2','time_s,acoustic_v,pressure_kpa\n0,nan,0','time_s,acoustic_v,pressure_kpa\n0,,0']:
            with self.assertRaises(ValueError):parse_csv(s)
    def test_nonuniform(self):
        t,a,p=simulate('normal',42);t[5]+=.0002
        with self.assertRaises(ValueError):parse_csv(as_csv(t,a,p))
    def test_examples(self):
        for m in CONDITIONS:
            t,a,p,fs=parse_csv((Path(__file__).resolve().parents[1]/'examples'/f'{m}.csv').read_text())
            r=analyze(t,a,p,fs,'uploaded');self.assertEqual(r['is_anomaly'],m!='normal');self.assertEqual(len(r['features']),6)
    def test_evaluation(self):
        *_,e,center,iqr=fit_model();self.assertEqual(len(e['cases']),60);self.assertEqual(len(set(c['seed'] for c in e['cases'])),60);self.assertEqual(sum(sum(row) for row in e['ai']['confusion']),60)
        self.assertGreaterEqual(e['ai']['accuracy'],.8)
if __name__=='__main__':unittest.main()
