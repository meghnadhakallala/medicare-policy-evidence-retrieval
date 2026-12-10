import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_scoped_leakage import leakage

class LeakageTests(unittest.TestCase):
    def test_exact_record_and_different_versions(self):
        x=leakage('LCD-12345-v4',['LCD-12345-v4','LCD-12345-v3','LCD-12346-v4'])
        self.assertEqual(x,dict(outside_exact=2,same_lcd_other_version=1,other_lcd=1))
    def test_scoped_zero(self):
        self.assertEqual(leakage('LCD-12345-v4',['LCD-12345-v4']*5)['outside_exact'],0)

if __name__=='__main__':unittest.main()
