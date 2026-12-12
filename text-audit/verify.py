"""Synthetic fixtures only. Run from the module directory with python3 -B verify.py."""
import json
import tempfile
import unittest
from pathlib import Path

import benchmark as b
from rules import Places

ALIASES = {'P01':['Véldor','Veldorian'], 'P02':['Mavren','Upper Mavren']}


class Audit(unittest.TestCase):
    def test_totals(self):
        results = b.tally(b.load())
        self.assertEqual(len(results), 8)
        for name, correct, calls, changes in [('A',131,11,4),('B',134,4,0),
                                              ('agreement',134,4,0),('rule',135,6,0)]:
            for mode in ('masked','unmasked'):
                r = results[name+'_'+mode]
                self.assertEqual([r['reference_'+k] for k in 'ECRPN'], [4,3,26,11,96])
                self.assertEqual((r['n'],r['correct_classes'],r['changed_classes']), (140,correct,changes))
                self.assertEqual((r['explicit_tp'],r['explicit_predicted']),(4,calls))
                self.assertAlmostEqual(r['f1'],8/(4+calls))
                self.assertEqual(r['positive_calls'], r['supported_calls'])

    def test_offsets(self):
        p=Places(ALIASES)
        text='Veldor’s Veldorian guide at Upper Mavren'
        masked, indices=p.mask(text)
        self.assertEqual(masked,'P01’s P01 guide at P02')
        for start,end,left,right in indices:
            self.assertEqual(p.locate(text[start:end])[0].code,masked[left:right])
        self.assertRaises(ValueError,p.mask,'P01 at Veldor')
        self.assertRaises(ValueError,Places,{'P01':['Veldor'],'P02':['Véldor']})

    def test_synthetic_inputs(self):
        samples=[
            ('A drone flew and returned from Véldor to Mavren.', 'E'),
            ('It will go from Veldor to Mavren.', 'P'),
            ('The tram fare was paid from Veldor to Mavren.', 'R'),
            ('A robot entrusted in Veldor was left in Mavren.', 'C'),
            ('A bus never went from Veldor to Mavren.', 'N'),
            ('A train went from Veldor <gap> to Mavren.', 'N')]
        data={'aliases':ALIASES,'rows':[
            {'text':s, 'reference':[k,'',''] if k=='N' else [k,'P01','P02']} for s,k in samples]}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'synthetic.json'
            path.write_text(json.dumps(data))
            results=b.tally(b.custom(path))
        for stats in results.values():
            self.assertEqual(stats['correct_classes'],len(samples))
            self.assertEqual(stats['supported_calls'],4)

    def test_direction_and_abstention(self):
        rows=b.collapse([('check', ('E','X','Y'), ('E','Y','X',True), ('N','','',False))])
        result=b.tally(rows)
        self.assertEqual(result['check_masked']['explicit_reversals'],1)
        self.assertEqual(result['check_masked']['f1'],0)
        self.assertIsNone(result['check_unmasked']['precision'])


if __name__=='__main__':
    unittest.main()
