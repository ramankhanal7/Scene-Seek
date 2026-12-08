import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_seek.evaluation import average_precision, measure, partition, source_id

class EvaluationTests(unittest.TestCase):
    def test_perfect_and_empty(self):
        rows=[{'qid':1,'vid':'v_0_10','query':'x','duration':10,'relevant_windows':[[0,5]]}]
        good,_=measure({1:[[0,5,.9]]},rows)
        bad,_=measure({1:[]},rows)
        self.assertEqual(good['mAP@[0.5:0.95]'],100)
        self.assertEqual(bad['R1@0.5'],0)
        self.assertEqual(bad['no_prediction_queries'],1)
    def test_multiple_gt_and_duplicates(self):
        self.assertEqual(average_precision([[0,5,1]],[[0,5],[10,15]],.5),.5)
        self.assertAlmostEqual(average_precision([[0,5,1],[0,5,.9],[10,15,.8]],[[0,5],[10,15]],.5),5/6)
    def test_score_order(self):
        self.assertEqual(average_precision([[10,15,.1],[0,5,.9]],[[0,5]],.5),1)
    def test_disjoint_deterministic(self):
        rows=[{'vid':f'video_{i}_{a}_{a+10}','qid':i*2+j} for i in range(20) for j,a in enumerate([0,10])]
        p=partition(rows)
        sets=[{source_id(r['vid']) for r in v} for v in p.values()]
        for i,a in enumerate(sets):
            for b in sets[i+1:]:self.assertFalse(a&b)
        reverse=partition(list(reversed(rows)))
        self.assertEqual({k:{r['qid'] for r in v} for k,v in p.items()}, {k:{r['qid'] for r in v} for k,v in reverse.items()})
    def test_official_metric_fixture(self):
        import json
        fixture=json.loads((Path(__file__).parent/'fixtures/official_metrics.json').read_text())
        predictions={r['qid']:r['pred_relevant_windows'] for r in fixture['predictions']}
        actual,_=measure(predictions,fixture['ground_truth'])
        for key,value in fixture['expected'].items():
            self.assertEqual(round(actual[key],2),value)

    def test_missing_or_invalid_predictions(self):
        rows=[{'qid':1,'duration':10,'relevant_windows':[[0,5]]}]
        with self.assertRaises(ValueError):measure({},rows)
        with self.assertRaises(ValueError):measure({1:[[0,11,.9]]},rows)
        with self.assertRaises(ValueError):measure({1:[[0,5,float('nan')]]},rows)

if __name__=='__main__':unittest.main()
