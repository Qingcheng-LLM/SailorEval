import copy
import math
import unittest

from evaluation.io import DATA,read_jsonl
from evaluation.prompts import build_request
from evaluation.quality import navtex_input_errors


class QualityRefinementTests(unittest.TestCase):
    def test_semantic_generation_does_not_supply_the_target_body(self):
        rows=read_jsonl(DATA/'message_generation/test.jsonl')
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(navtex_input_errors(row),[],row['id'])
            self.assertNotIn('body_points',row['context'])
            self.assertNotIn(row['answer']['open_content'],build_request(row)['prompt'])
        corrupted=copy.deepcopy(rows[0]);corrupted['context']['hidden_reference']=corrupted['answer']['open_content']
        self.assertIn('complete reference body appears in model input',navtex_input_errors(corrupted))

    def test_source_coordinates_and_cancellation_cannot_silently_drift(self):
        row=read_jsonl(DATA/'message_generation/test.jsonl')[0]
        self.assertTrue(row['context']['semantic_facts']['reported_positions'])
        corrupted=copy.deepcopy(row)
        corrupted['context']['semantic_facts']['reported_positions'][0]['first_coordinate']='00-00-00N'
        self.assertIn('semantic positions differ from source reference',navtex_input_errors(corrupted))
        corrupted=copy.deepcopy(row)
        corrupted['context']['semantic_facts']['cancellation']['prior_warning_ids']=['999999/99']
        self.assertIn('cancellation identifier absent from source reference',navtex_input_errors(corrupted))

    def test_numerical_answers_have_independent_physical_checks(self):
        tasks=['chart_usage','ship_structure','marine_engineering','navigation_environment']
        rows={r['id']:r for tid in tasks for r in read_jsonl(DATA/tid/'test.jsonl')}
        correct=lambda uid:rows[uid]['options'][rows[uid]['answer']]
        self.assertAlmostEqual(10000*math.radians(10)*(0.1+0.3+0.35),1308.99694,places=4)
        self.assertEqual(correct('ship_structure/0318'),'1,309 kJ')
        self.assertAlmostEqual((2.40-2.10)*80/60*1000,400,places=8)
        self.assertIn('falls by 400 kW',correct('marine_engineering/Q125'))
        self.assertLess(3.2-0.5-2.4-0.2,0.4)
        self.assertGreater(3.2+1.2-2.4-0.2,0.4)
        self.assertTrue(correct('chart_usage/0509').startswith('B only'))
        self.assertIn('9.49 NM',correct('navigation_environment/0509'))

    def test_professional_chart_regions_are_bounded_and_have_no_transcribed_answers(self):
        rows=read_jsonl(DATA/'electronic_chart/test.jsonl')
        revised=[r for r in rows if 'chart_regions' in r.get('context',{})]
        self.assertTrue(revised)
        for row in revised:
            self.assertEqual(set(row['context']),{'coordinates','chart_regions'})
            self.assertTrue(row['media']['image'])
            for box in row['context']['chart_regions'].values():
                x0,y0,x1,y1=box
                self.assertTrue(0<=x0<x1<=1000 and 0<=y0<y1<=1000)
            full=build_request(row);text_only=build_request(row,modality='text_only')
            self.assertEqual(full['prompt'],text_only['prompt'])
            self.assertIn('image',full['media']);self.assertEqual(text_only['media'],{})


if __name__=='__main__':unittest.main()
