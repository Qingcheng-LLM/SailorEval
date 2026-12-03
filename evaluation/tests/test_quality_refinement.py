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

    def test_dispatch_header_and_observation_time_have_separate_roles(self):
        rows = {row['id']: row for row in read_jsonl(DATA/'message_generation/test.jsonl')}
        row = rows['message_generation/q079']
        self.assertEqual(navtex_input_errors(row), [])
        prompt = build_request(row)['prompt']
        fixed = row['answer']['fixed_fields']
        for value in fixed.values():
            self.assertNotIn(value, prompt)
        self.assertIn('101637 UTC APR 26', prompt)
        bad = copy.deepcopy(row)
        bad['context']['dispatch']['issued_utc'] = '2026-04-10T16:37Z'
        self.assertIn('NAVTEX input/reference fields differ', navtex_input_errors(bad))
        bad = copy.deepcopy(row)
        bad['context']['dispatch']['heading_entries']['notice'] = '136/2026'
        self.assertIn('NAVTEX input/reference fields differ', navtex_input_errors(bad))
        short = rows['message_generation/q104']
        self.assertEqual(short['context']['dispatch']['sequence'], 7)
        self.assertEqual(short['answer']['fixed_fields']['message_id'], 'CW07')
        self.assertEqual(navtex_input_errors(short), [])

    def test_dispatch_checks_include_the_submission_and_keep_legacy_inputs_readable(self):
        rows = read_jsonl(DATA/'message_generation/test.jsonl')
        row = copy.deepcopy(rows[0])
        row['question'] = row['answer']['open_content']
        self.assertIn('complete reference body appears in model input', navtex_input_errors(row))
        legacy = next(r for r in rows if 'datetime_utc' in r['context'])
        self.assertEqual(navtex_input_errors(legacy), [])
        self.assertNotIn('For dispatch briefs', build_request(legacy)['prompt'])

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
