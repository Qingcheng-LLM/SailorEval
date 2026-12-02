import copy
import json
import math
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from evaluation.metrics import parse_choice,parse_json_object,geodesic_km,score_rows
from evaluation.prompts import build_request
from evaluation.io import DATA,load_json,read_jsonl
from evaluation.dataset import select_rows


class MetricTests(unittest.TestCase):
    def test_choice_parser_does_not_pick_letters_in_reasoning(self):
        with self.assertRaises(ValueError): parse_choice('A is tempting but B may be correct.')
        self.assertEqual(parse_choice('A is tempting.\nFinal Answer: B'),'B')
        with self.assertRaises(ValueError): parse_choice('Final Answer: A\nFinal Answer: B')

    def test_nonfinite_and_out_of_range_coordinates_rejected(self):
        for value in ['{"LAT":NaN,"LON":0}',{'LAT':'inf','LON':0},{'LAT':91,'LON':0},{'LAT':True,'LON':0}]:
            with self.assertRaises(ValueError): geodesic_km(value,{'LAT':0,'LON':0})

    def test_wgs84_distance_km_and_hemispheres(self):
        reference={'LAT':0,'LON':0}
        self.assertEqual(geodesic_km(reference,reference),0)
        self.assertAlmostEqual(geodesic_km({'LAT':0,'LON':1},reference),111.319490793,places=6)
        self.assertGreater(geodesic_km({'LAT':-30,'LON':-20},{'LAT':30,'LON':20}),7000)

    def test_missing_mcq_response_keeps_denominator(self):
        task={'id':'mcq','kind':'mcq'}
        rows=[{'id':'1','answer':'A'},{'id':'2','answer':'B'}]
        with self.assertRaises(ValueError): score_rows(task,rows,[{'id':'1','response':'A'}])
        summary,_=score_rows(task,rows,[{'id':'1','response':'A'}],allow_incomplete=True)
        self.assertEqual(summary['accuracy'],50)
        self.assertFalse(summary['complete'])

    def test_route_failure_does_not_report_better_official_average(self):
        task={'id':'route_prediction','kind':'trajectory'}
        rows=[{'id':str(i),'answer':{'LAT':0,'LON':0}} for i in range(2)]
        result,_=score_rows(task,rows,[{'id':'0','response':'{"LAT":0,"LON":0}'},{'id':'1','response':'invalid'}])
        self.assertIsNone(result['mgde_km'])
        self.assertEqual(result['diagnostic_mgde_valid_only_km'],0)
        self.assertEqual(result['coverage'],0.5)

    def test_unknown_and_duplicate_ids_rejected(self):
        task={'id':'mcq','kind':'mcq'}; rows=[{'id':'1','answer':'A'}]
        for responses in [[{'id':'other','response':'A'}],[{'id':'1','response':'A'},{'id':'1','response':'A'}]]:
            with self.assertRaises(ValueError): score_rows(task,rows,responses)

    def test_navtex_fixed_field_weight(self):
        answer={'fixed_fields':{'message_id':'AA01','datetime':'010000 UTC JAN 26','category_line':'TEST'},'open_content':'one two three four five six'}
        row={'id':'1','answer':answer}
        result,_=score_rows({'id':'message_generation','kind':'generation'},[row],[{'id':'1','response':json.dumps({'model_answer':answer})}])
        self.assertAlmostEqual(result['score'],100)
        changed=copy.deepcopy(answer); changed['fixed_fields']['message_id']='AA02'
        result,_=score_rows({'id':'message_generation','kind':'generation'},[row],[{'id':'1','response':json.dumps(changed)}])
        self.assertAlmostEqual(result['score'],0.8*(200/3)+20)

    def test_text_output_cannot_masquerade_as_audio_generation(self):
        task={'id':'radio_generation','kind':'generation'}
        rows=[{'id':'1','answer':'Mayday this is vessel one over'}]
        response=[{'id':'1','response':'Mayday this is vessel one over'}]
        result,_=score_rows(task,rows,response)
        self.assertEqual(result['failed'],1)
        result,_=score_rows(task,rows,response,text_surrogate=True)
        self.assertEqual(result['failed'],0)
        self.assertIn('not_paper_audio',result['evaluation_mode'])


class RequestTests(unittest.TestCase):
    def test_archived_expert_proposal_is_not_a_runtime_dependency(self):
        with self.assertRaisesRegex(ValueError,'full test set only'):
            select_rows('maritime_english',subset='proposed_expert')
    def test_references_and_future_source_paths_do_not_enter_prompt(self):
        row={'id':'route_prediction/1','task':'route_prediction','question':'Predict at target time.',
             'context':{'trajectory':[{'LAT':'10','LON':'20'}],'target_time':'future'},
             'answer':{'LAT':'SECRET_LAT','LON':'SECRET_LON'},
             'metadata':{'trajectory_source':'DO_NOT_FORWARD_META.csv','mmsi':'SECRET_MMSI'},
             'provenance':{'trajectory_source':'DO_NOT_FORWARD.csv'},'media':{}}
        payload=json.dumps(build_request(row))
        for secret in ['SECRET_LAT','SECRET_LON','SECRET_MMSI','DO_NOT_FORWARD','metadata','provenance','"answer"']:
            self.assertNotIn(secret,payload)

    def test_audio_ablation_never_substitutes_reference_transcript(self):
        row={'id':'radio_understanding/x','task':'radio_understanding','question':'What was heard?',
             'options':dict(A='one',B='two',C='three',D='four'),'answer':'A',
             'media':{'audio':'clean.wav','audio_noisy':'noisy.wav'},'provenance':{'evidence':'SECRET_TRANSCRIPT'}}
        full=build_request(row); ablated=build_request(row,modality='text_only')
        self.assertEqual(full['media'],{'audio':'clean.wav'})
        self.assertEqual(ablated['media'],{})
        self.assertEqual(full['prompt'],ablated['prompt'])
        self.assertNotIn('SECRET_TRANSCRIPT',json.dumps(full))

    def test_cot_restricted_to_paper_comparison_tasks(self):
        with self.assertRaises(ValueError): build_request({'id':'x','task':'route_prediction'},mode='cot')

    def test_runner_resume_is_bound_to_exact_configuration(self):
        from evaluation.cli import run
        calls=[]
        class FakeAdapter:
            def __init__(self,config,out): pass
            def predict(self,request,parameters):
                calls.append(request)
                return {'response':'Final Answer: A'}
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory); config_path=folder/'config.json'
            config={'model':'fixture-model','model_revision':'fixture-revision','adapter':'fixture:Adapter','capabilities':['text']}
            config_path.write_text(json.dumps(config),encoding='utf-8')
            args=SimpleNamespace(task='maritime_english',subset='full',limit=2,mode='direct',modality='full',
                                 audio_variant='clean',out=folder/'run',config=config_path,resume=False)
            with patch('evaluation.cli.factory',return_value=FakeAdapter):
                self.assertEqual(run(args),0)
                args.resume=True
                self.assertEqual(run(args),0)
                self.assertEqual(len(calls),2)
                config['model_revision']='changed-revision'; config_path.write_text(json.dumps(config),encoding='utf-8')
                with self.assertRaises(ValueError): run(args)
            for request in calls: self.assertNotIn('answer',request)


class FrozenDataTests(unittest.TestCase):
    def test_standalone_dataset_counts_and_directories(self):
        manifest=load_json(DATA/'manifest.json')
        active={r['id'] for t in manifest['tasks'] for r in read_jsonl(DATA/t['path'])}
        self.assertEqual(len(active),manifest['count'])
        self.assertEqual(sum(t['count'] for t in manifest['tasks']),manifest['count'])
        self.assertEqual({p.name for p in DATA.iterdir() if p.is_dir()},
                         {t['id'] for t in manifest['tasks']}|{'assets'})
        for task in manifest['tasks']:
            self.assertNotIn('source',task)
            for row in read_jsonl(DATA/task['path']): self.assertNotIn('provenance',row)

    def test_golden_scoring_selected_real_samples(self):
        manifest=load_json(DATA/'manifest.json')
        for task in manifest['tasks']:
            if not task['count'] or task['id']=='radio_generation': continue
            rows=read_jsonl(DATA/task['path'])[:2]
            responses=[]
            for row in rows:
                answer=row['answer']
                responses.append({'id':row['id'],'response':json.dumps(answer) if isinstance(answer,dict) else answer})
            summary,_=score_rows(task,rows,responses)
            self.assertTrue(summary['complete'],task['id'])
            if task['kind']=='trajectory': self.assertEqual(summary['mgde_km'],0)
            elif task['id']=='message_generation': self.assertAlmostEqual(summary['score'],100)
            else: self.assertEqual(summary['accuracy'],100)


if __name__=='__main__': unittest.main()
