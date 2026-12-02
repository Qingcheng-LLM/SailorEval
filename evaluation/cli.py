import argparse
import importlib
import json
import sys
from pathlib import Path

from .io import ROOT,DATA,load_json,read_jsonl,write_json,write_jsonl,sha256
from .dataset import select_rows
from .prompts import build_request
from .metrics import score_rows
from .security import validate_public_config,safe_error


def factory(name):
    module,attribute=name.split(':',1)
    return getattr(importlib.import_module(module),attribute)


def request_rows(args):
    manifest,task,rows=select_rows(args.task,args.subset,args.limit)
    requests=[build_request(r,args.mode,args.modality,args.audio_variant) for r in rows]
    return manifest,task,rows,requests


def fingerprint(requests,config):
    import hashlib
    task=next(t for t in load_json(DATA/'manifest.json')['tasks'] if t['id']==requests[0]['task'])
    content=dict(requests=requests,config=config,dataset_manifest_sha256=sha256(DATA/'manifest.json'),
                 task_data_sha256=sha256(DATA/task['path']),
                 protocol_sha256=sha256(ROOT/'evaluation/configs/protocol.json'),
                 prompts_sha256=sha256(ROOT/'evaluation/configs/prompts.json'))
    return hashlib.sha256(json.dumps(content,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def run(args):
    manifest,task,rows,requests=request_rows(args)
    config=load_json(args.config)
    validate_public_config(config)
    for key in ['model','model_revision']:
        if not config.get(key) or 'REPLACE_' in config[key]: raise ValueError('Fill exact '+key+' in model configuration')
    for field in ['asr','pipeline_asr']:
        if config.get(field,{}):
            checkpoint=config[field].get('checkpoint_path')
            if checkpoint:
                config[field]['checkpoint_sha256']=sha256(Path(checkpoint))
    if args.mode=='cot' and args.modality!='full': raise ValueError('Do not combine the separate paper CoT and modality ablations')
    if args.task=='radio_generation' and not config.get('asr'): raise ValueError('Audio generation run requires an ASR configuration; use a local Whisper Large-v3 checkpoint')
    expected_capabilities={'image':'vision','audio':'audio_input'}
    for req in requests:
        for kind in req['media']:
            if expected_capabilities[kind] not in config['capabilities']: raise ValueError('Model lacks required capability: '+expected_capabilities[kind])
        if req['output_modality']=='audio' and 'audio_output' not in config['capabilities']: raise ValueError('Model lacks audio_output capability')
    out=args.out.resolve()
    if out.is_relative_to(DATA) or out==ROOT: raise ValueError('Run output must be outside datasets and not the project root')
    signature=fingerprint(requests,config)
    metadata_path=out/'run.json'; response_path=out/'responses.jsonl'
    if metadata_path.exists():
        if not args.resume: raise ValueError('Run exists: use --resume with the identical configuration')
        if load_json(metadata_path)['fingerprint']!=signature: raise ValueError('Resume fingerprint differs: data/config/prompts changed')
    elif response_path.exists(): raise ValueError('Response file exists without matching run metadata')
    protocol=load_json(ROOT/'evaluation/configs/protocol.json')['added_defaults_not_reported_in_paper']
    parameters=dict(temperature=protocol['temperature'],top_p=protocol['top_p'],seed=protocol['seed'])
    parameters[config.get('token_limit_parameter','max_completion_tokens')]=protocol['max_output_tokens_cot' if args.mode=='cot' else 'max_output_tokens_direct']
    for key in config.get('omit_parameters',[]): parameters.pop(key,None)
    out.mkdir(parents=True,exist_ok=True)
    write_json(metadata_path,dict(fingerprint=signature,dataset_version=manifest['dataset_version'],
               task=args.task,subset=args.subset,mode=args.mode,modality=args.modality,audio_variant=args.audio_variant,
               selected_count=len(requests),model_config=config,effective_parameters=parameters,
               dataset_manifest_sha256=sha256(DATA/'manifest.json'),
               task_data_sha256=sha256(DATA/task['path']),
               protocol_sha256=sha256(ROOT/'evaluation/configs/protocol.json'),
               prompts_sha256=sha256(ROOT/'evaluation/configs/prompts.json'),
               paper_result_reproduction=False))
    write_jsonl(out/'requests.jsonl',requests)
    prior=read_jsonl(response_path) if response_path.exists() else []
    if len({r['id'] for r in prior})!=len(prior): raise ValueError('Duplicate IDs in existing response file')
    completed={r['id'] for r in prior}; expected={r['id'] for r in requests}
    if not completed<=expected: raise ValueError('Unknown IDs in existing response file')
    if completed==expected:
        print('All selected requests already recorded; no API calls made.'); return 0
    try:
        adapter=factory(config['adapter'])(config,out)
        asr=factory(config['asr']['adapter'])(config['asr']) if config.get('asr') else None
    except Exception as exc:
        raise ValueError('Adapter initialization failed ('+type(exc).__name__+'); raw details are omitted to protect credentials') from None
    with response_path.open('a',encoding='utf-8',newline='\n') as stream:
        for i,request in enumerate(requests,1):
            if request['id'] in completed: continue
            try:
                response=adapter.predict(request,parameters)
                if request['output_modality']=='audio': response.update(asr.transcribe(response['audio_path']))
                row=dict(id=request['id'],**response)
            except Exception as exc:
                # Preserve failure in denominator; no content-based retry/best-of.
                row=dict(id=request['id'],**safe_error(exc))
            stream.write(json.dumps(row,ensure_ascii=False)+'\n'); stream.flush()
            print(f'{i}/{len(requests)} {request["id"]}: '+('failed' if row.get('error') else 'recorded'),flush=True)
    return 0


def main():
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description='SailorEval validation, model requests and scoring')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('list')
    validate=sub.add_parser('validate'); validate.add_argument('--write-checksums',action='store_true'); validate.add_argument('--strict-release',action='store_true')
    validate.add_argument('--out',type=Path,help='Optional validation report outside datasets; no report directory is created by default')
    for command in ['prepare','run','score']:
        p=sub.add_parser(command)
        p.add_argument('--task',required=True); p.add_argument('--subset',choices=['full'],default='full')
        p.add_argument('--limit',type=int)
        p.add_argument('--out',type=Path,required=True)
        if command in ['prepare','run']:
            p.add_argument('--mode',choices=['direct','cot'],default='direct')
            p.add_argument('--modality',choices=['full','text_only'],default='full')
            p.add_argument('--audio-variant',choices=['clean','noisy'],default='clean')
        if command=='run': p.add_argument('--config',type=Path,required=True); p.add_argument('--resume',action='store_true')
        if command=='score':
            p.add_argument('--responses',type=Path,required=True)
            p.add_argument('--allow-incomplete',action='store_true'); p.add_argument('--text-surrogate',action='store_true')
    args=parser.parse_args()
    try:
        if args.command=='list':
            for task in load_json(DATA/'manifest.json')['tasks']:
                print(f'{task["id"]:26} {task["count"]:5} test samples  {task["evaluation_status"]}')
        elif args.command=='validate':
            from .validation import validate
            return validate(args.write_checksums,args.strict_release,args.out)
        elif args.command=='prepare':
            _,_,_,requests=request_rows(args)
            if args.out.resolve().is_relative_to(DATA): raise ValueError('Requests must be exported outside datasets')
            write_jsonl(args.out,requests); print(f'Wrote {len(requests)} answer-free requests to {args.out}')
        elif args.command=='run': return run(args)
        elif args.command=='score':
            manifest,task,rows=select_rows(args.task,args.subset,args.limit)
            if args.out.resolve().is_relative_to(DATA): raise ValueError('Scores must be outside datasets')
            if args.out.resolve()==args.responses.resolve() or args.out.with_suffix('.details.jsonl').resolve()==args.responses.resolve():
                raise ValueError('Score output would overwrite its response input')
            run_path=args.responses.parent/'run.json'
            verified=False
            if run_path.is_file():
                record=load_json(run_path)
                for field,path in [('dataset_manifest_sha256',DATA/'manifest.json'),
                                   ('task_data_sha256',DATA/task['path']),
                                   ('protocol_sha256',ROOT/'evaluation/configs/protocol.json'),
                                   ('prompts_sha256',ROOT/'evaluation/configs/prompts.json')]:
                    if record.get(field)!=sha256(path): raise ValueError('Run artifacts belong to different data/settings: '+field)
                if record['task']!=args.task or record['subset']!=args.subset or record['selected_count']!=len(rows):
                    raise ValueError('Score selection differs from the recorded run')
                verified=True
            summary,details=score_rows(task,rows,read_jsonl(args.responses),args.allow_incomplete,args.text_surrogate)
            summary.update(subset=args.subset,limit=args.limit,dataset_manifest_sha256=sha256(DATA/'manifest.json'),
                           task_data_sha256=sha256(DATA/task['path']),run_provenance_verified=verified)
            write_json(args.out,summary); write_jsonl(args.out.with_suffix('.details.jsonl'),details)
            print(json.dumps(summary,ensure_ascii=False,indent=2))
    except (ValueError,KeyError,FileNotFoundError) as exc:
        parser.error(str(exc))
    return 0
