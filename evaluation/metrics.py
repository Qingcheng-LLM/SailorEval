"""Paper metric families with explicit, reproducible implementation defaults."""
from __future__ import annotations

import json
import math
import re
import unicodedata

from .io import ROOT, DATASET_VERSION, load_json


def text_normalize(value):
    return ' '.join(unicodedata.normalize('NFC',str(value or '')).split())


def parse_json_object(text):
    if isinstance(text,dict): return text
    value=str(text or '').strip()
    if value.startswith('```') and value.endswith('```'):
        value=re.sub(r'^```(?:json)?\s*|\s*```$','',value,flags=re.I)
    parsed=json.loads(value,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON number')))
    if not isinstance(parsed,dict): raise ValueError('Expected one JSON object')
    return parsed


def parse_choice(value):
    value=str(value or '').strip()
    if re.fullmatch(r'[A-D]',value,re.I): return value.upper()
    matches=re.findall(r'Final\s+Answer\s*:\s*([A-D])\b',value,re.I)
    if matches and len(set(x.upper() for x in matches))==1 and re.search(r'Final\s+Answer\s*:\s*[A-D][.\s]*$',value,re.I):
        return matches[-1].upper()
    raise ValueError('Missing or ambiguous Final Answer label')


def class_normalize(value):
    value=text_normalize(value).replace(':','/').casefold()
    return 'livestock carrier' if value=='livestock' else value


def coordinate(value):
    if isinstance(value,bool): raise ValueError('Boolean is not a coordinate')
    number=float(value)
    if not math.isfinite(number): raise ValueError('Nonfinite coordinate')
    return number


def geodesic_km(prediction,reference):
    from geographiclib.geodesic import Geodesic
    prediction=parse_json_object(prediction)
    lat,lon=coordinate(prediction['LAT']),coordinate(prediction['LON'])
    if not (-90<=lat<=90 and -180<=lon<=180): raise ValueError('Coordinate out of range')
    return Geodesic.WGS84.Inverse(float(reference['LAT']),float(reference['LON']),lat,lon)['s12']/1000


def corpus_bleu(hypotheses,references):
    from sacrebleu.metrics import BLEU
    metric=BLEU(tokenize='13a',lowercase=False,smooth_method='exp',effective_order=False)
    result=metric.corpus_score([text_normalize(h) for h in hypotheses],[[text_normalize(r) for r in references]])
    return result.score,str(metric.get_signature())


def score_rows(task,rows,responses,allow_incomplete=False,text_surrogate=False):
    ids={r['id'] for r in rows}
    if not rows: raise ValueError('Task has no test samples; inspect datasets/manifest.json')
    seen={}
    for response in responses:
        rid=response.get('id')
        if rid not in ids: raise ValueError(f'Unknown response ID: {rid}')
        if rid in seen: raise ValueError(f'Duplicate response ID: {rid}')
        seen[rid]=response
    missing=ids-set(seen)
    if missing and not allow_incomplete: raise ValueError(f'{len(missing)} missing responses; use --allow-incomplete for a marked diagnostic')
    details=[]; correct=0; fixed=0; distances=[]; hypotheses=[]; references=[]
    failures=0
    for row in rows:
        response=seen.get(row['id'],{})
        item=dict(id=row['id'],valid=True)
        value=response.get('response',response.get('text',''))
        try:
            if not response or response.get('error'): raise ValueError('missing_response' if not response else 'adapter_error')
            if task['kind']=='mcq':
                prediction=parse_choice(value)
                item.update(prediction=prediction,correct=prediction==row['answer'])
                correct+=item['correct']
            elif task['kind']=='classification':
                prediction=class_normalize(value)
                if prediction not in {class_normalize(v) for v in row['context']['categories']}:
                    raise ValueError('Unknown output category')
                item.update(prediction=prediction,correct=prediction==class_normalize(row['answer']))
                correct+=item['correct']
            elif task['kind']=='trajectory':
                distance=geodesic_km(value,row['answer'])
                distances.append(distance); item['distance_km']=distance
            elif task['id']=='message_generation':
                obj=parse_json_object(value)
                obj=obj.get('model_answer',obj)
                fields=obj.get('fixed_fields',{})
                if not isinstance(fields,dict) or not isinstance(obj.get('open_content'),str):
                    raise ValueError('Expected fixed_fields object and open_content string')
                score=sum(text_normalize(fields.get(k,''))==text_normalize(v) for k,v in row['answer']['fixed_fields'].items())/3
                fixed+=score
                hypotheses.append(obj.get('open_content','')); references.append(row['answer']['open_content'])
                item['fixed_field_em']=score
            elif task['id']=='radio_generation':
                if not text_surrogate:
                    audio=response.get('audio_path')
                    from pathlib import Path
                    if not audio or not (Path(audio) if Path(audio).is_absolute() else ROOT/audio).is_file(): raise ValueError('Generated audio file missing')
                    if not response.get('asr_model') or not response.get('asr_revision'): raise ValueError('ASR model/revision metadata missing')
                    value=response.get('transcript')
                    if not isinstance(value,str): raise ValueError('ASR transcript missing')
                hypotheses.append(str(value)); references.append(row['answer'])
            else: raise ValueError('Unsupported task metric')
        except (ValueError,KeyError,TypeError,OverflowError) as exc:
            item.update(valid=False,error=str(exc)); failures+=1
            if task['id']=='message_generation':
                hypotheses.append(''); references.append(row['answer']['open_content'])
            elif task['id']=='radio_generation':
                hypotheses.append(''); references.append(row['answer'])
        details.append(item)
    summary=dict(task=task['id'],dataset_version=DATASET_VERSION,total=len(rows),received=len(seen),
                 failed=failures,coverage=(len(rows)-failures)/len(rows),complete=failures==0,
                 paper_result_reproduction=False,reason='curated data/settings differ from the historical paper run')
    if task['kind'] in ['mcq','classification']:
        summary.update(metric='accuracy',accuracy=100*correct/len(rows),correct=correct)
    elif task['kind']=='trajectory':
        summary.update(metric='MGDE_km',mgde_km=sum(distances)/len(rows) if not failures else None,
                       diagnostic_mgde_valid_only_km=sum(distances)/len(distances) if distances else None)
    else:
        bleu,signature=corpus_bleu(hypotheses,references)
        summary.update(metric='EM_BLEU' if task['id']=='message_generation' else 'BLEU',bleu=bleu,bleu_signature=signature)
        if task['id']=='message_generation':
            summary['em']=100*fixed/len(rows)
            summary['score']=0.8*summary['em']+0.2*bleu
        if task['id']=='radio_generation':
            summary['evaluation_mode']='text_surrogate_not_paper_audio_metric' if text_surrogate else 'generated_audio_then_asr'
    return summary,details
