"""Build requests from a strict input whitelist: never forward references/provenance."""
import json
from .io import ROOT, load_json


def build_request(row, mode='direct', modality='full', audio_variant='clean'):
    prompts=load_json(ROOT/'evaluation/configs/prompts.json')
    protocol=load_json(ROOT/'evaluation/configs/protocol.json')
    task=row['task']
    if mode=='cot' and task not in protocol['cot_tasks']:
        raise ValueError(f'CoT paper comparison is defined only for {protocol["cot_tasks"]}')
    if modality=='text_only' and task not in protocol['modality_ablation_tasks']:
        raise ValueError('Text-only ablation is defined only for RCU/SI/ENCU')
    parts=[prompts['instructions'][task]]
    if row.get('context'):
        parts.append('Input information:\n'+json.dumps(row['context'],ensure_ascii=False,indent=2))
    parts.append('Question:\n'+row['question'])
    if 'options' in row:
        parts.append('Choices:\n'+'\n'.join(f'{k}. {row["options"][k]}' for k in 'ABCD'))
        parts.append(prompts['cot'] if mode=='cot' else 'Output only Final Answer: {option}, where {option} is A, B, C, or D.')
    elif task=='route_prediction':
        parts.append('Output one JSON object with numeric LAT and LON fields. Do not output additional coordinates.')
    elif task=='message_generation':
        if 'dispatch' in row.get('context', {}):
            parts.append('For dispatch briefs, join the station and subject letters with the two-digit sequence number. Insert the supplied entries into the heading format and uppercase the result. Use the dispatch issue time for the header.')
        parts.append('Output JSON only: {"model_answer":{"fixed_fields":{"message_id":"...","datetime":"...","category_line":"..."},"open_content":"..."}}. Use the NAVTEX timestamp format DDHHMM UTC MON YY.')
    elif task=='ship_identification':
        parts.append('Output exactly one category name from the supplied list.')
    media={}
    if modality=='full':
        if row.get('media',{}).get('image'): media['image']=row['media']['image']
        audio_key='audio_noisy' if audio_variant=='noisy' else 'audio'
        if row.get('media',{}).get(audio_key): media['audio']=row['media'][audio_key]
    output='audio' if task=='radio_generation' else 'text'
    return dict(id=row['id'],task=task,prompt='\n\n'.join(parts),media=media,
                output_modality=output,mode=mode,input_modality=modality,audio_variant=audio_variant)
