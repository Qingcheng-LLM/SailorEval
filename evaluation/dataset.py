from .io import DATA, load_json, read_jsonl


def select_rows(task_id,subset='full',limit=None):
    if subset!='full':
        raise ValueError('The clean dataset provides the full test set only; expert proposals were archived.')
    manifest=load_json(DATA/'manifest.json')
    task=next((t for t in manifest['tasks'] if t['id']==task_id),None)
    if task is None: raise ValueError('Unknown task: '+task_id)
    rows=read_jsonl(DATA/task['path'])
    if not rows: raise ValueError(f'{task_id} is blocked pending review; no samples may be scored as an official task')
    if limit is not None:
        if limit<=0: raise ValueError('--limit must be positive')
        rows=rows[:limit]
    return manifest,task,rows
