"""English-language checks for public data, code, configuration and documentation."""
import json
import re
from .io import ROOT,DATA

HAN=re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]')


def contains_han(value):
    return bool(HAN.search(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)))


def english_release_errors():
    errors=[]
    files=[ROOT/'README.md']
    for base in [DATA,ROOT/'evaluation']:
        files.extend(p for p in base.rglob('*') if p.is_file() and p.suffix.lower() in ['.py','.md','.json','.jsonl','.csv','.txt','.sha256']
                     and not p.name.endswith('.local.json'))
    for path in files:
        relative=path.relative_to(ROOT).as_posix()
        if contains_han(relative):errors.append('Chinese characters in public filename: '+relative)
        text=path.read_text(encoding='utf-8-sig')
        if contains_han(text):errors.append('Chinese characters in public text: '+relative)
        # JSON escapes must not hide Chinese characters from a plain-text scan.
        if path.suffix=='.json':
            if contains_han(json.loads(text)):errors.append('Chinese characters in decoded JSON: '+relative)
        elif path.suffix=='.jsonl':
            for number,line in enumerate(text.splitlines(),1):
                if line.strip() and contains_han(json.loads(line)):
                    errors.append('Chinese characters in decoded JSONL: '+relative+':'+str(number))
    return errors
