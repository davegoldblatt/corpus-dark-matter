"""Load fixed source snapshots and verify content hashes. Python 3.9+, standard library only."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[2] / 'work'
OUT = HERE / 'results'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_rows(name, data):
    OUT.mkdir(exist_ok=True)
    data = list(data)
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        if data:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')


def load(root):
    for file,info in json.loads((HERE/'sources.json').read_text()).items():
        if digest(root/file) != info['sha256']:
            raise ValueError('Source checksum mismatch: '+file)
    dp = root / 'public/deep_past'
    published = rows(dp/'published_texts.csv')
    train = rows(dp/'train.csv')
    sent = rows(dp/'Sentences_Oare_FirstWord_LinNum.csv')
    names = rows(dp/'OA_Lexicon_eBL.csv')
    raw = (root/'public/cdli/oad.txt').read_text(encoding='utf-8')
    cdli = {}
    for record in re.split(r'(?m)^Primary publication: *',raw)[1:]:
        head,sep,trans = record.partition('Transliteration:\n')
        row = dict(re.findall(r'(?m)^([^\n:]+): *(.*)$','Primary publication: '+head))
        key = row['CDLI no.'].strip()
        if key in cdli or not re.fullmatch(r'P\d{6}',key):
            raise ValueError('Invalid or repeated CDLI record key')
        row['numbered_line'] = bool(re.search(r"(?m)^\d+['\u2032]*\.\s+\S",trans))
        row['english_marker'] = '#tr.en:' in trans
        cdli[key] = row
    return published,train,sent,names,cdli


def parts(s):
    return [x.strip() for x in s.split('|') if x.strip()]


def ids(rows, field):
    return {r[field].strip() for r in rows if r[field].strip()}


def joined(values):
    return '|'.join(sorted(set(values)-{''}))


def frequencies(values):
    return dict(Counter(values).most_common())
