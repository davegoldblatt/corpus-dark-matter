"""Offline paired totals and directed endpoint metrics. Standard library only."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from rules import predict, Places, CODE

FIELDS = 'method reference masked masked_pair masked_support unmasked unmasked_pair unmasked_support count'.split()
LABELS = set('ECRPN')


def outcome(reference, prediction):
    """Accept (class, origin, destination) and (class, origin, destination, literal_support)."""
    gold, a, b = reference
    label, x, y, supported = prediction
    if gold not in LABELS or label not in LABELS:
        raise ValueError('Unknown evidence class')
    for code, u, v in ((gold, a, b), (label, x, y)):
        if (code == 'N' and (u or v)) or (code != 'N' and (not u or not v or u == v)):
            raise ValueError('Invalid endpoint pair')
    pair = ('na' if 'N' in (gold, label) else 'exact' if (x,y)==(a,b)
            else 'reversed' if (x,y)==(b,a) else 'other')
    return label, pair, int(supported)


def collapse(rows):
    """Rows are (method, reference, masked decision, unmasked decision) for the same unit."""
    counts = Counter()
    for method, ref, masked, visible in rows:
        counts[method, ref[0], *outcome(ref, masked), *outcome(ref, visible)] += 1
    return [dict(zip(FIELDS, (*k,v))) for k,v in sorted(counts.items())]


def tally(rows):
    groups = defaultdict(Counter)
    for r in rows:
        n = int(r['count'])
        ref = r['reference']
        if n <= 0 or ref not in LABELS:
            raise ValueError('Invalid count or class')
        for mode in ('masked', 'unmasked'):
            label, pair = r[mode], r[mode+'_pair']
            support = int(r[mode+'_support'])
            if label not in LABELS or pair not in ('na','exact','reversed','other'):
                raise ValueError('Invalid decision')
            if (pair=='na') != ('N' in (ref,label)) or support not in (0,1) or (label=='N' and support):
                raise ValueError('Inconsistent endpoint or support fields')
            c = groups[r['method'],mode]
            c['n'] += n
            c['reference_'+ref] += n
            c['correct_classes'] += n * (label==ref)
            c['changed_classes'] += n * (r['masked'] != r['unmasked'])
            c['positive_calls'] += n * (label!='N')
            c['supported_calls'] += n * support
            c['explicit_actual'] += n * (ref=='E')
            c['explicit_predicted'] += n * (label=='E')
            c['explicit_tp'] += n * (label==ref=='E' and pair=='exact')
            c['explicit_reversals'] += n * (label==ref=='E' and pair=='reversed')
    def ratio(a,b):
        return a/b if b else None
    result = {}
    for (model,mode), c in sorted(groups.items()):
        tp, actual, called = c['explicit_tp'], c['explicit_actual'], c['explicit_predicted']
        result[model+'_'+mode] = dict(c, accuracy=ratio(c['correct_classes'],c['n']),
            precision=ratio(tp,called), recall=ratio(tp,actual), f1=ratio(2*tp,called+actual))
    return result


def baseline(places, text):
    masked, _ = places.mask(text)
    for source, dictionary in ((masked, None), (text, places)):
        call = predict(source, dictionary)
        span = source[call.start:call.end]
        ids = CODE.findall(span) if dictionary is None else [m.code for m in dictionary.locate(span)]
        supported = any(code == call.origin and call.destination in ids[i+1:]
                        for i, code in enumerate(ids))
        yield call.label, call.origin, call.destination, supported


def custom(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    places = Places(data['aliases'])
    return collapse(('rule', row['reference'], *baseline(places, row['text'])) for row in data['rows'])


def load():
    with Path(__file__).with_name('counts.csv').open(encoding='utf-8', newline='') as fp:
        return list(csv.DictReader(fp))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', type=Path, help='Local rule evaluation on a JSON file')
    args = parser.parse_args()
    print(json.dumps(tally(custom(args.local) if args.local else load()), indent=2))
