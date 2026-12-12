"""Attach B/P spelling *sets* to tablets without interpreting them as route origins."""
from source import *
import argparse


def spelling(root):
    p,t,s,l,c=load(root)
    names={r['form'] for r in l if r['type']=='GN' and r['lexeme']=='Purušḫattu'}
    forms=defaultdict(set)
    for r in p:
        forms[r['oare_id']].update(names & set(r['transliteration'].split()))
    index={r['tablet']: r for r in rows(OUT/'itineraries.csv')}
    seq=defaultdict(list)
    for r in rows(root/'official/admissible_regions/Input/merged_itinerary.csv'):
        seq[(r['tablet'],r['itinerary'])].append(r['city'])
    products=[]
    for (label,route),path in seq.items():
        if 'Purushaddum' not in path:continue
        i=index[label]
        single=i['oare_id'] and '|' not in i['oare_id']
        f=forms[i['oare_id']] if single else set()
        initials={w[0].upper() for w in f}
        kind='unlinked' if not single else 'mixed' if len(initials)>1 else next(iter(initials),'none')
        products.append(dict(tablet=label,normalized=i['normalized'],itinerary=route,stops='>'.join(path),
                         method=i['method'],oare_id=i['oare_id'],initial=kind,forms=joined(f)))
    write_rows('spelling_paths.csv',products)
    return products


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,default=DEFAULT)
    a=parser.parse_args()
    spelling(a.work)
