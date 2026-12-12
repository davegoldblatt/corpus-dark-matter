"""Conservative CDLI, OARE and archived itinerary crosswalk. No coordinates."""
import argparse
import unicodedata
from source import *


def key(s):
    s = unicodedata.normalize('NFKC',s).strip().casefold()
    s = re.sub(r'(?<!\d)0+(?=\d)','',s)
    s = re.sub(r'\s*[,\.]\s*',' ',s)
    s = re.sub(r'\s*/\s*','/',s)
    s = re.sub(r'^kt\s*(?=[a-z0-9]+/[kt]\b)','kt ',s)
    return ' '.join(s.split())


def keys(record):
    display = re.sub(r'^Cuneiform Tablet ', '', record['label']).split(' (')[0]
    return {key(display)} | {key(alias) for field in ('aliases','excavation_no','publication_catalog','inventory_position')
            for alias in parts(record[field])}


def cdli_keys(record):
    labels = [record['Excavation no.'],record['Primary publication'],record['Museum no.']]
    return {key(label) for label in labels if label.strip()}


# Only explicit bibliographic or excavation keys may support fallback. Preserve part suffixes.
SAFE = re.compile(r'(?:kt [a-z0-9]+/[kt] \d+[a-z]?|(?:akt|bin|cct|ick|tcl|kts|tmh|vs|oip|kbo|cusas|tpak|ctmma) \d+[a-z]? \d+[a-z]?|(?:ktk|kug|athe|kth|ttc|poat|ktp|bm|vat) \d+[a-z]?)')
ALT = {'AAA 1, 3':'AAA 1/3 3','ICK 1, 31b':'ICK 1 31b+c Tablet','CCT 3, 34b':'CCT 3 34b-35a','Zabel':'Dr. Kurt Zabel'}


def cross(root, sources):
    p,t,s,l,c = sources
    it = rows(root/'official/admissible_regions/Input/merged_itinerary.csv')
    labels = defaultdict(list)
    for r in it:
        labels[r['tablet']].append(r)
    si,ti=ids(s,'text_uuid'),ids(t,'oare_id')
    pub, loc, o2c, c2o, cloc, sloc = (defaultdict(set) for _ in range(6))
    for j,r in enumerate(p):
        uid=r['oare_id']
        pub[uid].add(j)
        for k in keys(r):
            loc[k].add(uid)
        for pid in parts(r['cdli_id']):
            if not re.fullmatch(r'P\d{6}',pid):
                raise ValueError(pid)
            o2c[uid].add(pid)
            c2o[pid].add(uid)
    for pid,r in c.items():
        for k in cdli_keys(r):
            cloc[k].add(pid)
    for r in s:
        sloc[key(r['display_name'].strip('()'))].add(r['text_uuid'])
    def resolve_uid(uid):
        scores={}
        for k in {k for j in pub[uid] for k in keys(p[j])}:
            if SAFE.fullmatch(k) and loc[k]=={uid} and len(cloc[k])==1:
                scores[k]=next(iter(cloc[k]))
        return scores
    def fields(uids,k):
        return joined(p[j][k].strip() for u in uids for j in pub[u])
    def cf(pids,k):
        return joined(c[pid][k].strip() for pid in pids if pid in c)
    rows_out = []
    byid=defaultdict(list)
    for label,records in sorted(labels.items()):
        k=key(label)
        uids=set(loc[k])
        source_key=k
        rule='full_label' if uids else 'unlinked'
        if not uids:
            m=re.fullmatch(r'akt (6|7|9|11) (\d+[a-z]?)',k)
            if m:
                arg=rf'akt {m[1]}[a-z] {m[2]}'
                choices=[f for f in loc if re.fullmatch(arg,f)]
                uids={u for f in choices for u in loc[f]}
                if uids:
                    source_key=joined(choices)
                    rule='AKT_subvolume_candidate'
        if not uids and label in ALT:
            source_key=key(ALT[label])
            uids=set(loc[source_key])
            if uids:
                rule='reference_variant_candidate'
        if not uids and sloc[k]:
            rule='sentence_label_candidate'
            uids=set(sloc[k])
        rawcdli=set(cloc[k])
        if not uids and len(rawcdli)==1 and SAFE.fullmatch(k):
            uidset = c2o[next(iter(rawcdli))]
            if len(uidset)==1:
                uids=set(uidset)
                rule='CDLI_key_candidate'
        if len(uids)>1:
            rule='multiple_candidates'
        ptr={pid for uid in uids for pid in o2c[uid]}
        cids=(ptr|rawcdli)&set(c)
        single=next(iter(uids)) if len(uids)==1 else None
        ambiguity=len(ptr)>1 or any(len(c2o[pid])>1 for pid in ptr) or any(len(pub[u])>1 for u in uids)
        if ptr and (rawcdli-ptr):
            rule='conflicting_ids'
        rec=dict(tablet=label,normalized=k,itinerary_ids=','.join(sorted({r['itinerary'] for r in records},key=int)),
                 target=int(any(r['city']=='Purushaddum' for r in records)),method=rule,
                 matched_key=source_key if uids else '',oare_id=joined(uids),aliases=fields(uids,'aliases'),
                 cdli_listed=joined(ptr),cdli_snapshot=joined(cids),snapshot_publication=cf(cids,'Primary publication'),
                 pub_year=cf(cids,'Publication date'),dates_referenced=cf(cids,'Dates referenced'),
                 findspot=cf(cids,'Provenience'),atf_source=cf(cids,'ATF source'),oatp_key=fields(uids,'oatp_key'),
                 many_to_one_warning=int(ambiguity),has_parallel=int(bool(uids&ti)),has_sentences=int(bool(uids&si)))
        rows_out.append(rec)
        if single:
            byid[single].append(rec)
    write_rows('itineraries.csv',rows_out)
    seq=defaultdict(list)
    for r in it:
        seq[(r['tablet'],r['itinerary'])].append(r['city'])
    repeats=defaultdict(list)
    for (label,i),path in seq.items():
        repeats[(key(label),tuple(path))].append(int(i))
    write_rows('repeated_sequences.csv',[dict(normalized_tablet=k,stops='>'.join(stops),itineraries=joined(map(str,sorted(group))))
         for (k,stops),group in sorted(repeats.items()) if len(group)>1])
    stats=dict(raw_labels=len(labels),normalized_labels=len({key(k) for k in labels}),itineraries=len(seq),
               stops=len(it),repeated_sequence_groups=sum(len(v)>1 for v in repeats.values()),
               repeated_sequence_excess=len(seq)-len(repeats),method=frequencies(r['method'] for r in rows_out),
               candidate_or_exact_unique_oare_ids=len(byid),more_than_one_label_per_oare={u:[r['tablet'] for r in rr] for u,rr in byid.items() if len(rr)>1})
    for target in [False,True]:
        selected=[r for r in rows_out if (not target or r['target'])]
        stats['target' if target else 'all']=dict(labels=len(selected),linked=sum(bool(r['oare_id']) for r in selected),
             exact=sum(r['method']=='full_label' for r in selected),parallel=sum(r['has_parallel'] for r in selected),
             sentence_file=sum(r['has_sentences'] for r in selected),dated=sum(bool(r['dates_referenced']) for r in selected),
             archived_cdli=sum(bool(r['cdli_snapshot']) for r in selected),
             methods=frequencies(r['method'] for r in selected))
    print(json.dumps(stats,ensure_ascii=False))
    save('itinerary_summary.json',stats)
    return pub,byid,loc,o2c,c2o,resolve_uid,seq,rows_out
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,default=DEFAULT)
    a=parser.parse_args()
    cross(a.work,load(a.work))
