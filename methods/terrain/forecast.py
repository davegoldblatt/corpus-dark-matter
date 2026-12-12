"""Prospective travel test. No trade data, target fitting or coordinate exports."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .model import SCALE
from .run import ROOT, RESULT, TARGET, Surface, save

ANCHORS = ('Kanes', 'Hattus')
VARIANTS = ('primary', 'archive', 'no_rivers')
RADII = (30, 50, 75)
FACTORS = (1., 1.2, 1.5)
TESTS = ((50, 1.2), (75, 1.5))


def directed_hours(s):
    """Match outward journeys at their origin and return journeys at destination."""
    for i, a in enumerate(ANCHORS):
        j = 1-i
        b = ANCHORS[j]
        yield a+'-P', a+'-'+b, s.inc[i]/5, s.inc[i,s.snap[j]]/5
        yield 'P-'+a, b+'-'+a, s.out[i]/5, s.out[i,s.snap[j]]/5


def effort_rows(s, regions):
    for zone, center in regions.items():
        distance = np.linalg.norm((s.cells-center)*SCALE, axis=1)
        for radius in RADII:
            land = distance <= radius
            if not land.any():
                raise ValueError('Empty region')
            for leg, control, hours, ref in directed_hours(s):
                lo, hi = hours[land].min(), hours[land].max()
                if not (0 < lo <= hi and ref > 0):
                    raise ValueError('Anchor overlaps hypothesis or missing route')
                yield dict(terrain=s.variant, zone=zone, radius_km=radius, leg=leg,
                           control=control, cells=land.sum(), control_h=ref,
                           min_h=lo, max_h=hi, min_ratio=lo/ref, max_ratio=hi/ref)


def envelopes(rows):
    fields = ['zone', 'radius_km', 'leg', 'control']
    for keys, part in pd.DataFrame(rows).groupby(fields):
        assert sorted(part.terrain) == sorted(VARIANTS)
        for f in FACTORS:
            # Each ratio uses its own graph's control before pooling extremes.
            yield dict(zip(fields, keys), relative_factor=f,
                       min_ratio=part.min_ratio.min()/f, max_ratio=part.max_ratio.max()*f)


def observed(n, d):
    """Outer bounds when either count can be wrong by one travel unit."""
    if n < 1 or d <= 1:
        raise ValueError('Need usable target and control counts')
    return (n-1)/(d+1), (n+1)/(d-1)


def decision(interval, predictions):
    lo, hi = interval
    accepted = sorted(row['zone'] for row in predictions
                      if lo <= row['max_ratio'] and hi >= row['min_ratio'])
    return '+'.join(accepted) or 'neither'


def assess(ranges, leg, n, d):
    interval = observed(n, d)
    for r, f in TESTS:
        preds = [row for row in ranges if row['leg']==leg
                 and row['radius_km']==r and row['relative_factor']==f]
        if len(preds)!=2:
            raise ValueError('Missing paired hypotheses')
        yield dict(leg=leg, control=preds[0]['control'], radius_km=r,
                   relative_factor=f, observed_lo=interval[0], observed_hi=interval[1],
                   compatible=decision(interval, preds))


def examples(ranges):
    for n in (7, 13, 23, 45):
        for row in assess(ranges, 'Kanes-P', n, 8):
            yield dict(hypothetical_target_days=n, hypothetical_control_days=8, **row)


def controls(rows):
    """Precheck pace conversion by predicting one known direction from its reverse."""
    pairs = pd.DataFrame(rows).pivot_table(index='terrain', columns='control',
                                           values='control_h', aggfunc='first')
    ratio = pairs['Kanes-Hattus']/pairs['Hattus-Kanes']
    for f in FACTORS:
        yield dict(leg='Kanes-Hattus', control='Hattus-Kanes', relative_factor=f,
                   min_ratio=ratio.min()/f, max_ratio=ratio.max()*f)


def compute(archive):
    a = pd.read_csv(ROOT.parent/'baseline/inputs/anchors.csv').set_index('name')
    xy = a.loc[list(ANCHORS), ['lon','lat']].to_numpy()
    loc = pd.read_csv(archive/'raw/ancient/coordinates_forlanini_vs_barjamovic.csv')
    proposal = loc.set_index('anccity').loc[TARGET]
    regions = {zone:proposal[['long_x_'+k, 'lat_y_'+k]].to_numpy()
               for zone,k in [('west','bar'), ('central','for')]}
    rows = []
    mask = None
    for v in VARIANTS:
        s = Surface(archive/'roadknots/Input', v, ANCHORS, xy,
                    refmask=mask if v=='no_rivers' else None)
        if v=='primary':
            mask = s.mask
        rows.extend(effort_rows(s, regions))
    ranges = list(envelopes(rows))
    return rows, ranges, list(examples(ranges))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--leg', default='Kanes-P',
                        choices=('Kanes-P','P-Kanes','Hattus-P','P-Hattus'))
    parser.add_argument('--counts', type=int, nargs=2, metavar=('TARGET','CONTROL'),
                        help='Display conditional compatibility for travel-day counts')
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    effort, ranges, cases = compute(args.archive)
    save(effort, 'future_effort.csv')
    save(ranges, 'future_ratios.csv')
    save(cases, 'future_examples.csv')
    save(list(controls(effort)), 'future_controls.csv')
    if args.counts:
        print(pd.DataFrame(assess(ranges, args.leg, *args.counts)).to_string(index=False))
