"""Check the case file against the published rows. Python 3.10+, standard library."""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(stem):
    with (ROOT / 'results' / (stem + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def require(condition, label):
    if not condition:
        raise ValueError('Check failed for ' + label)


def same(a, b, label):
    require(isclose(a, b, abs_tol=0.00001, rel_tol=0), label)


def verify():
    ref = json.loads((ROOT / 'aggregate.json').read_text(encoding='utf-8'))
    towns = read('hidden-towns')
    require(len(towns) == len({t['name'] for t in towns}) == 15, '15 distinct towns')

    def col(key):
        return [float(t[key]) for t in towns]

    for key, model in [('single', 'archived_single'), ('joint', 'archived_joint'),
                       ('refit', 'strict'), ('weighted', 'weighted'),
                       ('centroid', 'centroid'), ('inverse', 'inverse')]:
        v = median(col(key + '_km'))
        same(v, ref[model]['median_km'], model)
        print(f'{model:18s} {v:6.2f} km median error')

    wins = sum(r < w for r, w in zip(col('refit_km'), col('weighted_km')))
    require(wins == ref['strict_vs_weighted']['count_better'], 'refit vs weighted')

    for method in ('conditional', 'joint_grid'):
        c = ref['conditional_A_to_B'] if method == 'conditional' else ref[method]
        a, b = (col(method + '_' + arm + '_error_km') for arm in 'AB')
        gains = [x-y for x, y in zip(a, b)]
        wins = sum(g > 0 for g in gains)
        ties = gains.count(0)
        same(median(gains), c['median_paired_gain_km'], method + ' paired gain')
        require((wins, ties) == (c.get('wins', c.get('B_wins')), c['ties']), method)
        hits, areas = [], []
        for arm, errors, side in [('A', a, 'before'), ('B', b, 'after')]:
            hits.append(sum(int(x) for x in col(method+'_'+arm+'_covered')))
            areas.append(median(col(method+'_'+arm+'_area_km2')))
            if method == 'conditional':
                expected = [c['median_'+side+'_km'], c['coverage_'+side], c['area_'+side]]
            else:
                expected = [c[arm][k] for k in ('median_km', 'covered', 'median_area_km2')]
            for x, y in zip((median(errors), hits[-1], areas[-1]), expected):
                same(x, y, method+' '+arm)
        passed = (median(gains) >= 10 and wins >= 12 and hits[1] >= max(hits[0], 12)
                  and areas[1] <= areas[0])
        require(not passed, method + ' decision')
        print(f'{method:18s} {median(gains):6.2f} km median paired gain, {wins} wins, '
              f'{ties} ties, coverage {hits[0]}/15 to {hits[1]}/15. Thresholds unmet.')

    scenarios = read('counting')
    for row in scenarios:
        weights = [float(row[k]) for k in ('west', 'central', 'east')]
        require(all(0 <= w <= 1 for w in weights), 'weight range')
        same(sum(weights), 1, row['experiment'])
    west = {r['experiment']: float(r['west']) for r in scenarios}
    require(len(west) == len(scenarios) == 10, 'ten counting variants')
    for k, pct in [('official', 98.15), ('december', 7.61), ('rebuilt', 72.06),
                   ('no_194', 61.74), ('fork_and_no_194_pooled', 16.13)]:
        same(round(100 * west[k], 2), pct, k)
    case = ref['case_file']
    for k, w in west.items():
        same(w, case['counting_west_weight'][k], k)
    same(case['dispatch_land_fraction']['E_both'], 0.924412, 'both dispatch branches')
    same(case['conditional_west_weight']['primary'], west['official'], 'western score')
    same(case['conditional_west_weight']['drop_Salatuwar'], 0.026518, 'omit Salatuwar')
    same(case['conditional_west_weight']['drop_Ulama'], 0.821294, 'omit Ulama')
    for n, result in [(7, ['central']), (13, ['central', 'west']),
                      (23, ['west']), (45, [])]:
        require(all(s == result for _, _, s in compare(n, 8)), 'travel example '+str(n))
    print('Counting variants and all four hypothetical journeys verified.')


def compare(n, d):
    """Compare moving days for Kanes to P against Kanes to Hattus."""
    if not (isfinite(n) and isfinite(d) and n >= 1 and d > 1):
        raise ValueError('Use target days >= 1 and control days > 1.')
    lo, hi = (n-1)/(d+1), (n+1)/(d-1)
    rows = read('travel-ratios')
    for radius, factor in [(50, 1.2), (75, 1.5)]:
        test = [r for r in rows if r['leg'] == 'Kanes-P' and r['control'] == 'Kanes-Hattus'
                and int(r['radius_km']) == radius and float(r['relative_factor']) == factor]
        require(sorted(r['zone'] for r in test) == ['central', 'west'], 'two windows')
        yield radius, factor, sorted(r['zone'] for r in test
                                     if lo <= float(r['max_ratio']) and hi >= float(r['min_ratio']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days', nargs=2, type=float, metavar=('TARGET', 'CONTROL'))
    opt = parser.parse_args()
    verify()
    if opt.days:
        for radius, factor, survivors in compare(*opt.days):
            print(f'{radius} km, pace factor {factor:g}. Compatible windows: '
                  + (', '.join(survivors) or 'neither'))
        print('Interval overlap alone cannot establish comparability or identify a site.')
