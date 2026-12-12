"""Offline geography experiments. All intermediate products are temporary."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CACHE_SHA = '71a2130ec229f4e0068507dfc7a55871fc7a49e635c9012aa849bb5e0fd5a788'
LATER_SHA = 'e9047628bd98c8cbd3679a1ddcdf00d58a05dd14fdef21da85ffa39b322c4172'


def check_cache(d):
    h = hashlib.sha256()
    paths = sorted((p for p in d.rglob('*') if p.is_file()), key=lambda p:p.as_posix())
    for p in paths:
        h.update(p.relative_to(d).as_posix().encode() + b'\0' + hashlib.sha256(p.read_bytes()).digest())
    if len(paths) != 790 or h.hexdigest() != CACHE_SHA:
        raise ValueError('Archive selection mismatch. Supply the original Harvard V1 ZIP.')


def later_inputs(path, d, folder):
    """Extract three literals. Do not import or execute the secondary source."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != LATER_SHA:
        raise ValueError('Later data source digest mismatch')
    values = {}
    for node in ast.parse(data.decode().replace('np.nan','None')).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            name = node.targets[0].id
            if name in {'ANCIENT_MATRIX_DATA','ANCIENT_CITY_NAMES','ANCIENT_CITIES'}:
                arg = node.value.args[0] if name=='ANCIENT_MATRIX_DATA' else node.value
                values[name] = ast.literal_eval(arg)
    names = values['ANCIENT_CITY_NAMES']
    loc = values['ANCIENT_CITIES']
    with (folder/'december_input.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['origin','coord_index','lon','lat']+names)
        for name, row in zip(names,values['ANCIENT_MATRIX_DATA'],strict=True):
            j=loc['name'].index(name)
            out.writerow([name,j,loc['long_x'][j],loc['lat_y'][j]]+row)
    raw = d/'raw/ancient'
    labels = [r[0] for r in csv.reader((raw/'city_name.csv').read_text().splitlines())]
    with (folder/'december_exclusions.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['origin','destination','count'])
        for r in csv.DictReader((raw/'anccities_trade_iticount_for_inverse_gravity.csv').read_text().splitlines()):
            a,b = (labels[int(r['anccityid'+i])-1] for i in '12')
            if int(r['iticount']) and (a not in names or b not in names):
                out.writerow([a,b,r['iticount']])


def collect(project):
    """Only aggregate whitelist fields can leave the temporary area."""
    def load(name):
        return json.loads((project/name).read_text())
    def select(row, keys):
        return {k:row[k] for k in keys.split()}
    def rows(name):
        with (project/name).open(newline='') as f:
            return list(csv.DictReader(f))
    def num(row):
        return {k:round(v,6) if isinstance(v,float) else v for k,v in row.items()}
    archive = load('baseline/results/archive.json')
    report = {'incoming_filter_counts':[405,391,380], 'held_out':15}
    report['first_stage'] = num(select(archive['step1'],'zeta_fit n_step1 n_step2 archive_se profiled_hc0_se'))
    report['main'] = num(select(archive['step2'],'loss archived_loss archive_starts'))
    for k in ('single','joint'):
        report['archived_'+k] = num(select(archive[k],'median_km mean_km central_mean_km n_covered definite_covariances median_area_km2 negative_effect_folds'))
    import statistics
    for method in ('centroid','weighted','inverse'):
        values = [float(r[method+'_km']) for r in rows('analysis/neighbors.csv')]
        report[method] = num(dict(median_km=statistics.median(values),mean_km=statistics.mean(values)))
    report['calibration'] = num(select(load('joint/calibration.json'),'outer_folds hits median_area_km2'))
    report['lineage'] = select(load('analysis/lineage.json'),'stops itineraries raw_labels label_keys route_keys raw_total rebuilt_total directed_overlap unordered_overlap')
    if (project/'analysis/december_checks.json').exists():
        later = load('analysis/december_checks.json')
        report['later_network'] = dict(total=later['Bumen_Sen']['total'],changed=later['directed']['cells_changed'],bilateral_changed=later['bilateral_totals_changed'])
    if (project/'baseline/results/refit.json').exists():
        report['strict'] = num(select(load('baseline/results/refit.json'),'n median_km mean_km n_covered median_area_km2 rank_deficient numerical_warning'))
        report['strict_vs_weighted'] = num(select(load('baseline/results/paired.json')['refit'],'median_gain_km count_better count_worse'))
        report['historical_joint_search'] = num(select(load('baseline/results/restarts.json'),'median_km within_1km_error within_1e_4_loss'))
        report['historical_single_search'] = num(select(load('baseline/results/singlefit.json')['signed'],'median_km within_1km_error within_1e_4_loss'))
        report['independent_full_search'] = num(select(load('baseline/results/full_fit.json'),'loss starts max_difference_km'))
    if (project/'terrain/results/comparisons.csv').exists():
        # These are diagnostics over broad regions. No point predictions.
        regions = {(r['experiment'], r['model']):r for r in rows('terrain/results/regions.csv')}
        report['case_file'] = {
            'dispatch_land_fraction': num({
                k:float(regions['primary', k]['compatible_fraction'])
                for k in ('E_sal', 'E_ul', 'E_both')
            }),
            'conditional_west_weight': num({
                k:float(regions[k, 'B']['west'])
                for k in ('primary', 'drop_Salatuwar', 'drop_Ulama')
            }),
            'joint_central_weight': num({
                r['case']:float(r['central']) for r in rows('joint/case_bands.csv')
                if r['arm'] == 'B'
            }),
            'counting_west_weight': num({
                r['experiment']:float(r['west']) for r in rows('analysis/lineage_sensitivity.csv')
            })
        }
        for r in rows('terrain/results/comparisons.csv'):
            if r['experiment'] != 'primary': continue
            name='conditional_'+r['before']+'_to_'+r['after']
            report[name]=num({k:float(r[k]) for k in ('wins','ties','median_paired_gain_km','median_before_km','median_after_km','coverage_before','coverage_after','area_before','area_after')})
        for sub,name in [('', 'joint_grid'),('stability/', 'joint_grid_stress')]:
            r=load('joint/'+sub+'summary.json')
            report[name]=num(select(r,'median_paired_gain_km B_wins ties passes_gate n_cells'))
            for arm in ('A','B'):
                report[name][arm]=num(select(r[arm],'median_km mean_km covered median_area_km2 alpha_warnings converged_starts'))
        if (project/'terrain/results/spelling_network_folds.csv').exists():
            f=rows('terrain/results/spelling_network_folds.csv')
            for arm in ('A','B'):
                vals=[float(r['error_km']) for r in f if r['model']==arm and r['error_km']]
                assert len(vals)==15
                report['document_network_'+arm]={'median_km':round(statistics.median(vals),6)}
    return report


def execute(args, tmp):
    project = tmp/'methods'
    shutil.copytree(ROOT/'methods',project,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','private'))
    def run(*command):
        print('Running',command[0] if command[0]!='-m' else command[1],flush=True)
        subprocess.run([sys.executable,'-B',*command],cwd=project,check=True,
                       stdout=None if 'pytest' in command else subprocess.DEVNULL)
    run('-m','pytest','-q','-p','no:cacheprovider','baseline/test_gravity.py','joint/test_scan.py',
        'terrain/test_forecast.py','terrain/test_model.py','-k',
        'not result_invariants and not controls_and_regional_mixture and not forward_ranges')
    if args.mode=='verify':
        ref=json.loads((ROOT/'aggregate.json').read_text())
        assert ref['held_out']==15 and ref['strict']['n']==15
        assert ref['incoming_filter_counts'][-1]==380
        assert not ref['joint_grid']['passes_gate'] and not ref['joint_grid_stress']['passes_gate']
        return None
    d=tmp/'official'
    if args.archive.is_file():
        run('analysis/inventory.py',args.archive,d)
    else:
        d.symlink_to(args.archive,target_is_directory=True)
    check_cache(d)
    for name in ('prepare','replay','conditioning','uncertainty'):
        run('baseline/'+name+'.py',d)
    run('analysis/neighbors.py')
    run('-m','joint.calibration')
    if args.later:
        later_inputs(args.later,d,project/'analysis')
        run('analysis/compare_december.py','--source',args.later,'--official',d)
    if args.corpus:
        (tmp/'public').symlink_to(args.corpus,target_is_directory=True)
        for name in ('crosswalk','spelling'):
            run('corpus/identity/'+name+'.py','--work',tmp)
    if args.mode=='audit':
        run('-c','from analysis.lineage import audit; import sys,pathlib; audit(pathlib.Path(sys.argv[1]))',d)
        return collect(project)
    run('-m','analysis.lineage',d)
    run('-m','analysis.anchor_change',d)
    for name in ('run','rivals','forecast'):
        run('-m','terrain.'+name,'--archive',d)
    if args.corpus: run('-m','terrain.spelling','--archive',d)
    run('-m','pytest','-q','-p','no:cacheprovider','terrain','-k',
        'not controls_and_regional_mixture' if not args.corpus else 'test')
    run('-m','joint.run',d)
    run('-m','joint.run',d,'--stress')
    run('-m','joint.check_outputs')
    if args.mode=='all':
        run('baseline/fullfit.py',d)
        for name in ('replicate','historical','restarts'):
            run('baseline/'+name+'.py','--workers',str(args.workers))
        run('baseline/singlefit.py',d,'--workers',str(args.workers))
        run('baseline/paired.py')
        run('-m','pytest','-q','-p','no:cacheprovider','baseline')
    return collect(project)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',nargs='?',choices=['verify','audit','models','all'],default='verify')
    for name in ['archive','later','corpus','output']:
        p.add_argument('--'+name,type=lambda x:Path(x).expanduser().resolve())
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    if args.mode!='verify' and not args.archive: p.error('Provide --archive ZIP')
    if args.workers<1: p.error('Choose a positive worker count')
    if not __debug__ or sys.version_info[:2]!=(3,12): p.error('Use Python 3.12 without -O')
    for k in ('PYTHONPATH','PYTHONOPTIMIZE'): os.environ.pop(k,None)
    for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTEST_DISABLE_PLUGIN_AUTOLOAD'):
        os.environ[k]='1'
    with tempfile.TemporaryDirectory(prefix='gravity-') as tmp:
        report=execute(args,Path(tmp))
    if report is not None:
        result=json.dumps(report,indent=2,allow_nan=False)+'\n'
        if args.output:
            with args.output.open('x') as f: f.write(result)
        else: print(result)
