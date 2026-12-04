"""Frozen 2019-development fits evaluated on the prespecified 2023 archive.

Reads original preparation and model sources without changing either experiment.
No model/threshold selection uses 2023. Also audits reproduction of the historical
2019 final period after refitting. Reference dependence is retained and disclosed.
"""
from pathlib import Path
import os, sys, json, hashlib, types, gc, time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OCC = ROOT.parent / 'OCC_Esemble_Anomaly_Detection'
SUP = ROOT.parent / 'Imbalanced_S4_Classification'
sys.path.insert(0, str(SUP))
import imbalance_pipeline as sc


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()


def prepare(path, *, extra_columns=()):
    """Execute original loading/cleaning and feature/reference code verbatim.

    Stop before original partition/global-imputation code: partitioning is supplied
    separately for 2019 and the entire 2023 archive is external evaluation. This
    retains the same numerical preparation, not a reimplementation of its filters.
    Extra columns can be retained for an ablation without changing row filters.
    """
    notebook=json.loads((OCC/'scintillation_anomaly_detection.ipynb').read_text())
    files=types.ModuleType('google.colab.files'); files.upload=lambda:{path.name:path.read_bytes()}
    colab=types.ModuleType('google.colab');colab.files=files
    try: import google
    except ImportError:
        google=types.ModuleType('google');google.__path__=[];sys.modules['google']=google
    google.colab=colab;sys.modules['google.colab']=colab;sys.modules['google.colab.files']=files
    ns={'display':lambda *a,**k:None,'__name__':'preparation'}
    for cell in [2,5]:exec(compile(''.join(notebook['cells'][cell]['source']),f'original-cell-{cell}','exec'),ns)
    source=''.join(notebook['cells'][8]['source'])
    marker='# 6. CHRONOLOGICAL DATA SPLIT'
    assert marker in source
    exec(compile(source[:source.index(marker)],'original-cell-8-before-partition','exec'),ns)
    columns = list(dict.fromkeys(
        sc.FEATURES + ["_DATE", "Second", "PRN", "LABEL", *extra_columns]
    ))
    frame=ns['df_clean'][columns].sort_values(['_DATE','Second','PRN'],kind='stable').copy()
    assert list(ns['FEATURES'])==sc.FEATURES
    summary={'raw_rows':len(ns['df']),'cleaned_rows':len(frame),'positives':int(frame.LABEL.sum()),
             'observed_dates':frame._DATE.nunique(),'start':str(frame._DATE.min()),'end':str(frame._DATE.max()),
             'sha256':sha(path)}
    del ns;gc.collect()
    return frame,summary


def main():
    started=time.monotonic()
    out=ROOT/'runs/external-2023-01'
    if out.exists():raise FileExistsError('Choose a new run folder; do not overwrite a validation.')
    out.mkdir(parents=True)
    for sub in ['tables','scores','audit','source']:(out/sub).mkdir()
    plan=json.loads((ROOT/'external_validation_plan.json').read_text())
    assert sha(ROOT/'data/2023.zip')==plan['sha256']
    import shutil
    for p in [Path(__file__),ROOT/'requirements.txt',ROOT/'external_validation_plan.json',
              OCC/'results/2019/study_iii_modelling_source.py',SUP/'imbalance_pipeline.py']:
        shutil.copyfile(p,out/'source'/p.name)
    # Public and executed ZIP packaging differs, but every usable CSV was audited
    # byte-for-byte. Accept only these two known packages, then independently
    # check the prepared development/final identities against the frozen run.
    archive19=ROOT/'data/2019.zip'
    if not archive19.exists():archive19=OCC/'data/2019.zip'
    assert sha(archive19) in {
        '4f94f7dc1c130e78813324dec3433649ca432820130c68e46bc122f63c6e6d01',
        'e7b2e4882ac7c856d438b4e2210993c1a643af52abb6f59ca19c79afe175504e',
    }, 'Unknown 2019 archive: audit its provenance before fitting'
    old,stats19=prepare(archive19)
    dates=np.sort(old._DATE.unique());cut=int(len(dates)*.70)+int(len(dates)*.15)
    dev=old.loc[old._DATE.isin(dates[:cut])].copy()
    hist=old.loc[old._DATE.isin(dates[cut:])].copy()
    frozen_sc=json.loads((SUP/'results/2019/frozen_selection.json').read_text())
    assert sc.row_hash(dev)==frozen_sc['development_identity_sha256']
    assert sc.row_hash(hist)==frozen_sc['final_identity_sha256']
    assert len(dev)==1511218 and int(dev.LABEL.sum())==465
    external,stats23=prepare(ROOT/'data/2023.zip')
    assert external._DATE.min()>old._DATE.max()
    stats23['more_positive_observations_than_2019']=stats23['positives']>stats19['positives']
    stats={'2019':stats19,'2023':stats23,'training_rows':len(dev),'training_positives':int(dev.LABEL.sum()),
           'independent_physical_labels':False,'selection':'frozen 2019; no 2023 tuning'}
    sc.write_json(out/'population.json',stats);print('POPULATION',json.dumps(stats),flush=True)
    external['Source_Row_Index']=external.index
    offset=int(old.index.max())+1
    external.index=external.index+offset
    query=pd.concat([hist,external],axis=0)
    assert query.index.is_unique
    del old;gc.collect()
    os.environ['Q4_PAPER_OUTPUT']=str(out/'occ_fit')
    ns={'FEATURES':sc.FEATURES,'S4_THRESHOLD':.20,'df_clean':dev,'display':lambda *a,**k:None}
    source=OCC/'results/2019/study_iii_modelling_source.py'
    # The archival module ends with the notebook's run call. Execute definitions
    # only; the external evaluation below supplies frozen choices explicitly.
    code=source.read_text()
    call='paper_results = run_paper_workflow()'
    assert call in code
    exec(compile(code[:code.rindex(call)],str(source),'exec'),ns)
    frozen_occ=json.loads((OCC/'results/2019/frozen_selection.json').read_text())
    classpath=ns['ensure_j48']()
    raw=ns['fit_score_stage'](dev,query,'final',ns['SEED']+6000,classpath,
                              requested=set(frozen_occ['source_map'].values()))
    selected=pd.DataFrame({alias:raw[name] for alias,name in frozen_occ['source_map'].items()},index=query.index)
    occ_scores=ns['combine_scores'](selected,frozen_occ['ensembles'])
    rows23=[];rows19=[]
    for name in occ_scores:
        values=occ_scores[name].to_numpy()
        family=frozen_occ['ensembles'].get(name,{}).get('family','Single OCC')
        for label,frame,mask,destination in [('2023',external,query.index.isin(external.index),rows23),
                                             ('2019',hist,query.index.isin(hist.index),rows19)]:
            y=frame.LABEL.to_numpy();s=values[mask];ranking=ns['rank_metrics'](y,s)
            for rule,setting in frozen_occ['thresholds'][name].items():
                m=ns['metrics_at'](y,s,setting['threshold'],setting['operator'],ranking)
                m['False_Alarms_Per_Observed_Day']=m['FP']/frame._DATE.nunique()
                destination.append({'Year':label,'Regime':'OCC normal-only','Model':name,'Family':family,
                                    'Threshold_Method':rule,**setting,**m})
    np.savez_compressed(out/'scores/occ_2023_scores.npz',row_index=external.index.to_numpy(),
                        columns=occ_scores.columns.to_numpy(dtype=str),scores=occ_scores.loc[external.index].to_numpy())
    primary=occ_scores.loc[external.index,'HET_TOP_10'].to_numpy()
    settings=frozen_occ['thresholds']['HET_TOP_10']['CV_FPR_0.1pct']
    records=sc.export_predictions(external,primary,settings['threshold'],out/'scores/OCC_HET_TOP_10_primary.csv.gz')
    records['Source_Row_Index']=external['Source_Row_Index']
    records.to_csv(out/'scores/OCC_HET_TOP_10_primary.csv.gz',compression='gzip')
    sc.group_counts(records,'_DATE').to_csv(out/'tables/OCC_HET_TOP_10_primary_daily.csv')
    del raw,selected,occ_scores,ns;gc.collect()
    supervised_scores={};audits=[]
    for spec in frozen_sc['selected']:
        config=sc.Config(**frozen_sc['config'])
        values=sc.fit_predict(dev,query,spec,config,audits,'external_2023_frozen_2019_fit')
        name=spec['name'];supervised_scores[name]=values[query.index.isin(external.index)]
        for label,frame,mask,destination in [('2023',external,query.index.isin(external.index),rows23),
                                             ('2019',hist,query.index.isin(hist.index),rows19)]:
            s=values[mask]
            for rule,threshold in frozen_sc['thresholds'][name].items():
                destination.append({'Year':label,'Regime':'Supervised both classes','Model':name,
                                    'Family':spec['family'],'Threshold_Method':rule,'threshold':threshold,
                                    'operator':'>=',**sc.metrics(frame.LABEL.to_numpy(),s,threshold,frame._DATE.nunique())})
                if label=='2023':
                    r=sc.export_predictions(frame,s,threshold,out/'scores'/f'{name}__{rule}.csv.gz')
                    sc.group_counts(r,'_DATE').to_csv(out/'tables'/f'{name}__{rule}__daily.csv')
        sc.write_json(out/'audit/supervised_fits.json',audits)
    pd.DataFrame(rows23).to_csv(out/'tables/external_2023_metrics_all_models.csv',index=False)
    pd.DataFrame(rows19).to_csv(out/'tables/historical_2019_refit_audit.csv',index=False)
    baselines=[]
    for name,values in [('All_normal',np.zeros(len(external))),('S4_reference_rule',external.LABEL.to_numpy(dtype=float))]:
        baselines.append({'Model':name,**sc.metrics(external.LABEL.to_numpy(),values,.5,external._DATE.nunique())})
    pd.DataFrame(baselines).to_csv(out/'tables/external_2023_baselines.csv',index=False)
    external.to_csv(out/'scores/external_observation_metadata.csv.gz',compression='gzip',index_label='Run_Row_Index')
    pd.DataFrame(supervised_scores,index=external.index).to_csv(out/'scores/supervised_2023_scores.csv.gz',compression='gzip',index_label='Run_Row_Index')
    # Numerical reproduction audit; differences are reported, never silently fixed
    # using 2023 outcomes. This does not change any frozen choice.
    old_tables=pd.concat([pd.read_csv(OCC/'results/2019/tables/final_test_metrics_all_models.csv'),
                          pd.read_csv(SUP/'results/2019/tables/final_test_metrics_all_models.csv')])
    check=pd.DataFrame(rows19).merge(old_tables,on=['Model','Threshold_Method'],suffixes=('_refit','_archived'))
    discrepancies={key:int((check[key+'_refit']!=check[key+'_archived']).sum()) for key in ['TP','FP','FN','TN']}
    sc.write_json(out/'audit/historical_reproduction.json',{'rows':len(check),'confusion_count_discrepancies':discrepancies})
    stats.update(status='completed',seconds=time.monotonic()-started,historical_audit=discrepancies,
                 metrics_rows=len(rows23),selection_warning='All choices from 2019; 2023 only external evaluation.')
    sc.write_json(out/'execution_manifest.json',stats)
    print('COMPLETED',json.dumps(stats),flush=True)
    main_names=['HET_TOP_10']+[s['name'] for s in frozen_sc['selected']]
    print(pd.DataFrame(rows23).loc[lambda f:f.Model.isin(main_names)&f.Threshold_Method.isin(['CV_F1','CV_FPR_0.1pct'])].to_string(index=False))

if __name__=='__main__':main()
