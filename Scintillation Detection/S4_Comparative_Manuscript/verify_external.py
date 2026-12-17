"""Recompute frozen external-year results from exported scores, without fitting."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'Imbalanced_S4_Classification'))
from imbalance_pipeline import count_metrics,confusion,rank_metrics

p=ROOT/'runs/external-2023-01'
assert json.loads((p/'execution_manifest.json').read_text())['status']=='completed'
meta=pd.read_csv(p/'scores/external_observation_metadata.csv.gz',float_precision='round_trip')
assert meta.Run_Row_Index.is_unique
assert np.array_equal(meta.LABEL.to_numpy(),(meta.Corrected_S4.to_numpy()>=.20).astype(int))
with np.load(p/'scores/occ_2023_scores.npz',allow_pickle=False) as a:
    assert np.array_equal(a['row_index'],meta.Run_Row_Index.to_numpy())
    matrix=a['scores']
    values={str(name):matrix[:,i] for i,name in enumerate(a['columns'])}
sup=pd.read_csv(p/'scores/supervised_2023_scores.csv.gz',float_precision='round_trip')
assert np.array_equal(sup.Run_Row_Index.to_numpy(),meta.Run_Row_Index.to_numpy())
values.update({name:sup[name].to_numpy() for name in sup if name!='Run_Row_Index'})
table=pd.read_csv(p/'tables/external_2023_metrics_all_models.csv',float_precision='round_trip')
assert len(table)==272 and len(values)==68
ranking={}
for i,(name,s) in enumerate(values.items(),1):
    ranking[name]=rank_metrics(meta.LABEL.to_numpy(),s)
    if i%10==0:print('Recomputed ranking metrics:',i,'of',len(values),flush=True)
for _,r in table.iterrows():
    s=values[r.Model];pred=s>r.threshold if r.operator=='>' else s>=r.threshold
    computed=count_metrics(*confusion(meta.LABEL.to_numpy(),pred));computed.update(ranking[r.Model])
    computed['False_Alarms_Per_Observed_Day']=computed['FP']/meta._DATE.nunique()
    for key,val in computed.items():
        assert np.isclose(val,r[key],rtol=1e-10,atol=1e-12,equal_nan=True),(r.Model,r.Threshold_Method,key,val,r[key])
# Same computational positive-run definition as the original EDA, not physical events.
ordered=meta.sort_values(['PRN','_DATE','Second']).copy()
ordered['Timestamp']=pd.to_datetime(ordered._DATE)+pd.to_timedelta(ordered.Second,unit='s')
previous=ordered.groupby('PRN').LABEL.shift()
gap=ordered.groupby('PRN').Timestamp.diff()
starts=(ordered.LABEL==1)&((previous!=1)|(gap!=pd.Timedelta(seconds=60)))
runs=int(starts.sum())
report={'status':'passed','metric_rows_recomputed':len(table),'scored_models':len(values),
        'external_observations':len(meta),'reference_positives':int(meta.LABEL.sum()),
        'computational_positive_runs':runs,'independent_physical_events':False,
        'prediction_rule':'all frozen 2019 thresholds, including strict native OCC operator',
        'historical_reproduction':json.loads((p/'audit/historical_reproduction.json').read_text())}
(ROOT/'external_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
