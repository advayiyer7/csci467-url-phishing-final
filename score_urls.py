"""Offline inference with a frozen neural ensemble. Accepts canonical URL strings."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd,torch
from neural import URLCNN,strip_scheme,encode,predict
from shared_features import make_features
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--model',choices=['cnn','hybrid','cnn_no_scheme','hybrid_no_scheme'],default='hybrid');p.add_argument('--operating-point',choices=['f1','fpr_1pct'],default='f1');a=p.parse_args()
f=pd.read_csv(a.input);assert 'canonical_url' in f and not f.canonical_url.isna().any()
selection=json.loads((ROOT/'outputs/frozen_selection.json').read_text());scores=[]
for name in selection['neural'][a.model]['members']:
 b=torch.load(ROOT/'outputs'/f'{name}.pt',weights_only=True,map_location='cpu');c=b['config']
 u=f.canonical_url.map(strip_scheme) if c['removed'] else f.canonical_url;x=encode(u,b['vocab'],c['length']);n=((make_features(f.canonical_url,c['removed']).to_numpy()-b['mean'])/b['scale']).astype('float32')
 m=URLCNN(len(b['vocab'])+2,c['numeric_dim']);m.load_state_dict(b['state']);scores.append(predict(m,x,n,'cpu'))
s=np.mean(scores,axis=0);result=pd.DataFrame({'phishing_score':s,'predicted_phishing':(s>=selection['thresholds'][a.model][a.operating_point]).astype(int)})
if 'record_id' in f:result.insert(0,'record_id',f.record_id)
result.to_csv(a.output,index=False)
