import torch,pandas as pd,numpy as np
from pathlib import Path
from neural import URLCNN,encode,predict
from shared_features import make_features
p=Path(__file__).resolve().parent
b=torch.load(p/'outputs/cnn_L256_lr0.001_s467.pt',weights_only=True,map_location='cpu')
d=pd.read_csv(p/'data/url_only_with_splits.csv.gz');d=d[d.split=='dev'].reset_index(drop=True)
x=encode(d.canonical_url,b['vocab'],256);n=make_features(d.canonical_url).to_numpy(dtype='float32');n=(n-np.array(b['mean']))/np.array(b['scale'])
for device in ['cpu','mps']:
 m=URLCNN(len(b['vocab'])+2,0).to(device);m.load_state_dict(b['state']);m.eval()
 print(device,'PAD',m.embedding.weight[0].detach().cpu().numpy())
 s=predict(m,x,n,device);t=predict(m,x[:100],n[:100],device)
 print(device,'max diff batch sizes',abs(s[:100]-t).max())
 with torch.no_grad():
  a=torch.as_tensor(x[:2,:64],dtype=torch.long,device=device);c=torch.as_tensor(n[:2],dtype=torch.float32,device=device)
  print('pad logits',m(a,c),m(torch.nn.functional.pad(a,(0,128)),c))
 np.save(p/f'outputs/parity_{device}.npy',s)
