import argparse,json
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from bqe_core import load_checkpoint
from analyse import analyse

def predict(image,modelpath):
 model,ck=load_checkpoint(modelpath)
 tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
 x=tf(Image.open(image).convert('RGB')).unsqueeze(0)
 with torch.no_grad():probs=model(x).softmax(1)[0]
 k=int(probs.argmax());return {'label':ck['classes'][k],'confidence':round(float(probs[k]),4),'probabilities':{name:round(float(v),4) for name,v in zip(ck['classes'],probs)}}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--color-model');p.add_argument('--crumb-model');p.add_argument('--analyse',action='store_true');p.add_argument('--outdir',default='prediction_output');a=p.parse_args()
 out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True);r={}
 for name,path in [('color',a.color_model),('crumb',a.crumb_model)]:
  if path:r[name]=predict(a.image,path)
 if a.analyse:r['morphology']=analyse(a.image,out/'morphology')
 print(json.dumps(r,indent=2));(out/'prediction.json').write_text(json.dumps(r,indent=2))
