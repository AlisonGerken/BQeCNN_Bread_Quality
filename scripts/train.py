import argparse,csv,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bqe_core import BQeCNN

def main():
 p=argparse.ArgumentParser(description='Train folder-based BQe-CNN classifier')
 p.add_argument('--data',required=True,help='Folder containing one subfolder per class')
 p.add_argument('--out',default='runs/color');p.add_argument('--epochs',type=int,default=75)
 p.add_argument('--batch-size',type=int,default=16);p.add_argument('--lr',type=float,default=.0003)
 p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='auto');p.add_argument('--workers',type=int,default=0)
 a=p.parse_args(); random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 train_tf=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(8),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
 test_tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
 ds=datasets.ImageFolder(a.data,transform=train_tf)
 if len(ds.classes)<2:raise ValueError('Need at least two class folders with images')
 # Stratified random split per class; group/batch splitting is preferred if provenance is available.
 groups={i:[] for i in range(len(ds.classes))}
 for idx,(_,label) in enumerate(ds.samples):groups[label].append(idx)
 splits=[[],[],[]]
 for label,ids in groups.items():
  if len(ids)<5:raise ValueError(f'Class {ds.classes[label]} has fewer than five images')
  random.shuffle(ids); n=len(ids);nt=max(1,round(n*.15));nv=max(1,round(n*.15))
  splits[0]+=ids[:n-nt-nv];splits[1]+=ids[n-nt-nv:n-nt];splits[2]+=ids[n-nt:]
 eval_ds=datasets.ImageFolder(a.data,transform=test_tf)
 loaders=[DataLoader(Subset(ds if k==0 else eval_ds,ids),batch_size=a.batch_size,shuffle=(k==0),num_workers=a.workers) for k,ids in enumerate(splits)]
 model=BQeCNN(len(ds.classes)).to(device);opt=torch.optim.Adam(model.parameters(),lr=a.lr);lossfn=nn.CrossEntropyLoss()
 history=[];best=-1;start=time.time()
 for epoch in range(a.epochs):
  record={'epoch':epoch+1}
  for phase,loader in zip(['train','val'],loaders[:2]):
   model.train(phase=='train');total=correct=0;loss_sum=0
   for x,y in loader:
    x=x.to(device);y=y.to(device)
    with torch.set_grad_enabled(phase=='train'):
     logits=model(x);loss=lossfn(logits,y)
     if phase=='train':opt.zero_grad();loss.backward();opt.step()
    loss_sum+=loss.item()*len(y);total+=len(y);correct+=(logits.argmax(1)==y).sum().item()
   record[phase+'_loss']=loss_sum/total;record[phase+'_accuracy']=correct/total
  history.append(record);print(f"Epoch {epoch+1}/{a.epochs} train={record['train_accuracy']:.3f} val={record['val_accuracy']:.3f}",flush=True)
  if record['val_accuracy']>best:
   best=record['val_accuracy'];torch.save({'state_dict':model.state_dict(),'classes':ds.classes,'input_size':224,'normalization':[.5,.5,.5],'architecture':'BQeCNN_Python_prototype','epoch':epoch+1},out/'best_model.pt')
 model.load_state_dict(torch.load(out/'best_model.pt',map_location=device,weights_only=False)['state_dict']);model.eval()
 yt=[];yp=[];records=[]
 with torch.no_grad():
  for x,y in loaders[2]:
   logits=model(x.to(device));pred=logits.argmax(1).cpu().tolist()
   yt.extend(y.tolist());yp.extend(pred)
 report=classification_report(yt,yp,target_names=ds.classes,labels=list(range(len(ds.classes))),output_dict=True,zero_division=0)
 matrix=confusion_matrix(yt,yp,labels=list(range(len(ds.classes))))
 (out/'metrics.json').write_text(json.dumps({'test_accuracy':accuracy_score(yt,yp),'classification_report':report,'classes':ds.classes,'split_counts':[len(s) for s in splits],'duration_seconds':time.time()-start,'parameters':sum(p.numel() for p in model.parameters()),'device':device,'epochs_requested':a.epochs,'best_validation_accuracy':best,'caution':'Random image-level split: check sample/batch leakage before publication.'},indent=2))
 with open(out/'history.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=history[0].keys());w.writeheader();w.writerows(history)
 fig,ax=plt.subplots();ax.plot([r['epoch'] for r in history],[r['train_accuracy'] for r in history],label='train');ax.plot([r['epoch'] for r in history],[r['val_accuracy'] for r in history],label='validation');ax.set(xlabel='Epoch',ylabel='Accuracy');ax.legend();fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=200);plt.close(fig)
 fig,ax=plt.subplots(figsize=(max(6,len(ds.classes)),max(5,len(ds.classes)*.8)));ax.imshow(matrix,cmap='Blues');ax.set_xticks(range(len(ds.classes)),ds.classes,rotation=45,ha='right');ax.set_yticks(range(len(ds.classes)),ds.classes);ax.set(xlabel='Predicted',ylabel='True',title='Held-out test confusion matrix')
 for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,str(v),ha='center',va='center',color='red' if v>matrix.max()/2 else 'black')
 fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=200);plt.close(fig)
 print('Saved:',out.resolve())
if __name__=='__main__':main()
