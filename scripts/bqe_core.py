"""Research prototype inspired by published BQe-CNN diagram; not a weight-identical MATLAB port."""
import torch
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(ci,co,3,stride,1,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__(); self.a=ConvBlock(c,c); self.b=nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c)); self.act=nn.ReLU(inplace=True)
    def forward(self,x):return self.act(x+self.b(self.a(x)))

class SpatialChannelAttention(nn.Module):
    def __init__(self,c):
        super().__init__(); h=max(8,c//8)
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,h,1),nn.ReLU(),nn.Conv2d(h,c,1),nn.Sigmoid())
        self.spatial=nn.Sequential(nn.Conv2d(2,1,7,padding=3),nn.Sigmoid())
    def forward(self,x):
        x=x*self.channel(x)
        return x*self.spatial(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1))

class BQeCNN(nn.Module):
    def __init__(self,n_classes):
        super().__init__()
        self.features=nn.Sequential(ConvBlock(3,64),nn.MaxPool2d(2),Residual(64),ConvBlock(64,128),nn.MaxPool2d(2),SpatialChannelAttention(128),ConvBlock(128,128),nn.AdaptiveAvgPool2d(1))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Dropout(.3),nn.Linear(128,n_classes))
    def forward(self,x):return self.classifier(self.features(x))

def load_checkpoint(path,device='cpu'):
    ck=torch.load(path,map_location=device,weights_only=False)
    model=BQeCNN(len(ck['classes'])).to(device)
    model.load_state_dict(ck['state_dict']);model.eval()
    return model,ck
