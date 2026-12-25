"""EVA-Sonic v0.2: vocal/instrumental-focused training, EVASON1 compatible."""
import argparse
from pathlib import Path
import random
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as TF
from torch.utils.data import Dataset, DataLoader

N, H, F, K = 1024, 256, 513, 96
RATE = 44100
STEMS = ('vocals', 'drums', 'bass', 'guitar', 'piano', 'other')

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(3*F,K), nn.ReLU(), nn.Linear(K,K), nn.ReLU(), nn.Linear(K,6*F))
    def forward(self,x):
        return self.layers(x).reshape(*x.shape[:-1],6,F).softmax(dim=-2)

class Tracks(Dataset):
    def __init__(self, root, samples, seconds, seed):
        self.tracks=[]; self.samples=samples; self.length=int(seconds*RATE); self.seed=seed
        for folder in sorted(Path(root).iterdir()):
            if not folder.is_dir(): continue
            paths=[folder/(s+'.wav') for s in STEMS]
            if not all(p.is_file() for p in paths): raise ValueError(f'Missing stems: {folder}')
            info=[sf.info(p) for p in paths]
            if any(i.samplerate!=RATE or i.channels!=2 or i.frames!=info[0].frames for i in info):
                raise ValueError(f'Expected aligned 44.1kHz stereo WAV: {folder}')
            if info[0].frames>=self.length: self.tracks.append((paths,info[0].frames))
        if not self.tracks: raise ValueError(f'No usable tracks: {root}')
    def __len__(self): return self.samples
    def __getitem__(self,idx):
        rng=random.Random(self.seed+idx) if self.seed is not None else random
        paths,total=rng.choice(self.tracks); start=rng.randint(0,total-self.length)
        a=np.stack([sf.read(p,start=start,frames=self.length,dtype='float32',always_2d=True)[0].T for p in paths])
        if self.seed is None:
            if rng.random()<0.5:
                p,t=rng.choice(self.tracks)
                a[0]=sf.read(p[0],start=rng.randint(0,t-self.length),frames=self.length,dtype='float32',always_2d=True)[0].T
            gains=np.array([10**(rng.uniform(-6,6)/20) for _ in STEMS],dtype=np.float32)
            a*=gains[:,None,None]
            if rng.random()<0.5: a=a[:,::-1,:].copy()
        if not np.isfinite(a).all(): raise ValueError('Nonfinite audio')
        peak=np.max(np.abs(a.sum(axis=0)))
        a*=0.9/max(peak,0.9)
        return torch.from_numpy(a)

def spectra(a):
    length=a.shape[-1]; right=(-length)%H+N-H
    padded=TF.pad(a,(N-H,right))
    win=torch.hann_window(N,device=a.device).sqrt()
    z=torch.stft(padded.reshape(-1,padded.shape[-1]),N,hop_length=H,window=win,center=False,return_complex=True)
    return z.reshape(*a.shape[:-1],F,-1)

def features(mix):
    l,r=mix.abs().log1p().unbind(dim=1); avg=(l+r)*0.5
    prev=TF.pad(avg[...,:-1],(1,0))
    return torch.cat((l,r,prev),dim=1).transpose(1,2)

def waveform(z,length):
    shape=z.shape[:-2]; frames=z.shape[-1]
    win=torch.hann_window(N,device=z.device).sqrt()
    chunks=torch.fft.irfft(z,n=N,dim=-2)*win[:,None]
    size=(frames-1)*H+N
    y=TF.fold(chunks.reshape(-1,N,frames),(1,size),(1,N),stride=(1,H)).reshape(*shape,size)
    norm=TF.fold(win.square().view(1,N,1).expand(1,N,frames),(1,size),(1,N),stride=(1,H)).reshape(size)
    return y[...,N-H:N-H+length]/norm[N-H:N-H+length].clamp_min(1e-7)

def loss_for(model,a):
    sp=spectra(a); mix=sp.sum(dim=1)
    masks=model(features(mix)).permute(0,2,3,1)
    estimate=mix[:,None]*masks[:,:,None]
    pred=waveform(estimate[:,0],a.shape[-1]); vocal=a[:,0]; music=a[:,1:].sum(dim=1)
    err=(pred-vocal).square().mean(dim=(1,2))
    pv=vocal.square().mean(dim=(1,2)); pm=music.square().mean(dim=(1,2))
    floor=(pv+pm)*0.01+1e-8
    binary=(torch.log1p(err/(pv+floor))+torch.log1p(err/(pm+floor))).mean()
    stem_error=(estimate-sp).abs().mean(dim=(2,3,4))
    scale=sp.abs().mean(dim=(2,3,4))
    spectral=(stem_error/(scale+0.02)).mean()
    return binary+0.3*spectral

def export(model,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:
        f.write(b'EVASON1\0')
        for layer in model.layers:
            if isinstance(layer,nn.Linear):
                for p in (layer.weight,layer.bias): f.write(p.detach().cpu().numpy().astype('<f4').tobytes())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',required=True); p.add_argument('--val',required=True)
    p.add_argument('--out',default='weights.eva'); p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--samples',type=int,default=256); p.add_argument('--batch',type=int,default=4)
    p.add_argument('--seconds',type=float,default=2); p.add_argument('--device',default='auto'); args=p.parse_args()
    if Path(args.train).resolve()==Path(args.val).resolve(): p.error('Use disjoint train and validation songs')
    if min(args.epochs,args.samples,args.batch)<=0 or args.seconds<0.1: p.error('Invalid configuration')
    torch.manual_seed(7); random.seed(7)
    dev=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    tr=DataLoader(Tracks(args.train,args.samples,args.seconds,None),batch_size=args.batch,shuffle=True)
    va=DataLoader(Tracks(args.val,32,args.seconds,1234),batch_size=args.batch)
    model=Model().to(dev); opt=torch.optim.AdamW(model.parameters(),lr=0.001); best=float('inf')
    for epoch in range(args.epochs):
        model.train(); total=0
        for a in tr:
            opt.zero_grad(); loss=loss_for(model,a.to(dev))
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=loss.item()
        model.eval()
        with torch.no_grad(): val=sum(loss_for(model,a.to(dev)).item() for a in va)/len(va)
        print(f'epoch={epoch+1} train={total/len(tr):.6f} validation={val:.6f}',flush=True)
        if val<best: best=val; export(model,args.out)
    if not np.isfinite(best): raise RuntimeError('No valid model')
    print('Exported best validation-loss weights. Music quality and device speed require evaluation.')

if __name__=='__main__': main()
