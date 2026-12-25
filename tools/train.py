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
