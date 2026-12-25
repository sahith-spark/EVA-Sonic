"""Test numerical parity/reconstruction, NOT music separation accuracy."""
import argparse, subprocess, tempfile
from pathlib import Path
import numpy as np
import torch
from train import Model,export,N,H,F,STEMS

def main():
    p=argparse.ArgumentParser();p.add_argument('cli');args=p.parse_args()
    torch.manual_seed(11);model=Model().eval();rng=np.random.default_rng(4)
    signal=(rng.normal(size=(8193,2))*0.1).astype('float32')
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);export(model,d/'test.eva');signal.tofile(d/'input.f32');subprocess.run([str(Path(args.cli).resolve()),str(d/'test.eva'),str(d/'input.f32'),str(d/'out')],check=True)
        got=np.stack([np.fromfile(d/('out_'+s+'.f32'),dtype='<f4').reshape(-1,2) for s in STEMS],axis=1)
        # Independent numpy reference, same causal STFT and overlap-add.
        pad=(-len(signal))%H; x=np.pad(signal,((N-H,pad+N-H),(0,0)))
        win=np.sqrt(np.maximum(0,0.5-0.5*np.cos(2*np.pi*np.arange(N)/N)))
        out=np.zeros((len(x),6,2));norm=np.zeros(len(x));prev=np.zeros(F)
        with torch.no_grad():
            for start in range(0,len(x)-N+1,H):
                spec=np.fft.rfft(x[start:start+N]*win[:,None],axis=0);feat=np.log1p(np.abs(spec));mask=model(torch.tensor(np.concatenate((feat[:,0],feat[:,1],prev)),dtype=torch.float32)).numpy();prev=feat.mean(axis=1)
                z=np.fft.irfft(mask[:,:,None]*spec[None],n=N,axis=1).transpose(1,0,2)
                out[start:start+N]+=z*win[:,None,None];norm[start:start+N]+=win**2
        ref=out[N-H:N-H+len(signal)]/norm[N-H:N-H+len(signal),None,None]
        parity=float(np.max(np.abs(got-ref))); reconstruction=float(np.max(np.abs(got.sum(axis=1)-signal)))
        instrumental=np.fromfile(d/'out_instrumental.f32',dtype='<f4').reshape(-1,2)
        assert np.isfinite(got).all() and got.shape==(len(signal),6,2)
        assert parity<2e-5,parity;assert reconstruction<2e-5,reconstruction;assert np.max(np.abs(instrumental-got[:,1:].sum(axis=1)))<1e-6
        print(f'PASS: native/reference parity max error={parity:.8g}')
        print(f'PASS: six-stem sum reconstructs stereo max error={reconstruction:.8g}')
        print('PASS: exact output length and instrumental mix. Random test weights are deleted; no separation quality claim.')
if __name__=='__main__': main()
