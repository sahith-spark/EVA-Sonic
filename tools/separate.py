"""Desktop file adapter: FFmpeg decodes supported non-DRM audio to PCM."""
import argparse,subprocess,tempfile
from pathlib import Path
STEMS = ('vocals','drums','bass','guitar','piano','other')

def main():
    p=argparse.ArgumentParser();p.add_argument('--cli',required=True);p.add_argument('--weights',required=True);p.add_argument('--input',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        raw=Path(d)/'input.f32';prefix=Path(d)/'stem'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',a.input,'-map','0:a:0','-vn','-ac','2','-ar','44100','-f','f32le',str(raw)],check=True)
        subprocess.run([str(Path(a.cli).resolve()),str(Path(a.weights).resolve()),str(raw),str(prefix)],check=True)
        for s in (*STEMS,'instrumental'):
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','f32le','-ar','44100','-ac','2','-i',str(prefix)+'_'+s+'.f32','-c:a','pcm_f32le',str(out/(s+'.wav'))],check=True)
if __name__=='__main__': main()
