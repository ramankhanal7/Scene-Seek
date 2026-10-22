"""Frozen official CLIP. This module accepts paths/text, never annotations."""
import json
import os
import subprocess
import time
from importlib.metadata import version
import numpy as np
import torch
from PIL import Image
from .io import ROOT, sha, fingerprint, save, read

WEIGHT_SHA='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
CLIP_REV='d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
SPEC={'weights':WEIGHT_SHA,'source_revision':CLIP_REV,'preprocess':'official PIL RGB resize bicubic shortest side 224, center crop 224, CLIP normalize','sampling':'first decoded frame at/after 0.5+n seconds relative to first video PTS','normalization':'unit L2 float32','tokenizer':'official CLIP BPE context 77 truncate=True','version':1,'libraries':{name:version(name) for name in ['torch','torchvision','Pillow','numpy','ftfy','regex']}}

def probe(path):
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=duration,width,height','-of','json',str(path)]))['streams'][0]
    return float(d['duration']),int(d['width']),int(d['height'])

def atomic_npz(path, **arrays):
    tmp=path.with_suffix('.partial')
    with open(tmp,'wb') as f:np.savez_compressed(f,**arrays)
    os.replace(tmp,path)

def validate(features):
    assert features.ndim==2 and features.shape[1]==512 and len(features)>0
    assert np.isfinite(features).all()
    assert np.allclose(np.linalg.norm(features,axis=1),1,atol=1e-4)

class Encoder:
    def __init__(self, device='cpu'):
        import clip
        self.clip=clip
        self.device=device
        torch.set_num_threads(2)
        weights=ROOT/'assets/ViT-B-32.pt'
        assert sha(weights)==WEIGHT_SHA
        self.model,self.preprocess=clip.load(str(weights),device=device,jit=False)
        self.model=self.model.float().eval()
        self.model.requires_grad_(False)
    @torch.inference_mode()
    def text(self, texts):
        tokens=self.clip.tokenize(texts,truncate=True).to(self.device)
        result=self.model.encode_text(tokens).float()
        result=(result/result.norm(dim=-1,keepdim=True)).cpu().numpy()
        validate(result)
        return result
    @torch.inference_mode()
    def raw_video(self,path,batch_size=8):
        start=time.perf_counter()
        duration,width,height=probe(path)
        times=np.arange(.5,duration,1,dtype=np.float64)
        if not len(times):raise ValueError('No half-second center in video')
        cmd=['ffmpeg','-v','error','-threads','2','-i',str(path),'-map','0:v:0','-an','-vf','setpts=PTS-STARTPTS,select=gte(t\\,0.5+selected_n)','-fps_mode','vfr','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
        vectors,batch=[],[]
        def flush():
            x=torch.stack(batch).to(self.device)
            y=self.model.encode_image(x).float()
            vectors.append((y/y.norm(dim=-1,keepdim=True)).cpu().numpy())
            batch.clear()
        # stderr file avoids pipe deadlock on damaged media.
        import tempfile
        with tempfile.TemporaryFile() as err:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err)
            try:
                while True:
                    raw=proc.stdout.read(width*height*3)
                    if not raw:break
                    if len(raw)!=width*height*3:raise ValueError('Truncated decoded frame')
                    batch.append(self.preprocess(Image.frombytes('RGB',(width,height),raw)))
                    if len(batch)==batch_size:flush()
                if batch:flush()
                if proc.wait()!=0:
                    err.seek(0);raise RuntimeError(err.read().decode())
            finally:
                proc.stdout.close()
                if proc.poll() is None:proc.kill();proc.wait()
        features=np.concatenate(vectors)
        # A stream can end between its last frame PTS and declared duration,
        # leaving no decoded frame at the final requested sample center.
        if len(features) == len(times)-1:
            times = times[:-1]
        if len(features)!=len(times):raise ValueError(f'Sampling mismatch {len(features)} != {len(times)}')
        validate(features)
        return features,times,{'duration':duration,'seconds':time.perf_counter()-start,'device':self.device}

def video_cache(path):
    identity={'raw_sha256':sha(path),'encoder':SPEC}
    key=fingerprint(identity)
    return ROOT/'data/features'/f'video-{key}.npz',identity

def load_video(path):
    cache,identity=video_cache(path)
    meta=read(cache.with_suffix('.json'))
    assert meta['identity']==identity and meta['sha256']==sha(cache)
    with np.load(cache,allow_pickle=False) as d:
        f,t=d['features'],d['times']
    validate(f)
    expected = np.arange(.5,meta['duration'],1)
    assert len(f)==len(t) and len(t) in (len(expected),len(expected)-1)
    assert np.allclose(t,expected[:len(t)])
    return f,t,meta

def aggregate_segments(features,times,duration,seconds):
    edges=np.r_[np.arange(0,duration,seconds),duration]
    out=[]
    for a,b in zip(edges[:-1],edges[1:]):
        selected=features[(times>=a)&(times<b)]
        # A last partial bin may contain no half-second sample: nearest cached frame.
        if not len(selected):selected=features[[np.argmin(abs(times-(a+b)/2))]]
        v=selected.mean(axis=0);out.append(v/max(np.linalg.norm(v),1e-12))
    out=np.asarray(out,dtype=np.float32);validate(out)
    return out,edges

def encode_video(path, encoder):
    """Reuse cached features or compute them locally on first use."""
    cache, identity = video_cache(path)
    if cache.exists() and cache.with_suffix('.json').exists():
        return load_video(path)
    features, times, stats = encoder.raw_video(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_npz(cache, features=features, times=times)
    meta = dict(stats, identity=identity, sha256=sha(cache))
    save(cache.with_suffix('.json'), meta)
    return features, times, meta
