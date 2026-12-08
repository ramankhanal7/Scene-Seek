"""Create labeled video-still comparisons from saved held-out predictions."""
import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/heldout/figures'
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'
BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def main():
    if not shutil.which('ffmpeg'):
        import static_ffmpeg
        static_ffmpeg.add_paths()
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT/'results/heldout'
    clip = {r['qid']:r for r in json.loads((base/'clip_fixed_queries.json').read_text())}
    tcn = {r['qid']:r for r in json.loads((base/'tcn_fixed_queries.json').read_text())}
    provenance = []
    for number, qid in enumerate([31,647], 1):
        c,t = clip[qid],tcn[qid]
        assert c['top1_iou'] >= .5 and t['top1_iou'] == 0
        video = ROOT/f'data/videos/{c["vid"]}.mp4'
        im = Image.new('RGB',(1600,1140),'white')
        d = ImageDraw.Draw(im)
        d.text((45,28),f'Example {number}  |  CLIP succeeds; temporal model misses',font=font(34,True),fill='#17212B')
        d.text((45,82),f'Query: “{c["query"]}”',font=font(32),fill='#17212B')
        truth = ', '.join(f'{a:g}–{b:g}s' for a,b in c['ground_truth'])
        d.text((45,132),f'Annotated interval: {truth}   |   Both methods: top-ranked 14-second window',font=font(25),fill='#465461')
        captured=[]
        for row,(label,r,color) in enumerate([('Frozen CLIP',c,'#147D57'),('Temporal model',t,'#B43B37')]):
            a,b,_=r['predictions'][0]
            y=192+row*352
            d.rounded_rectangle((35,y-5,1565,y+42),radius=7,fill=color)
            d.text((50,y+1),f'{label}   |   Prediction: {a:g}–{b:g}s   |   Temporal IoU: {r["top1_iou"]:.2f}',font=font(28,True),fill='white')
            for j,fraction in enumerate([.25,.5,.75]):
                seconds=a+(b-a)*fraction
                raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(seconds),'-i',str(video),'-frames:v','1','-f','image2pipe','-vcodec','png','pipe:1'])
                frame=Image.open(io.BytesIO(raw)).convert('RGB')
                frame.thumbnail((490,276))
                x=45+j*510
                d.rectangle((x,y+56,x+490,y+332),fill='#F0F2F4')
                im.paste(frame,(x+(490-frame.width)//2,y+56+(276-frame.height)//2))
                d.rectangle((x+8,y+62,x+116,y+94),fill='#17212B')
                d.text((x+17,y+65),f'{seconds:.1f}s',font=font(23),fill='white')
                captured.append({'method':label,'timestamp_seconds':seconds})
        d.text((45,912),'Location within the 150-second sample video',font=font(24,True),fill='#17212B')
        left,right=305,1540
        for i,(label,intervals,color) in enumerate([('Annotation',c['ground_truth'],'#346CB0'),('CLIP',[c['predictions'][0][:2]],'#147D57'),('Temporal',[t['predictions'][0][:2]],'#B43B37')]):
            y=960+i*40
            d.text((45,y-7),label,font=font(24),fill=color)
            d.rounded_rectangle((left,y,right,y+18),radius=5,fill='#E9EDF1')
            for a,b in intervals:
                d.rounded_rectangle((left+(right-left)*a/150,y,left+(right-left)*b/150,y+18),radius=4,fill=color)
        d.text((left,1081),'0s',font=font(20),fill='#465461')
        d.text((right-52,1081),'150s',font=font(20),fill='#465461')
        d.text((45,1112),f'Selected held-out failure case, not an aggregate result. QVHighlights query {qid}. Times are relative to the sample clip.',font=font(19),fill='#465461')
        name=f'example_{number}_query_{qid}.png'
        im.save(OUT/name)
        provenance.append({'figure':name,'qid':qid,'vid':c['vid'],'query':c['query'],
          'ground_truth':c['ground_truth'],'clip_top1':c['predictions'][0],
          'temporal_top1':t['predictions'][0],'clip_top1_iou':c['top1_iou'],
          'temporal_top1_iou':t['top1_iou'],'captured_frames':captured,
          'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
          'selection':'CLIP top-1 IoU >= 0.5; temporal top-1 IoU = 0; visually reviewed video stills',
          'decoder':'fixed; 14 seconds; top-ranked proposal only'})
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':
    main()
