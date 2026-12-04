"""DocRes official dewarping/deshadowing, adapted from CUDA to CPU float32."""
import sys,json,time,hashlib,subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).parent
sys.path[:0]=[str(ROOT/'deps'),str(ROOT/'DocRes'),str(ROOT/'DocRes/data/MBD')]
from models.restormer_arch import Restormer
from model.deep_lab_model.deeplab import DeepLab
from auto_text import PREVIOUS,OUT,observations,issuer_status


def tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))).unsqueeze(0).float()


def state(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    return {k.removeprefix('module.'):v for k,v in checkpoint['model_state'].items()}


def dewarp(image,segmenter,model):
    h,w=image.shape[:2]
    small=cv2.cvtColor(cv2.GaussianBlur(cv2.resize(image,(448,448)),(15,15),0,0),cv2.COLOR_BGR2RGB)
    pred=segmenter(tensor(small/255))[:,0:1]
    mask=(F.interpolate(pred,(h,w))[0,0].numpy()*255).astype(np.uint8)
    mask=cv2.erode(cv2.dilate(mask,np.ones((3,3)),iterations=3),np.ones((3,3)),iterations=3)
    mask[mask>100]=255;mask[mask<100]=0
    yy,xx=np.meshgrid(np.arange(256),np.arange(256),indexing='ij')
    base=np.stack([xx,yy],axis=-1).astype(np.float32)/256
    prompt=np.concatenate([base,cv2.resize(mask,(256,256))[...,None]/255],axis=2)
    masked=image.copy();masked[mask==0]=0
    inputs=np.concatenate([cv2.resize(masked,(256,256))/255,prompt],axis=2)
    grid=model(tensor(inputs))[0,:2].permute(1,2,0).numpy()+base
    for _ in range(15): grid=cv2.blur(grid,(3,3),borderType=cv2.BORDER_REPLICATE)
    grid=(cv2.resize(grid,(w,h))*(w,h)).astype(np.float32)
    output=cv2.remap(image,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR)
    return output,mask,grid


def deshadow(image,model):
    h,w=image.shape[:2]
    planes=cv2.split(cv2.resize(image,(1024,1024)))
    background=cv2.merge([cv2.medianBlur(cv2.dilate(p,np.ones((7,7),np.uint8)),21) for p in planes])
    prompt=cv2.resize(background,(w,h))
    inputs=np.concatenate([image,prompt],axis=2)
    pad_h,pad_w=(-h)%8,(-w)%8
    inputs=cv2.copyMakeBorder(inputs,pad_h,0,pad_w,0,cv2.BORDER_REPLICATE)
    pred=model(tensor(inputs/255)).clamp(0,1)[0].permute(1,2,0).numpy()
    return (pred[pad_h:,pad_w:]*255).astype(np.uint8)


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    cases=json.loads((PREVIOUS/'protocol.json').read_text())['cases']
    protocol=dict(cases=cases,tasks=['dewarping','deshadowing'],changes='CPU float32 instead of CUDA; float32 instead of float16 for deshadowing. All images below official 1600px size cap; no additional resizing.',selection='All five known images. All outputs retained. No target-text tuning.',official_commit=subprocess.check_output(['git','-C',str(ROOT/'DocRes'),'rev-parse','HEAD'],text=True).strip(),weights={})
    metadata=json.loads((ROOT/'hf_files.json').read_text())
    for name in ['docres.pkl','mbd.pkl']:
        digest=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        expected=next(r['lfs']['oid'] for r in metadata if r['path'].endswith('/'+name))
        assert digest==expected,name
        protocol['weights'][name]=digest
    (OUT/'docres_protocol.json').write_text(json.dumps(protocol,indent=2))
    model=Restormer(inp_channels=6,out_channels=3,dim=48,num_blocks=[2,3,3,4],num_refinement_blocks=4,heads=[1,2,4,8],ffn_expansion_factor=2.66,bias=False,LayerNorm_type='WithBias',dual_pixel_task=True).eval()
    model.load_state_dict(state(ROOT/'docres.pkl'),strict=True)
    segmenter=DeepLab(num_classes=1,backbone='resnet',output_stride=16,sync_bn=None,freeze_bn=False).eval()
    segmenter.load_state_dict(state(ROOT/'mbd.pkl'),strict=True)
    print('Hashes verified; checkpoints loaded strictly.',flush=True)
    rows=[]
    with torch.inference_mode():
        for case in cases:
            folder=OUT/case['image_id'];folder.mkdir(exist_ok=True)
            image=cv2.imread(str(PREVIOUS/case['image_id']/'original.png'))
            record=dict(**case,variants={})
            for task in protocol['tasks']:
                start=time.perf_counter()
                if task=='dewarping':
                    result,mask,grid=dewarp(image,segmenter,model)
                    cv2.imwrite(str(folder/'docres_mask.png'),mask)
                    np.savez_compressed(folder/'docres_map.npz',grid=grid)
                else: result=deshadow(image,model)
                seconds=time.perf_counter()-start
                path=folder/f'docres_{task}.png';cv2.imwrite(str(path),result)
                readings=observations(path)
                record['variants'][task]=dict(image=path.relative_to(OUT).as_posix(),lines=readings,status=issuer_status(readings),seconds=seconds)
                rows.append(dict(image_id=case['image_id'],task=task,**record['variants'][task]))
                (OUT/'docres_results.json').write_text(json.dumps(rows,indent=2))
                print(case['image_id'],task,round(seconds,2),issuer_status(readings),[r['text'] for r in readings],flush=True)
if __name__=='__main__': main()
