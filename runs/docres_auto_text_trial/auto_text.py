"""Fixed OCR-guided variants: no manual coordinates or expected-issuer selection."""
import json, re, time
from pathlib import Path
import cv2
import numpy as np
import Vision, objc
from ocrmac import ocrmac
from PIL import Image

ROOT=Path(__file__).parent
# The five original images and roster are included in this experiment folder.
PREVIOUS=ROOT/'results'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)


def observations(path):
    height,width=cv2.imread(str(path)).shape[:2]
    with objc.autorelease_pool():
        request=Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(0)
        request.setRecognitionLanguages_(['en-US'])
        handler=Vision.VNImageRequestHandler.alloc().initWithData_options_(ocrmac.pil2buf(Image.open(path)),None)
        success,error=handler.performRequests_error_([request],None)
        if not success: raise RuntimeError(str(error))
        rows=[]
        for item in request.results():
            points=[item.topLeft(),item.topRight(),item.bottomRight(),item.bottomLeft()]
            quad=[[float(p.x*width),float((1-p.y)*height)] for p in points]
            rows.append(dict(text=item.text(),confidence=float(item.confidence()),quad=quad))
        return rows


def issuer_status(rows):
    candidates=[r for r in rows if r['confidence']>=.5 and 'BANK' in re.findall('[A-Z]+',r['text'].upper())]
    if len(candidates)!=1: return 'unclear'
    words=re.findall('[A-Z]+',candidates[0]['text'].upper())
    expected='RESERVE BANK OF INDIA'.split()
    if words==expected: return 'match'
    if set(words)<=set(expected) or set(expected)<=set(words): return 'unclear'
    return 'different'


def variants(image,quad):
    q=np.asarray(quad,np.float32)
    width=(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2
    height=(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
    # Same fixed fractions for every image; preserve nearby letters and line context.
    left,top=np.floor(q.min(axis=0)-[width*.15,height*.5]).astype(int)
    right,bottom=np.ceil(q.max(axis=0)+[width*.15,height*.5]).astype(int)
    left,top=max(0,left),max(0,top)
    right,bottom=min(image.shape[1],right),min(image.shape[0],bottom)
    crop=cv2.resize(image[top:bottom,left:right],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
    text_h=64
    text_w=round(text_h*width/height)
    pad_x,pad_y=round(.15*text_w),32
    dst=np.float32([[pad_x,pad_y],[pad_x+text_w,pad_y],[pad_x+text_w,pad_y+text_h],[pad_x,pad_y+text_h]])
    matrix=cv2.getPerspectiveTransform(q,dst)
    rect=cv2.warpPerspective(image,matrix,(text_w+2*pad_x,text_h+2*pad_y),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    lab=cv2.cvtColor(rect,cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(lab[:,:,0])
    enhanced=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    gray=cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY)
    background=cv2.GaussianBlur(gray,(0,0),21)
    flat=cv2.divide(gray,np.maximum(background,1),scale=200)
    return {'crop4x':crop,'quad_rectified':rect,'quad_clahe':enhanced,'quad_light_normalized':cv2.cvtColor(flat,cv2.COLOR_GRAY2BGR)}


def main():
    cases=json.loads((PREVIOUS/'protocol.json').read_text())['cases']
    protocol=dict(cases=cases,selection='Process every original OCR line with confidence >= 0.3 containing BANK or INDI as a substring. No expected-issuer agreement used in candidate or variant selection.',variants=['crop4x','quad_rectified','quad_clahe','quad_light_normalized'],parameters=dict(horizontal_margin=.15,vertical_margin=.5,rectified_text_height=64,clahe_clip=2,clahe_grid=[8,8],illumination_sigma=21),limitation='Known exploratory examples, not blind evaluation. A projective warp does not reconstruct hidden text or necessarily remove a local crease.')
    (OUT/'auto_protocol.json').write_text(json.dumps(protocol,indent=2))
    results=[]
    for case in cases:
        folder=OUT/case['image_id'];folder.mkdir(exist_ok=True)
        path=PREVIOUS/case['image_id']/'original.png'
        image=cv2.imread(str(path));cv2.imwrite(str(folder/'original.png'),image)
        baseline=observations(path)
        row=dict(**case,original=baseline,original_status=issuer_status(baseline),candidates=[])
        for i,item in enumerate(baseline):
            text=item['text'].upper()
            if item['confidence']<.3 or not ('BANK' in text or 'INDI' in text): continue
            record=dict(original_line=item,index=i,variants={})
            for name,img in variants(image,item['quad']).items():
                output=folder/f'line_{i}_{name}.png';cv2.imwrite(str(output),img)
                reading=observations(output)
                record['variants'][name]=dict(lines=reading,status=issuer_status(reading),image=output.relative_to(OUT).as_posix())
            row['candidates'].append(record)
        results.append(row)
        (OUT/'auto_results.json').write_text(json.dumps(results,indent=2))
        print(case['image_id'],'ORIGINAL',[r['text'] for r in baseline],flush=True)
        for r in row['candidates']:
            for name,v in r['variants'].items(): print(name,v['status'],[l['text'] for l in v['lines']],flush=True)

if __name__=='__main__': main()
