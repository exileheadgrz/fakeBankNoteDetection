"""Show failures as well as improvements from the fixed five-image experiment."""
import json,textwrap
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent
OUT=ROOT/'results'
auto={r['image_id']:r for r in json.loads((OUT/'auto_results.json').read_text())}
doc={(r['image_id'],r['task']):r for r in json.loads((OUT/'docres_results.json').read_text())}


def text(lines):
    selected=[r['text'] for r in lines if any(t in r['text'].upper() for t in ['BANK','INDI','RESER','RESEN','SERVE'])]
    return ' / '.join(selected) if selected else '(No issuer line recognized)'


def plot(ids,filename,include_auto=False):
    columns=4 if include_auto else 3
    fig,axes=plt.subplots(len(ids),columns,figsize=(5*columns,4.7*len(ids)),squeeze=False)
    for i,ident in enumerate(ids):
        baseline=auto[ident]
        variants=[('Original','original.png',baseline['original'],baseline['original_status'])]
        for task in ['dewarping','deshadowing']:
            r=doc[ident,task]
            variants.append(('DocRes '+task,Path(r['image']).name,r['lines'],r['status']))
        if include_auto:
            r=baseline['candidates'][0]['variants']['quad_clahe']
            variants.append(('Automatic OCR corners + CLAHE',Path(r['image']).name,r['lines'],r['status']))
        for j,(title,file,lines,status) in enumerate(variants):
            ax=axes[i,j]
            image=cv2.imread(str(OUT/ident/file))
            ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            ax.axis('off');ax.set_title(title,fontsize=12)
            label='OCR: '+text(lines)+'\nRule status: '+status
            ax.text(.5,-.05,'\n'.join(textwrap.fill(line,48) for line in label.split('\n')),transform=ax.transAxes,ha='center',va='top',fontsize=10)
        axes[i,0].text(0,1.14,ident,transform=axes[i,0].transAxes,fontsize=11)
    fig.suptitle('Automatic processing: same parameters, no manually marked fold or text coordinates',fontsize=14,y=.98)
    fig.text(.02,.015,'Known exploratory images. "Unclear" means insufficient OCR evidence, not genuine. No classifier predictions were changed.',fontsize=10)
    fig.subplots_adjust(left=.025,right=.98,top=.89,bottom=.15,hspace=.6,wspace=.15)
    fig.savefig(OUT/filename,dpi=130);plt.close(fig)

plot(['folded_500_manual_case','folded_500_false_alert'],'folded_comparison.png',True)
plot(['children_100','children_2000'],'toy_comparison.png')
rows=[]
for ident,c in auto.items():
 rows.append(dict(image_id=ident,method='Original',issuer_status=c['original_status'],ocr_text=text(c['original'])))
 for candidate in c['candidates']:
  for method,r in candidate['variants'].items():
   rows.append(dict(image_id=ident,method=method,issuer_status=r['status'],ocr_text=text(r['lines'])))
for (ident,method),r in doc.items(): rows.append(dict(image_id=ident,method='DocRes '+method,issuer_status=r['status'],ocr_text=text(r['lines'])))
for r in json.loads((OUT/'width_results.json').read_text()): rows.append(dict(image_id=r['image_id'],method=r['method'],issuer_status=r['status'],ocr_text=text(r['lines'])))
(OUT/'summary.json').write_text(json.dumps(rows,indent=2))
(OUT/'summary.txt').write_text('\n'.join(f'{r["image_id"]} | {r["method"]} | {r["issuer_status"]} | {r["ocr_text"]}' for r in rows)+'\n')
print('Created figures and summary for',len(rows),'image/method combinations.')
