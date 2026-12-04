import json
from auto_text import OUT,observations,issuer_status
rows=[]
for image_id in ['children_100','children_2000','folded_500_false_alert','folded_500_manual_case']:
 for variant in ['original','docres_dewarping','docres_deshadowing']:
  path=OUT/image_id/(variant+'.png')
  for repeat in range(2):
   lines=observations(path)
   rows.append(dict(image_id=image_id,variant=variant,repeat=repeat+1,lines=lines,status=issuer_status(lines)))
   print(image_id,variant,repeat+1,[r['text'] for r in lines],flush=True)
(OUT/'ocr_repeats.json').write_text(json.dumps(rows,indent=2))
