"""Secondary exploratory control: fixed margins and uniform width expansion."""
import json
from pathlib import Path
import cv2
from auto_text import OUT,observations,issuer_status

protocol={'reason':'Automatic quad correction still leaves compressed letters in folded examples. Test a uniform stretch, not a manually selected fold interval.', 'fixed_variants':['quad_white_margin','quad_width2_white_margin','crop_width2_white_margin'],'width_factor':2.0,'white_margin':20,'known_cases':True,'target_text_used_for_selection':False}
(OUT/'width_protocol.json').write_text(json.dumps(protocol,indent=2))
rows=[]
for case in json.loads((OUT/'auto_results.json').read_text()):
 for candidate in case['candidates']:
  for method,source,stretch in [('quad_white_margin','quad_rectified',1),('quad_width2_white_margin','quad_rectified',2),('crop_width2_white_margin','crop4x',2)]:
   image=cv2.imread(str(OUT/candidate['variants'][source]['image']))
   if stretch!=1:image=cv2.resize(image,None,fx=stretch,fy=1,interpolation=cv2.INTER_CUBIC)
   image=cv2.copyMakeBorder(image,20,20,20,20,cv2.BORDER_CONSTANT,value=(255,255,255))
   path=OUT/case['image_id']/f'line_{candidate["index"]}_{method}.png'
   cv2.imwrite(str(path),image)
   readings=observations(path)
   row=dict(image_id=case['image_id'],method=method,lines=readings,status=issuer_status(readings),image=path.relative_to(OUT).as_posix())
   rows.append(row)
   (OUT/'width_results.json').write_text(json.dumps(rows,indent=2))
   print(case['image_id'],method,row['status'],[r['text'] for r in readings],flush=True)
