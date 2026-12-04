import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parents[1]
cases = [
    ('folded_500_manual_case', 'runs/crease_recovery_example/folded_500.jpg',
     'Previously selected fold example; manual rectification worked.'),
    ('folded_500_false_alert', 'issuer_review_images/fc12003d047f5143.jpg',
     'Previous OCR false referral; earlier correction attempts failed.'),
    ('children_100', 'classification_images/test/fake money/100_4b6f91bfcd036823.png',
     'Visible CHILDREN BANK OF INDIA; EfficientNet missed case.'),
    ('child_500', 'runs/gpt_archive_blind/images/image_0028.jpg',
     'Visible CHILD BANK OF INDIA; previously recorded GPT missed case.'),
    ('children_2000', 'issuer_review_images/f26373c6bbd1d7b8.png',
     'Previous OCR reads CHILDREN BANK OF; added to the review queue.'),
]
out = ROOT / 'results'
out.mkdir(exist_ok=True)
roster = []
for image_id, relative_path, reason in cases:
    source = REPO / relative_path
    roster.append(dict(image_id=image_id, source=relative_path, reason=reason,
                       sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
(out / 'protocol.json').write_text(json.dumps({
    'scope': 'Five previously seen, purposively selected cases. Not an unseen benchmark.',
    'method': 'Official DocTr segmentation and GeoTr pretrained models, geometry only.',
    'selection': 'Roster fixed before this DocTr run; no manual crop or fold coordinates.',
    'settings': 'Official 288x288 input; mask>0.5; default backward-map scaling, smoothing and bilinear sampling.',
    'ocr': 'ocrmac Apple Vision accurate en-US; unchanged issuer rule from notebook 11.1.',
    'evaluation': 'Compare raw text and issuer status. A match does not authenticate a note.',
    'cases': roster,
}, indent=2))

# Only adapt CUDA device allocation; all model computations remain the same.
original = ROOT / 'DocTr'
vendor = ROOT / 'vendor'
vendor.mkdir(exist_ok=True)
for name in ['GeoTr.py', 'position_encoding.py', 'extractor.py', 'seg.py', 'LICENSE.md']:
    shutil.copy2(original / name, vendor / name)
geo = vendor / 'GeoTr.py'
s = geo.read_text()
assert s.count('.bool().cuda()') == 2
geo.write_text(s.replace('.bool().cuda()', '.bool().to(imgf.device)'))
position = vendor / 'position_encoding.py'
s = position.read_text()
assert s.count('dtype=torch.float32).cuda()') == 1
position.write_text(s.replace('dtype=torch.float32).cuda()', 'dtype=torch.float32, device=mask.device)'))
print('Prepared five-case roster and CPU-compatible source copy.')
