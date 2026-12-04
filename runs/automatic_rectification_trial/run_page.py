import json
import os
import subprocess
import sys
import time
from pathlib import Path

from run_trial import read_lines, issuer_candidate

root = Path(__file__).parent
out = root/'results'
protocol = json.loads((out/'protocol.json').read_text())
results = dict(
    method='page-dewarp 0.3.4; default processing including adaptive thresholding',
    source='https://github.com/lmmx/page-dewarp',
    commit=subprocess.check_output(['git', '-C', str(root/'page-dewarp'), 'rev-parse', 'HEAD'], text=True).strip(),
    settings='No per-image coordinates or tuning. CPU SciPy defaults. 60-second timeout per case.',
    cases=[])
for case in protocol['cases']:
    folder = out/case['image_id']
    started = time.perf_counter()
    log = folder/'page_dewarp.log'
    with log.open('w') as stream:
        try:
            run = subprocess.run([sys.executable, '-u', str(root/'page_worker.py'), str(folder/'original.png')],
                                 stdout=stream, stderr=subprocess.STDOUT, timeout=60,
                                 env={**os.environ, 'MPLCONFIGDIR': str(root/'mpl_cache')})
            status = 'completed' if run.returncode == 0 else 'error'
        except subprocess.TimeoutExpired:
            status = 'timeout'
    image = folder/'page_dewarp/original_thresh.png'
    row = dict(image_id=case['image_id'], run_status=status, seconds=time.perf_counter()-started)
    if status == 'completed' and image.exists():
        lines = read_lines(image)
        issuer_status, text, box = issuer_candidate(lines)
        row.update(lines=lines, issuer_status=issuer_status, issuer_text=text, issuer_box=box)
    elif status == 'completed':
        row['run_status'] = 'no_output'
    results['cases'].append(row)
    (out/'page_dewarp_results.json').write_text(json.dumps(results, indent=2))
    print(row['image_id'], row['run_status'], row.get('issuer_status'), [t for t,_,_ in row.get('lines',[])], flush=True)

# Check whether the loss of issuer text under DocTr is reproducible.
repeats = {}
folder = out/'children_100'
for variant in ['original', 'doctr']:
    repeats[variant] = [read_lines(folder/f'{variant}.png') for _ in range(2)]
(out/'ocr_repeats.json').write_text(json.dumps(repeats, indent=2))
print('Repeated 100-rupee OCR:', {k:[[t for t,_,_ in lines] for lines in v] for k,v in repeats.items()}, flush=True)
