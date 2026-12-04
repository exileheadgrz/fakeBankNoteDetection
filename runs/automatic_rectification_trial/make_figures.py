"""Display every fixed test case, including failures and absent outputs."""
import json
import os
import textwrap
from pathlib import Path

os.environ['MPLCONFIGDIR'] = str(Path(__file__).parent/'mpl_cache')
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).parent
out = root/'results'
doctr = json.loads((out/'results.json').read_text())
page = json.loads((out/'page_dewarp_results.json').read_text())
page_rows = {row['image_id']: row for row in page['cases']}
titles = {
    'folded_500_manual_case': 'Folded 500: earlier manual-correction example',
    'folded_500_false_alert': 'Folded 500: earlier false referral',
    'children_100': '100: visible CHILDREN BANK OF INDIA',
    'child_500': '500: visible CHILD BANK OF INDIA',
    'children_2000': '2000: previous CHILDREN BANK OF alert',
}


def caption(reading):
    # Show the raw issuer candidate when available; otherwise keep all raw lines.
    raw = reading.get('issuer_text') or ' | '.join(t for t,_,_ in reading.get('lines', []))
    return '\n'.join(textwrap.wrap(raw or 'No image output', 48))


def draw(cases, name):
    fig, axes = plt.subplots(len(cases), 3, figsize=(15, 5*len(cases)), squeeze=False)
    for row_index, case in enumerate(cases):
        image_id = case['image_id']
        folder = out/image_id
        other = page_rows[image_id]
        panels = [
            ('Original', folder/'original.png', case['readings']['Original']),
            ('DocTr: automatic geometry', folder/'doctr.png', case['readings']['DocTr']),
            ('Page Dewarp: default pipeline', folder/'page_dewarp/original_thresh.png', other),
        ]
        for ax, (method, path, reading) in zip(axes[row_index], panels):
            if path.exists():
                ax.imshow(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
            else:
                ax.text(.5, .5, 'No output\nNo usable text spans detected', ha='center', va='center', transform=ax.transAxes)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
            ax.set_title(method+'\n'+titles[image_id], fontsize=10)
            ax.text(.5, -.04, caption(reading)+'\nRule: '+reading.get('issuer_status', 'not evaluated'),
                    transform=ax.transAxes, ha='center', va='top', fontsize=10)
            ax.axis('off')
    fig.suptitle('Automatic document rectification before the same Apple Vision OCR\nPreviously seen cases; no per-image coordinates or tuning', fontsize=14)
    fig.tight_layout(rect=(0, .04, 1, .95), h_pad=5)
    fig.savefig(out/name, dpi=160, bbox_inches='tight')
    plt.close(fig)


draw(doctr['cases'], 'all_cases.png')
draw(doctr['cases'][:2], 'folded_cases.png')
draw([doctr['cases'][2]], 'children_regression.png')
print('Saved full comparison, folded cases, and CHILDREN regression figures.')
