"""Run pretrained DocTr geometric unwarping and unchanged Apple Vision OCR.

Geometry follows fh2019ustc/DocTr/inference.py. No per-image coordinates or tuning.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ocrmac import ocrmac

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'vendor'))
from GeoTr import GeoTr
from seg import U2NETP


def issuer_candidate(lines):
    candidates = []
    for text, confidence, box in lines:
        words = re.findall(r'[A-Z]+', text.upper())
        if confidence >= 0.5 and 'BANK' in words:
            candidates.append((text, words, box))
    if len(candidates) != 1:
        return 'unclear', None, None
    text, words, box = candidates[0]
    expected = 'RESERVE BANK OF INDIA'.split()
    if words == expected:
        status = 'match'
    elif set(words) <= set(expected) or set(expected) <= set(words):
        status = 'unclear'
    else:
        status = 'different'
    return status, text, box


def read_lines(path):
    return ocrmac.OCR(str(path), language_preference=['en-US']).recognize(px=True)


def load_weights(model, path, prefix_length):
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {key[prefix_length:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def rectify(rgb, segmenter, geometry):
    original = rgb / 255.0
    height, width = rgb.shape[:2]
    small = cv2.resize(original, (288, 288))
    tensor = torch.from_numpy(small.transpose(2, 0, 1)).float().unsqueeze(0)
    started = time.perf_counter()
    with torch.inference_mode():
        mask = segmenter(tensor)[0] > 0.5
        backward = geometry(tensor * mask.float())
        backward = (2 * (backward / 286.8) - 1) * 0.99
        map_x = cv2.blur(cv2.resize(backward[0, 0].numpy(), (width, height)), (3, 3))
        map_y = cv2.blur(cv2.resize(backward[0, 1].numpy(), (width, height)), (3, 3))
        grid = torch.from_numpy(np.stack([map_x, map_y], axis=2)).unsqueeze(0)
        image = torch.from_numpy(original).permute(2, 0, 1).unsqueeze(0).float()
        output = F.grid_sample(image, grid, align_corners=True)
        result = (output[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    details = dict(seconds=time.perf_counter()-started,
                   segmentation_fraction=float(mask.float().mean()),
                   grid_outside_fraction=float((grid.abs() > 1).any(dim=-1).float().mean()))
    return result, mask[0, 0].numpy().astype(np.uint8) * 255, map_x, map_y, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, default=ROOT.parents[1])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    out = ROOT / 'results'
    protocol = json.loads((out / 'protocol.json').read_text())
    weights = ROOT / 'DocTr/model_pretrained'
    files = json.loads((ROOT / 'hf_files.json').read_text())
    hashes = {}
    for name in ['geotr.pth', 'seg.pth']:
        digest = hashlib.sha256((weights / name).read_bytes()).hexdigest()
        expected = next(row['lfs']['oid'] for row in files if row['path'] == f'model_pretrained/{name}')
        assert digest == expected, name
        hashes[name] = digest
    segmenter = load_weights(U2NETP(3, 1), weights / 'seg.pth', 6)
    geometry = load_weights(GeoTr(num_attn_layers=6), weights / 'geotr.pth', 7)
    results = dict(protocol=protocol, weights_sha256=hashes,
                   official_commit=subprocess.check_output(['git', '-C', str(ROOT/'DocTr'), 'rev-parse', 'HEAD'], text=True).strip(),
                   runtime=dict(torch=torch.__version__, opencv=cv2.__version__, device='cpu', threads=2), cases=[])
    print('Both weight files verified; all model keys loaded strictly.', flush=True)
    for case in protocol['cases']:
        path = args.repo / case['source']
        rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2RGB)
        folder = out / case['image_id']
        folder.mkdir(exist_ok=True)
        original_path = folder / 'original.png'
        corrected_path = folder / 'doctr.png'
        cv2.imwrite(str(original_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        corrected, mask, map_x, map_y, info = rectify(rgb, segmenter, geometry)
        cv2.imwrite(str(corrected_path), cv2.cvtColor(corrected, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(folder / 'segmentation.png'), mask)
        np.savez_compressed(folder / 'backward_map.npz', x=map_x, y=map_y)
        readings = {}
        for variant, image_path in [('Original', original_path), ('DocTr', corrected_path)]:
            lines = read_lines(image_path)
            status, text, box = issuer_candidate(lines)
            readings[variant] = dict(lines=lines, issuer_status=status, issuer_text=text, issuer_box=box)
        row = dict(**case, **info, readings=readings)
        results['cases'].append(row)
        (out/'results.json').write_text(json.dumps(results, indent=2))
        print(case['image_id'], json.dumps({k:[t for t,_,_ in v['lines']] for k,v in readings.items()}), info, flush=True)
    print('Saved', out/'results.json', flush=True)


if __name__ == '__main__':
    main()
