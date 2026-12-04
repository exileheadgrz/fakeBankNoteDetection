Automatic banknote text-rectification trial — 3 December 2026

Outcome: neither tested automatic pipeline recovered the complete expected issuer
on the two selected folded 500-rupee images. DocTr caused a previously readable
CHILDREN BANK OF INDIA line on the 100-rupee case to be absent from OCR output.
This was repeated with the same result. Page Dewarp produced no output on two
of the five images because it found no usable spans. These are exploratory
results on five previously seen cases, not population performance estimates.
The classifier and the main course notebook were not changed.

Methods
1. Official DocTr U2NETP segmentation plus GeoTr geometric model. All checkpoint
   keys loaded with strict=True; SHA-256 checked against the author's HF files.
   Only three hard-coded CUDA allocations were changed to follow tensor.device.
   No illumination model, hand-selected crop, fold coordinates, or per-case tuning.
   Original RGB and DocTr outputs were saved losslessly as PNG, then read by the
   unchanged ocrmac / Apple Vision accurate en-US engine.
2. lmmx/page-dewarp, the Python 3 implementation of Matt Zucker's cubic-sheet
   model. Default CPU SciPy pipeline, including its adaptive thresholding.
   Only output directory/format/parameter export were configured. No manual
   points; 60 seconds maximum per image (no timeouts occurred).

The Page Dewarp result includes both geometric processing and binarization;
it does not isolate a geometric effect. No-output cases are failures, not passes.
Issuer status is the exact notebook 11.1 rule, including its limitations with
partial words. A changed status is not a new authenticity label. No classifier
was re-run or relabelled in this experiment. Correct-looking text alone cannot
authenticate a note, and losing a mismatch is not a successful correction.

Inspect
- results/folded_cases.png: both folded images, all three inputs/results.
- results/children_regression.png: failure on the previously readable text.
- results/all_cases.png: every case, including absent outputs.
- results/results.json: full DocTr/raw OCR records, timings, model hashes.
- results/page_dewarp_results.json: complete traditional-CV baseline results.
- results/ocr_repeats.json: repeated original/DocTr OCR on the 100-rupee case.
- results/protocol.json: roster fixed before DocTr inference.
- results/<case>/: original, corrected image, predicted mask, backward map;
  page_dewarp.log records detected spans and optimization outcomes.

Sources
DocTr: https://github.com/fh2019ustc/DocTr
Paper: https://arxiv.org/abs/2110.12942
Author's weights: https://huggingface.co/spaces/HaoFeng2019/DocTr/tree/main/model_pretrained
Page Dewarp: https://github.com/lmmx/page-dewarp
Original method: https://mzucker.github.io/2016/08/15/page-dewarping.html

Reproduce from this directory on macOS with Apple Vision access
Use the course environment (torch, torchvision, OpenCV, numpy, scipy, matplotlib,
sympy, Pillow and ocrmac). The trial used CPU, two torch threads.
Weights are deliberately not included in the submission folder.

git clone https://github.com/fh2019ustc/DocTr.git DocTr
git -C DocTr checkout 044648919b6b28f2cb1b288db6d8fd97749db537
curl -L --fail 'https://huggingface.co/spaces/HaoFeng2019/DocTr/resolve/main/model_pretrained/geotr.pth' -o DocTr/model_pretrained/geotr.pth
curl -L --fail 'https://huggingface.co/spaces/HaoFeng2019/DocTr/resolve/main/model_pretrained/seg.pth' -o DocTr/model_pretrained/seg.pth
git clone https://github.com/lmmx/page-dewarp.git page-dewarp
git -C page-dewarp checkout a62c15c8c1fba0bc78ed1e00398fdedf3db93add
python -m pip install --no-deps --target deps msgspec==0.23.0
python prepare_trial.py
python run_trial.py
python run_page.py
python make_figures.py

prepare_trial.py regenerates the preselected roster and device-adjusted vendor
copy. Run with an explicit project path if this directory is moved outside
<project>/runs/. run_trial.py accepts --repo for the same purpose.
