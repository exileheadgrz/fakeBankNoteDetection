Automatic OCR preprocessing follow-up, 3 December 2026

QUESTION
Can existing document restoration or automatically detected text corners recover
issuer text without manually setting line_x/line_top/line_bottom or a fold box?

DESIGN
Five previously inspected examples: two folded Real-labelled images, and three
images with toy-bank wording. These are exploratory cases, not a held-out test.
The original images, full OCR lines, confidence values, corner coordinates,
method settings, pretrained-weight hashes and raw processed images are included.
No handwritten coordinates, custom OCR vocabulary, corrected text replacement,
or agreement with RESERVE BANK OF INDIA was used to select crops or variants.
The existing issuer rule was applied unchanged to each output, including its
requirement for exactly one confident line with a standalone BANK token.
No classification checkpoint was changed or re-evaluated in this trial.

METHODS
1. DocRes: official pretrained model for dewarping and for deshadowing, separately.
   Source: https://github.com/ZZZHANG-jx/DocRes
   Zhang et al., DocRes, CVPR 2024. The bundled model source retains its license.
   Adaptations: CPU instead of CUDA; float32 instead of float16 for deshadowing.
   Official BGR channel convention, prompts and geometric resampling retained.
   Both complete state dictionaries loaded strictly; weight SHA256 values match
   the public Hugging Face demonstration repository's LFS metadata.
2. Apple Vision text quadrilaterals + OpenCV perspective transformation. Candidate
   lines: confidence >= 0.3 and BANK or INDI substring. All qualifying lines kept.
   Fixed variants: enlarged crop; quad rectification; rectification + CLAHE;
   rectification + illumination normalization. Parameters in auto_protocol.json.
3. Secondary exploratory follow-up after the above failed: white margins and
   uniform width x2, with no manually selected fold interval. All variants saved.
   Parameters in width_protocol.json. This was not a preregistered benchmark.

RESULTS
Neither folded example produced the complete correct issuer line with any tested
variant. The known folded false referral still produced a mismatch after DocRes
and automatic rectification. Disappearing BANK text is unclear, not a correction.

DocRes dewarping improved one partial toy-note reading:
  children_2000: CHILDREN BANK OF -> CHILDREN BANK OF INDIA.
The mismatch alert was already present before processing, so this is a text
completeness improvement, not an additional detected counterfeit.

DocRes also regressed:
  children_100: the original CHILDREN BANK OF INDIA disappeared from the OCR
  output after both dewarping and deshadowing. The lettering remains visible in
  the processed pixels. This is a recognition failure, not absence of wording.
Deshadowing also lost the issuer line in the rotated child_500 example.

Repeating original and both DocRes OCR runs twice on the two folded images,
children_100 and children_2000 reproduced the strings. These repetitions test
repeatability, not independent samples. Full data: results/ocr_repeats.json.

CONCLUSION
No automatic replacement for the manually selected folded-line example has been
established. The document-restoration model does not reliably transfer to these
banknote images. Keep original OCR evidence visible; do not treat an unclear
processed result as grounds for clearing an existing alert. The main notebook
has not been modified. There is no claim of novelty or improved detection rate.

VIEW
results/folded_comparison.png: folded examples, improvements not established.
results/toy_comparison.png: one more complete reading and one clear regression.
results/summary.txt: all 50 image/method combinations (only five unique images).
results/auto_results.json, docres_results.json, width_results.json: raw OCR.

REPRODUCE (macOS, Apple Vision)
Use the project Python environment with torch, OpenCV, numpy, matplotlib, Pillow,
ocrmac and PyObjC/Vision. Install einops into a local deps directory if missing:
  python -m pip install --target deps --no-deps einops==0.8.2
Run these commands from this experiment directory:
  python auto_text.py
  python auto_width.py
  python run_docres.py
  python repeat_ocr.py
  python make_figures.py
Apple Vision requires normal local process access; restricted sandbox execution
may return empty OCR even for original images.

The large pretrained weights are NOT bundled or intended for a Git commit.
Download docres.pkl and mbd.pkl into this experiment directory before run_docres:
https://huggingface.co/spaces/qubvel-hf/documents-restoration/resolve/main/checkpoints/docres.pkl
https://huggingface.co/spaces/qubvel-hf/documents-restoration/resolve/main/data/MBD/checkpoint/mbd.pkl
Their exact hashes and source commit are in results/docres_protocol.json.
The copy used for this run remains in /private/tmp/banknote_docres_trial until
macOS clears temporary storage.

API REFERENCES
https://developer.apple.com/documentation/vision/recognizing-text-in-images
https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html
https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
