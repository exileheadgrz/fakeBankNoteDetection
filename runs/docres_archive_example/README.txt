DocRes image-pair reproduction for Section 10.5

Selected source: archive/data/data/real/500/IMG_1667849716942.jpg
Original folder label: Real (not independently authenticated).
This image is different from the earlier manual/automatic local-expansion case
and from the folded false alert in the 48-image roster.

METHOD
DocRes pretrained dewarping, with its MBD mask predictor. The authors' model,
prompts, 256px geometric inference and 15 smoothing passes were retained.
CPU float32 replaced CUDA. No manually drawn coordinates or per-image parameter
tuning was used for DocRes. The restoration model does not receive expected
issuer text. Apple Vision accurate en-US OCR reads the processed pixels.

SELECTION
I reused 72 previously inspected folded-image candidate files from the archive.
39 candidates were screened in this search. Recomputed original OCR already
contained the complete issuer phrase in 7, so DocRes was run on the other 32.
10 processed outputs contained the complete phrase, sometimes embedded in a
longer line. This selected case also passed the unchanged issuer rule and its
crop controls did not recover the complete phrase. These are selected examples,
not independent notes or a blind estimate of OCR/counterfeit-detection accuracy.
Full candidate list and all readings are in search_results.json.

RESULT
Original: HESERVE BANK OF INDIA -> different
Automatic whole-note mask crop, enlarged: MESERVE BANK OF INDIA -> different
Automatic OCR text-line crop, enlarged x4: MESERVE BANK OF INDIA -> different
DocRes dewarping: RESERVE BANK OF INDIA -> match
Original and processed pixels were read twice more; strings and statuses repeated.
A second complete DocRes inference reproduced exactly the saved output pixels.

INTERPRETATION
This is an issuer-reading correction on a visibly folded image. It does not
establish that the note was fully geometrically flattened, that deformation
alone caused the OCR error, or that DocRes generally outperforms cropping.
Geometric remapping also changes scale and interpolation. A matching issuer
name does not establish physical authenticity. Other archive candidates failed,
and the earlier DocRes trial regressed on a toy-note image; preserve raw evidence.
The classifier and the 48-image review results have not changed.


REPRODUCE BOTH EXAMPLES IN THE NOTEBOOK
Install the extra dependency in the notebook's environment:
  python -m pip install -r runs/docres_archive_example/requirements.txt

Download docres.pkl and mbd.pkl from the authors' checkpoint folder:
  https://1drv.ms/f/s!Ak15mSdV3Wy4iahoKckhDPVP5e2Czw?e=iClwdK
The same download is linked at https://github.com/ZZZHANG-jx/DocRes#inference
Put both files in runs/docres_auto_text_trial/. They total about 896 MB and are
excluded from Git. Their recorded hashes remain in model_protocol.json.

Run the notebook's initial imports, Section 10.1 OCR helpers and Section 10.5.
Section 10.5 now contains the mask inference, prompt construction, dewarping,
model loading and two-image loop directly. It does not import or execute the
project's run_docres.py or reproduce.py. The official network definitions are
still imported from ../docres_auto_text_trial/DocRes/.

The notebook reads original.png and negative_original.png and writes
rerun/docres.png and rerun/negative_docres.png. Its OCR comparison reads those
newly computed images. It does not overwrite the recorded reference pairs.

The successful source is real/500/IMG_1667849716942.jpg. The unsuccessful source
is real/500/IMG_1667885769466.jpg, the folded false referral from Section 10.4.
See provenance.json and negative_provenance.json for their origin and readings.

SOURCE AND ADAPTATION
Paper: Zhang et al., DocRes, CVPR 2024, pp. 15654-15664.
  https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_DocRes_A_Generalist_Model_Toward_Unifying_Document_Image_Restoration_Tasks_CVPR_2024_paper.html
Official source:
  https://github.com/ZZZHANG-jx/DocRes
Recorded commit: d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560
The model definitions are in ../docres_auto_text_trial/DocRes/.
The upstream MIT license is in that folder's LICENSE.
Section 10.5 exposes the automatic mask, geometric prompt, coordinate
smoothing and OpenCV remapping steps. It retains the recorded
parameters and uses CPU float32 instead of CUDA. No expected issuer spelling,
manual fold coordinates or new training is supplied to the restoration model.

CODE MAP (official commit linked above)
utils.py, lines 29-39: convert_state_dict; lines 136-140: getBasecoord.
data/MBD/utils.py, lines 223-234: cvimg2torch.
data/MBD/infer.py, lines 69-102: net1_net2_infer_single_im (CPU adaptation).
inference.py, lines 19-24: dewarp_prompt (local weight path).
inference.py, lines 96-130: dewarping (inline coordinate helper).
inference.py, lines 273-296: model_init (direct path argument; CPU branch).
The two-banknote file loop and OCR comparison are project-specific code.
