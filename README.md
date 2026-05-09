# A-Eye Milestone 1

Milestone 1 implements the core personal-object RAG vision loop:

1. enroll reference images for a personal object;
2. encode each image into a normalized embedding;
3. store embeddings plus object metadata in a local DB;
4. search a query image/crop with k-NN voting;
5. return a confident personal-object match or reject it.

This milestone intentionally does not include YOLO detection, segmentation,
voice, VLM spatial reasoning, or edge deployment yet.

## Current Modules

- `packages/core/embeddings.py`: embedding interface, L2 normalization,
  no-download `ColorHistogramEncoder`, optional `OpenClipEmbeddingEncoder`.
- `packages/core/vector_db.py`: SQLite metadata plus vector search. Uses FAISS
  if installed, otherwise NumPy exact inner-product search.
- `packages/enrollment/pipeline.py`: baseline enrollment from reference images.
- `packages/inference/matcher.py`: top-k similarity filtering and object voting.
- `packages/cli.py`: `enroll`, `search`, and `list` commands.
- `tests/test_milestone1.py`: unit and integration tests.

## Run Tests

Use a Python environment with `numpy` and `pydantic` installed:

```powershell
python -m unittest discover -v
```

On this machine, the global `python` and `.venv` are currently broken, so I ran:

```powershell
C:\Users\nghia\anaconda3\envs\IT3190\python.exe -m unittest discover -v
```

## Demo With Synthetic Data

Create demo fixtures:

```powershell
python scripts\create_demo_data.py
```

Enroll objects:

```powershell
python -m packages.cli --db data\demo_db enroll --label "blue cup" --image data\demo\blue_cup\view_0.npy --image data\demo\blue_cup\view_1.npy --image data\demo\blue_cup\view_2.npy --image data\demo\blue_cup\view_3.npy --image data\demo\blue_cup\view_4.npy

python -m packages.cli --db data\demo_db enroll --label "red keys" --image data\demo\red_keys\view_0.npy --image data\demo\red_keys\view_1.npy --image data\demo\red_keys\view_2.npy --image data\demo\red_keys\view_3.npy --image data\demo\red_keys\view_4.npy

python -m packages.cli --db data\demo_db enroll --label "green box" --image data\demo\green_box\view_0.npy --image data\demo\green_box\view_1.npy --image data\demo\green_box\view_2.npy --image data\demo\green_box\view_3.npy --image data\demo\green_box\view_4.npy
```

Search:

```powershell
python -m packages.cli --db data\demo_db search --image data\demo\test\blue_cup_new_background.npy --min-similarity 0.90
python -m packages.cli --db data\demo_db search --image data\demo\test\unknown_yellow_object.npy --min-similarity 0.95
```

Expected first result:

```text
Found: blue cup
Confidence: 1.000
Votes: 5/5
```

Expected second result:

```text
No confident match.
Reason: not enough neighbors above similarity threshold
```

## Using Real Image Embeddings Later

Install real embedding/search dependencies, then run the CLI with
`--encoder openclip --vector-backend faiss`:

```powershell
python -m pip install -r requirements-real.txt
python -m packages.cli --encoder openclip --vector-backend faiss --db data\real_db enroll --label "my blue cup" --image path\to\view1.jpg --image path\to\view2.jpg
```

The first OpenCLIP run may download model weights.

Use a fresh DB directory when switching encoder types. Histogram vectors and
OpenCLIP vectors have different dimensions and cannot share the same DB.

Example with two objects and JPG images:

```powershell
python -m packages.cli --encoder openclip --vector-backend faiss --db data\openclip_faiss_db enroll --label "my_coffee_cup" --image "my_coffee_cup_1.jpg"

python -m packages.cli --encoder openclip --vector-backend faiss --db data\openclip_faiss_db enroll --label "my_matcha_cup" --image "my_matcha_cup_1.jpg"

python -m packages.cli --encoder openclip --vector-backend faiss --db data\openclip_faiss_db search --image "my_matcha_cup_2.jpg" --k 2 --min-similarity 0.20 --min-valid-neighbors 1 --min-votes 1
```

With only one reference image per object, keep `--min-valid-neighbors 1` and
`--min-votes 1`. Treat the output as a smoke test, not a reliable accuracy
measurement.

## Milestone 2 Camera Flow

Milestone 2 adds category detection and object extraction:

```text
camera frame
-> YOLO-World detects category candidates, e.g. cup/mug
-> SAM or bbox fallback extracts the object region
-> four variants are generated
-> OpenCLIP embeds variants
-> FAISS stores/searches personal-object vectors
```

Install the heavier dependencies:

```powershell
python -m pip install -r requirements-real.txt
```

The camera script supports two segmenters:

- `--segmenter box`: uses the YOLO bbox as the mask. This is easiest to smoke test.
- `--segmenter sam`: uses Segment Anything with a local checkpoint. You must pass
  `--sam-checkpoint path\to\sam_vit_b.pth`.

Enroll from webcam:

```powershell
python scripts\camera_object_test.py --encoder openclip --vector-backend faiss --db data\camera_db --segmenter box enroll --label "my_matcha_cup" --category-prompts "cup,mug"
```

Hold the object in view and press Space once per angle. The enroll window stays
open until you press `q`. Each Space press immediately detects the category,
extracts the selected object, generates four variants, embeds them, and appends
four vectors to the same object in FAISS/SQLite.

By default, each camera run saves debug artifacts under `data\camera_debug`:

- captured frame;
- frame with detected bbox overlay;
- candidate crops;
- masks;
- generated variants used for embedding.

Use `--debug-dir path\to\dir` to change the location, or `--no-save-debug` to
disable this.

Search from webcam:

```powershell
python scripts\camera_object_test.py --encoder openclip --vector-backend faiss --db data\camera_db --segmenter box search --category-prompts "cup,mug" --target-label "my_matcha_cup" --k 5 --min-similarity 0.85 --min-valid-neighbors 1 --min-votes 1
```

Hold the scene in view and press Space to search the current frame. The search
window stays open until you press `q`, so you can scan repeatedly. If several
cups are visible, YOLO-World returns several candidates; each candidate is
segmented and searched against the personal embedding DB. The script prints
every candidate and then the best requested-object match for each Space press.

For SAM:

```powershell
python scripts\camera_object_test.py --encoder openclip --vector-backend faiss --db data\camera_db --segmenter sam --sam-checkpoint path\to\sam_vit_b.pth enroll --label "my_matcha_cup" --category-prompts "cup,mug"
```

Use `--segmenter box` first to verify camera, YOLO-World, OpenCLIP, and FAISS
are working before adding SAM checkpoints.
