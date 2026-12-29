# Arabic Manuscripts Recognition (NAMAA)

OCR / handwritten text recognition for Arabic manuscripts. Annotators sample pages from
manuscript PDFs and transcribe them by hand; the pages are used to benchmark vision-language
models (VLMs) and to fine-tune them with QLoRA.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1. Sample pages | `scripts/sampler.py` | Random pages from a PDF → `page_XXXX/page.png` (2× resolution) + `annotation.txt` template |
| 2. Annotate | by hand, see `docs/annotation_guide.md` | Fill `<MAIN>` (main text) and `<HAMISH>` (margin text), then move the folder to `data/pages/<annotator>/` |
| 3. Build dataset | `scripts/create_dataset.py` | Reads `<MAIN>` from every annotation under `data/pages/`, normalizes it, writes `data/dataset_relative.csv`. Skips unfilled templates; stops if two pages have the same text |
| 4. Benchmark | `scripts/inference_multiple_vlms.py` | Zero-shot transcription with 16 VLM presets, scored by CER |
| 5. Fine-tune | `scripts/finetune_lora.py` | QLoRA on Gemma-4-E4B (4-bit), scored on the fixed validation pages |
| (quick check) | `scripts/fast_test.py` | Minimal Qwen2.5-VL-3B baseline |

```bash
pip install -r requirements.txt

python scripts/sampler.py manuscript.pdf -n 10 -o sampled_pages --seed 42
python scripts/create_dataset.py                  # after adding/editing annotations

python scripts/inference_multiple_vlms.py --list   # presets
python scripts/inference_multiple_vlms.py --preset gemma4-e4b --quant 4bit --device_map per-gpu --tag gemma4-e4b-4bit
python scripts/inference_multiple_vlms.py --compare  # CER table of all results_*.csv in the working dir

python scripts/finetune_lora.py -o lora_out
```

Defaults point to `data/dataset_relative.csv` and the repo root, so the scripts work from any
working directory. Pass `--csv` / `--root` to use another CSV or a copy of the data elsewhere
(e.g. a Kaggle dataset). Benchmark results (`results_<tag>.csv`) are written to the working directory.

The GPU scripts are built for Kaggle (2× T4, fp16, sdpa attention); see the docstrings for details.

## Data

`data/pages/<annotator>/<page>/` holds one page image plus its transcription.
`data/dataset_relative.csv` has two columns, `path` (Windows-style, relative to the repo root; the
scripts convert `\` to `/`) and `main_text` (normalized: no diacritics or tatweel, unified alef, ى→ي).

| Group | Pages |
|---|---|
| Israa_samples | 9 |
| Karim_samples | 10 |
| Khloud_Data_Samples | 10 |
| Muhammed-Ragab | 30 |
| Serry_Samples | 9 |
| **Total** | **68** |

`data/temp/` holds pages taken out of the dataset; no script reads it:

| Page | Why | To bring it back |
|---|---|---|
| `Israa_samples/page_0175` | Its transcription is a copy of `page_0174` | Transcribe the page, move it back to `data/pages/Israa_samples/`, run `create_dataset.py` |
| `Muhammed-Ragab/page_0274` | Photo of the book's spine, no text | Not needed |

### Splits (`data/splits/`)

| File | Contents | Use |
|---|---|---|
| `val.csv` | 10 pages, 2 per group | Fixed validation set. `scripts/finetune_lora.py` uses it by default (`--split fixed`), so new runs are comparable with the Oct/Nov 2026 LoRA results. |
| `benchmark_v1_49pages.csv` | The 49 pages of the first benchmark | Re-run a model on exactly the pages behind the table below: `--csv data/splits/benchmark_v1_49pages.csv`. `Israa_samples/page_0175` is now in `data/temp/`, so a re-run scores 48 of the 49 pages |

Do not add pages from `val.csv` to training, and keep it unchanged unless the whole team agrees
to start a new benchmark version.

## Results so far

Raw outputs are in `results/`. CER is computed after the same normalization on reference and
prediction (lower is better).

### Zero-shot benchmark (`data/splits/benchmark_v1_49pages.csv`, Oct 2026)

| Model | Corpus CER | Median page CER | Pages with CER > 1 (loops) |
|---|---|---|---|
| **Gemma-4-E4B (4-bit)** | **0.544** | 0.520 | 1 |
| Qwen2.5-VL-3B | 0.627 | 0.579 | 1 |
| Qwen2.5-VL-7B (4-bit) | 0.703 | 0.675 | 4 |
| Qwen3-VL-8B (4-bit) | 0.731 | 0.715 | 9 |
| Qari-OCR v0.3 (2B) | 0.771 | 0.761 | 1 |
| Qwen3-VL-4B | 0.795 | 0.735 | 16 |

Not run yet: `baseer-nakba` (historical Arabic HTR), `internvl35-4b`, `nanonets`, `dots`,
`gemma4-e2b`, `gemma4-12b`, `gemma4-26b`.

### QLoRA, Gemma-4-E4B (`data/splits/val.csv`, 10 pages)

| Run | Val CER | Base model, same pages |
|---|---|---|
| `val-lora-namaa` (22 Oct) | 1.560 (collapsed: 5/10 pages loop) | 0.553 |
| `val-lora-namaa-arasm` (3 Nov) | 0.525 | 0.553 |

The "arasm" run's training data and code are not in this repository yet. With 10 validation
pages, a ~5% difference is within noise.

`results/fast-test/` holds the early `fast_test.py` runs (Qwen2.5-VL-3B) before and after
removing the bad pages 58 and 59 of Israa_samples.

## Repository layout

```
data/
  pages/<annotator>/<page>/   page image + annotation.txt
  temp/                       pages taken out of the dataset (not read by any script)
  dataset_relative.csv        path + normalized main text (built by scripts/create_dataset.py)
  splits/                     fixed validation set, frozen benchmark page list
scripts/                      sampler, dataset builder, benchmark, fine-tuning, quick test
docs/                         annotation guide
results/                      benchmark and fine-tuning outputs
```

Result files from before the Dec 2026 restructure list image paths as `Files_demo\...`;
that folder is now `data/pages/`.
