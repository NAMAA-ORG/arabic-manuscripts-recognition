# Experiment plan: read one manuscript from a few pages

**Goal.** Given K transcribed pages of one manuscript (makhtotah), read the rest of it. Full page
image in, text out, no segmentation. Find the smallest K that is good enough.
**Proposed target (to agree on):** CER ≤ 10% with K ≤ 10 pages.

## 1. Main recommendation

1. **Measure per manuscript, not on a mix.** Today we train on all groups together and score on 10 mixed
   pages, which cannot tell us how many pages one manuscript needs.
2. **Train in two stages:** a base model on many *other* Arabic manuscripts, then a small LoRA on K pages
   of the target.
3. **Fix labels and images first.** Some transcriptions do not match the page (section 2).

## 2. What we found in our data (128 pages)

| Group | Script | Pages | Image size (median) | Text vs image* | Gemma-4-E4B CER** |
|---|---|---|---|---|---|
| Khloud | Naskh, vocalized | 30 | **0.4 MP** | ~0% off | 0.39 |
| Muhammed-Ragab | Naskh, vocalized | 30 | 1.9 MP | ~1% off | 0.46 |
| Israa | Naskh | 29 | **0.5 MP** | **7–17% off** | 0.45 |
| Karim | **Maghrebi** | 30 | 1.4 MP | looks close, not measured | 0.60 |
| Serry | **Maghrebi** | 9 | 1.2 MP | ~1% off | 0.62 |

\* Rough: one reader, the first lines of 1 page per group (2 for Israa), ignoring punctuation and hamza.
\** Zero-shot, letters only (no punctuation, digits, hamza), on the 48 usable benchmark pages.

- **Israa's text seems to come from a printed edition.** Page 131 says «كنت يوما امشي على ساحل البحر»; the label says
  «بينما أنا أسير على شاطئ البحر». This teaches the model to invent text, and limits the CER we can reach.
- **`Muhammed-Ragab/page_0017` is rotated 90°** and is 1 of the 10 validation pages. No model gets below 0.68 on it.
- **Qari is better than we reported.** All 49 outputs contain HTML tags, which count as errors. Letters only, its CER
  goes from 0.77 to **0.58**, second after Gemma (0.53).
- **Maghrebi is much harder** than Naskh for our best models (Gemma: about 0.61 vs 0.39–0.46), so report it separately.

## 3. What others found

| Finding | Evidence | For us |
|---|---|---|
| Few pages can be enough | Maghribi manuscripts: average CER 21% → 10% with 5 pages, 7.7% with ~10 ([2211.16147][1]) | The base had already learned the same script. It reads lines, not pages |
| Train the vision encoder too | Same data: CER 0.16 with it frozen, 0.10 trained ([Baseer, NAKBA 2026 winner][2]) | Our LoRA freezes it |
| Start from a handwriting model | [Ketaba-OCR][3] (NAMAA members) beat general VLMs | Use as a starting point |
| Modern handwriting does not help | KHATT warm-up: no gain or slightly worse ([2608.22316][4]) | Pre-train on historical pages only |
| Cleaning images can hurt | Sharpening helped; most other operations hurt ([2608.22366][5]) | No binarization or denoising |
| Examples in the prompt: mixed | Helps on Latin scripts, mostly by 2–4 examples ([2609.37195][6]); little gain on Arabic manuscripts, and Qari got worse ([ATHAAR][7]) | Cheap baseline, not the main plan |

We found no published result for our exact case (Arabic, full page, VLM, few pages), so these numbers are a
guide, not a promise.

## 4. Data changes before training

**Images**
- Rotate `page_0017`. Add an orientation check to `create_dataset.py`.
- Re-render Khloud and the 20 new Israa pages from the PDFs, long side ~2000 px. If the PDF has no more detail, upscale.
- Try sharpening as one experiment. Training augmentation: small rotation (±2°), brightness, blur, scale. No flips.

**Text**
- Rule for everyone: **write what is on the page**, not the printed edition. Correct Israa's pages first.
- Remove what is not on the page: `...` between verses, `«١»` footnotes, brackets, added punctuation.
- Train on normalized text without diacritics for now (only some groups have them).
- Keep real line breaks where we have them (Khloud, Muhammed-Ragab) and test if they help.

**Scoring**
- Report two CERs: strict (current) and **letters only**. Strip HTML/Markdown first.
- Always report loops and predicted/true length next to CER.

**Extra full-page data for the base model**

| Dataset | Use | Note |
|---|---|---|
| [RASAM 1 + 2][8] | ~300 + 250 **Maghrebi** pages, closest to Karim and Serry | Apache 2.0. RASAM 2 is partly transcribed: keep complete pages only |
| [Muharaf pages][9] | 1,216 pages | License unclear (MIT on this copy, non-commercial elsewhere) |
| [AraMS-28k][10] | 14 books, Naskh / Ruq'ah / Maghrebi | Non-commercial. Keep only books with every line transcribed |

Skip `hastyle/arabic-manuscript-ocr`: the sources we opened are printed books, not manuscripts.

## 5. Models

Run all four zero-shot on the new test pages, then keep the best two.

| Model | Why | Watch out |
|---|---|---|
| `google/gemma-4-E4B-it` | Our best so far; code already works | Looped after our first LoRA |
| `SalahALHaismawi/Nuqta-Arabic-OCR-4B` | Full-page Arabic OCR on Qwen3.5-4B, trained against loops, Apache 2.0 | Not tested on manuscripts; check LoRA and fp16 on T4 |
| `sherif1313/Arabic-English-handwritten-OCR-v3` | Arabic handwriting, trained on Muharaf; base of Ketaba | Check full-page quality |
| `Misraj/Baseer__Nakba` | NAKBA 2026 winner | Trained on lines; non-commercial |

Not now: Qwen3-VL (loops on 9–16 of 49 pages) and line-based models (they need segmentation).

## 6. Experiments

**Split per manuscript:** 10 fixed test pages + a pool of 20 to draw K from. Never pre-train on the target manuscript.
- **Muhammed-Ragab:** tune settings here only.
- **Khloud (Naskh) and Karim (Maghrebi):** report results here.
- **Israa:** join after label correction. **Serry:** needs ~20 more pages to be a target.

| # | Question | Runs | Continue if |
|---|---|---|---|
| E0 | Are data and scoring right? | Fix section 4, re-score old outputs | Two people agree on a sample of pages |
| E1 | Best starting model? | 4 models zero-shot, plus 1–3 example pages in the prompt | Keep best 2 |
| E2 | How many pages are needed? | LoRA with K = 1, 3, 5, 10, 20 | CER falls as K grows |
| E3 | Does a manuscript base model help? | Pre-train on section 4 data, repeat E2 | Same CER with fewer pages. **Most important test** |
| E4 | Which training choices matter? | Vision encoder on/off, image size, sharpening, line breaks | Change one thing at a time |
| E5 | Can unlabeled pages help? | Model reads the rest of the book, we correct the worst pages, retrain | Beats the same K without it |

Start small: E2 with K = 5 and 20 on Khloud and Karim (4 runs). Use 3 different random page choices for final numbers,
because with few pages the choice of pages matters.

## 7. What the training code needs

- `--target <manuscript> --k <pages> --seed <n>`, with the page list saved for each run.
- `--init_adapter` to start from the base model of E3.
- Optional LoRA on the vision encoder with a ~10× smaller learning rate.
- A fixed number of **steps**, not epochs (1 page and 20 pages must get comparable training).
- Choose the checkpoint by CER and loops, not only by validation loss.
- One results table for all runs, and the curve **CER vs K** per manuscript. That curve is our answer.

## 8. Decisions for the team

1. Is CER ≤ 10% with ≤ 10 pages the right target?
2. Can we use non-commercial data and models?
3. Who corrects Israa's transcriptions, and do we still have the original PDFs?

[1]: https://arxiv.org/abs/2211.16147
[2]: https://aclanthology.org/2026.nakbanlp-1.27.pdf
[3]: https://aclanthology.org/2026.nakbanlp-1.21.pdf
[4]: https://arxiv.org/abs/2608.22316
[5]: https://arxiv.org/abs/2608.22366
[6]: https://arxiv.org/abs/2609.37195
[7]: https://arxiv.org/abs/2611.08091
[8]: https://github.com/calfa-co/rasam-dataset
[9]: https://huggingface.co/datasets/TheRealOKAI/muharaf-public-pages
[10]: https://arxiv.org/abs/2608.26921
