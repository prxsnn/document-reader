# Fetch the data and rebuild the results

```bash
pip install -e ".[dev,experiments]"
python scripts/00_data.py          # 640 PDFs with their labels
python scripts/01_new_forms.py     # groups the forms and makes the harder test
```

| Script | What it does | Time on 4 cores |
| --- | --- | --- |
| `02_train_small.py forms 200 0 10 [move]` | Trains the small reader | 30 minutes |
| `03_read_small.py forms 200 0 [move]` | Reads the test documents | 3 minutes |
| `04_official_score.py` | The benchmark's own program and labels. Train and read `unk 200` with seeds 0, 1 and 2 first | 1 minute |
| `05_train_vision.py` | Fine-tunes the vision model | needs a GPU |
| `06_read_vision.py` | Reads the pages with it | needs a GPU |
| `07_compare.py` | F1, ranges, and what may pass, for every reader | 3 minutes |
| `08_guard.py "small, moved pages" models/small-move-forms-200-0` | Tests the guard | 1 minute |
| `09_new_form.py small-move 0 1 3 5 10 20` | How many corrected documents a new form needs | 10 minutes |
| `10_learn_pdf_words.py models/small-move-forms-200-0 models/small-pdf` | Teaches the reader the PDF's own words | 15 minutes |
| `11_pdf_words.py read models/small-pdf valid` (then `test`, `new`) | Reads the original PDFs like the service does | 3 minutes |
| `11_pdf_words.py compare models/small-pdf` | What may pass on PDFs. Writes `forms.json` and `limits.json` for the service | 1 minute |
| `11_pdf_words.py vision models/small-pdf` (then `both`) | The same for the vision model, and for both. Writes `limits-with-vision.json` | 1 minute |
| `12_figures.py` | Charts | seconds |
| `13_saved_examples.py` | The vision model reads the made-up examples once, for visitors without GPU time | 5 minutes on a CPU |
| `14_leakage_checks.py models/small-pdf` | Do the results hold without shared documents, for new names, and with other documents for the limits? | a few minutes |
| `15_more_metrics.py models/small-pdf` | Calibration, how good the order is, and the rules for blanks | 1 minute |
| `16_hard_questions.py models/small-pdf` | What each part of the rule adds, whole documents, line amounts, forms | 1 minute |
| `17_simple_baseline.py models/small-pdf` | Templates without learning, for comparison | 1 minute |
| `18_free_gpu_answers.py` | One larger model against the pair, and the second training | 1 minute |

With a GPU, scripts 05 and 06 run in [`notebooks/train_on_colab.ipynb`](../notebooks/train_on_colab.ipynb). A second notebook,
[`open_questions_on_a_free_gpu.ipynb`](../notebooks/open_questions_on_a_free_gpu.ipynb), trains a larger model to compare it with the
pair, shows examples to an untrained one, and trains once more with other forms kept away. It takes about 12 hours on Kaggle.

Scripts 14 to 18 need the readings of script 11 (for `train` too) and `results/pages-after.jsonl`, script 18 also the pages of the second notebook. These hold text of the benchmark's documents, so they stay on
your computer. For the second choice of forms, add `forms2` at the end of scripts 10 and 11.

The benchmark's scoring files for script 04 are in
[google-research/vrdu](https://github.com/google-research/google-research/tree/master/vrdu). Script 08 also wants the folder `registration-form` of the
data; without it, that check is skipped.

The service and the demo read `models/small`. Copy `models/small-pdf` there after script 11.

## Sources

| Source | Used for | Licence |
| --- | --- | --- |
| [VRDU](https://github.com/google-research-datasets/vrdu) | 641 ad-buy forms and 1,915 registration forms with labels | none stated, so nothing of it is in this repository |
| [MiniLM-L6-H384](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased) | Start of the small reader | MIT |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Start of the vision model | Apache-2.0 |

The files in `examples/` are drawn by `scripts/make_examples.py`. All names and numbers in them are invented.
