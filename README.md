# Document reader

A model reads invoices and is right 95% of the time. Which 5% is wrong? Nobody knows, so a person still checks everything.
This reader decides **which values can skip the person**, and notices when it meets a form it does not know.

**Try it:** [the demo on Hugging Face](https://huggingface.co/spaces/prxsxnn/document-reader), with three made-up invoices. Signed in to Hugging Face, you get GPU time for your own file.

**Results on real invoices and contracts for TV advertising**

- **Known forms.** **85%** of all header values pass without a person, and 4 of those 1,011 differ from the labels (0.4%). In 2 of the 4 the invoice is right
  and the label is missing. Checked again on all 231 documents that no model was trained on: 4 of 1,754.
- **Two readers.** A small layout model reads words and places. A fine-tuned Qwen3-VL-2B looks at the picture. Alone, the first may pass only 40% of the
  values, and the second none. What both agree on is safe enough to pass.
- **New forms.** The layout model alone would pass 80% of the numbers there, and **1 in 5 of those is wrong**. With both readers it is 1 in 38. That is still too many, so
  a guard that recognises forms sends new ones to a person.
- **Benchmark.** 64.5 on Google's hard test for this data. LayoutLMv2, a much larger layout model, has 46.3.
- **Learning a new form.** 10 corrected documents and 90 seconds on a CPU lift header fields from 62% to 93%.

![What skips a person](results/figures/passing.png)

## How it works

```mermaid
flowchart LR
    D[PDF] --> W[Words and<br/>their places] --> R[Layout model<br/>names each word]
    D --> I[Picture] --> Q[Vision model<br/>writes the fields]
    R --> C[Compare]
    Q --> C
    C --> G{A form<br/>we know?}
    G -->|no| P[Review desk:<br/>a person looks]
    G -->|yes| V{Possible value?<br/>Lines add up?<br/>Sure enough?}
    V -->|no| P
    V -->|yes| B[Passes]
    B -.->|random 2%| P
    P -.->|corrections| T[Next training]
```

1. **Read.** A small transformer (23 million weights) sees each word and its place on the page. It names the field and says where a new
   invoice line starts. It was trained here, on a CPU, with 200 documents.
2. **Read again.** Qwen3-VL-2B, fine-tuned with LoRA on the same 200 documents, sees the picture and writes the fields. A value that is not printed on the page
   counts half. Agreement makes a value surer, a difference sends it to a person. Without a GPU, the first reader works alone with its own stricter limits.
3. **Recognise the form.** The words printed on the form and their places are compared with the training documents. An unknown form goes to a person.
4. **Decide.** Almost 100 other documents set how sure the reader must be, so that at most 1% of what passes is wrong, with 95% confidence.
5. **Check.** A missing total, a date like 20/12/20, or lines that do not add up always go to a person.
6. **Learn.** A person sees the page with a box around the value and the reason. Corrections are kept for the next training.

The vision model was trained on a free GPU with [`train_on_colab.ipynb`](notebooks/train_on_colab.ipynb): 516 pages, three rounds, 387 steps.

![The demo: the total does not match the lines, so a person looks](results/figures/demo.png)

The document in the picture is made up.

## Results

### Reading

F1 on documents the models never saw, read from the original PDFs like the service does. A line counts only if all its fields are right.

| | Known forms (134), header | Known, whole lines | New forms (181), header | New, whole lines |
| --- | ---: | ---: | ---: | ---: |
| Layout model, 23 million weights | 93.9% | 75.7% | 55.9% | 6.3% |
| Vision model, 2 billion weights | 96.4% | 81.9% | **84.2%** | **23.8%** |
| **Both** | 96.3% | **86.1%** | 81.1% | 12.2% |

On forms they know, both read about equally well, and together they get more lines right. On new forms the picture helps a lot: the layout model has learned places, the vision model
has learned what an invoice looks like.

**What the training did.** Before it, Qwen3-VL-2B found the header fields but no usable lines. The same 80 documents, all pages:

| Qwen3-VL-2B | Known forms (40), header | Known, whole lines | New forms (40), header | New, whole lines |
| --- | ---: | ---: | ---: | ---: |
| As published | 65.8% | 0.0% | 64.1% | 2.5% |
| Fine-tuned | 95.0% | 71.0% | 81.3% | 20.6% |

**PDFs without text.** 26 of the 341 test documents are pictures only, and only the vision model can read those: 65% of the header fields on the 6 known forms and 70% on the 20 new ones.
They all go to a person.

With the words of the benchmark's scanner instead of the PDF's own, the layout model has 95.8% (94.6 to 96.8) of the header fields and 81.7% (77.2 to 85.6) of the lines on 140 known forms.

### Against published models

On the benchmark's hard test, with its own labels and its own program, trained on 200 documents:

| Model | F1 (micro) |
| --- | ---: |
| LayoutLM / LayoutLMv2 / LayoutLMv3 | 44.2 / 46.3 / 44.4 |
| FormNet | 42.9 |
| **This reader, 23 million weights** | **64.5** |
| LMDX with PaLM 2-S, a large language model | 78.4 |

All are means of three splits, 153 to 159 test documents each. Mine are 64.6, 63.5 and 65.4. Published numbers are from
[Google's LMDX paper](https://arxiv.org/abs/2309.10952). Most of this test is not as new as it sounds, see [`DECISIONS.md`](DECISIONS.md), entry 8.

### What may skip a person

On original PDFs, with at most 1% errors allowed. The limits were set on 97 other documents, separately for one reader and for two.

| Known forms, with guard | Pass without a person | Wrong among them | True error rate is at most |
| --- | ---: | ---: | ---: |
| Numbers, dates, totals: layout model | 91.6% | 3 of 482 | 1.6% |
| Numbers, dates, totals: **both** | **92.4%** | **3 of 486** | 1.6% |
| Names and addresses: layout model | 0% | | |
| Names and addresses: **both** | **78.4%** | **1 of 525** | 0.9% |

| New forms, numbers, dates, totals | Pass without a person | Wrong among them |
| --- | ---: | ---: |
| Layout model, no guard | 79.9% | 112 of 556 (20%) |
| Both, no guard | 66.2% | 12 of 462 (2.6%) |
| Both, with guard | 0.4% | 0 of 3 |

- **The vision model alone may pass nothing.** It is right more often, but some of its mistakes are very sure, so no limit could be proved at 1%. The gain comes from comparing two readers that
  fail in different ways.
- Invoice lines always go to a person. At 1% no limit could be proved for them, also not with both.
- 10 header values on known forms and 26 on new ones are left out. Their label is missing because the scanner misread the spot.
- The guard refuses 6% of the known forms. That is the price.
- The new forms were chosen by the same kind of likeness that the guard uses. An independent check: it refused all 1,915 registration forms of the same benchmark.

### Is it luck, or leakage?

I tried to break this result. Only 2 of 140 test documents share a contract with training. For names that training never saw, 69% pass instead of 84%, with 1 of 180 wrong.

Dividing the documents 1,000 other ways showed a weakness: **97 documents are too few to set the limits.** In 42% of the divisions no limit for the numbers could be proved, so on average only 67% passed. The errors stayed at 0.3%.
With 160 or more documents a limit could always be proved. So the limits were confirmed on all 231 documents that no model was trained on: 3 of 847 numbers and 1 of 907 names and addresses are wrong.

[`docs/EVALUATION.md`](docs/EVALUATION.md) has every check, with the splits, the reasons and the questions to expect.

### Learning a new form

![Learning a new form](results/figures/learning.png)

The largest new form, 50 test documents, words from the scanner. On known forms, whole lines lose 3 to 7 points when a new form is added, so the limits must be set again after each training.

### Speed

0.12 seconds a page on 4 CPU cores, including the PDF, for the layout model. The vision model needs a GPU. The first live reading of a one-page example took 14 seconds with both readers,
including the wait for a shared GPU. That is one run, not a measured speed.

## Run it

Python 3.12 or newer. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,demo]"
pytest              # 68 tests, a few seconds
python app.py       # the demo, on http://localhost:7860
```

The demo needs the trained model in `models/small`. Download `models-small.zip` from the releases of this repository and unpack it here, or train it: [`docs/DATA.md`](docs/DATA.md).

**As a service:** `uvicorn document_reader.app:from_environment --factory --env-file .env` (copy `.env.example` to `.env` first)

**With Docker:** `docker build -t document-reader .` then `docker run -p 8000:8000 -v reader:/state -v ./models:/app/models --env-file .env document-reader`

**Online for free:** [`docs/DEPLOY.md`](docs/DEPLOY.md) puts the demo on a Hugging Face Space.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /documents` | Send a PDF. Returns every value, how sure, and whether it passed |
| `GET /documents/{id}` | The same document later, with corrections |
| `GET /documents/{id}/pages/{n}.png` | A page, upright, to draw the boxes on |
| `GET /queue` | Values that wait for a person, the least sure first, each with a reason |
| `POST /values/{id}` | Confirm or correct a value. The first person to answer wins |
| `GET /health`, `GET /metrics` | Health check, Prometheus metrics |

Callers send `Authorization: Bearer <key>`. Full reference at `/docs`.

## Limits

- **One kind of document.** TV ad invoices and contracts, in English. Another kind needs its own labels: about 200 documents to train and 160 to 200 for the limits.
- **The promise is for forms like those it was measured on.** A known form that changes a little can get past the guard. Near the guard's limit, 1 of 143 passed values was wrong.
- **It trusts the PDF's text.** One of the three wrong values is a digit that is missing in the PDF's own text layer.
- **Values of one document are not independent,** so the 95% is approximate. Counted by document, 3 of 134 have a wrong value that passed. The random 2% that a person sees anyway is there to measure the real error.
- **New forms were chosen by similarity,** so most are clearly different. 31 test documents lie just below the guard's limit. Without the guard, 9 of 188 passed values there would be wrong.
- **The rule for missing and impossible values came last.** I added it after seeing such mistakes in both the validation and the test documents. With both readers it changes nothing: without it, 84.6% pass and 4 of 1,012 are wrong.
- **Pictures without text** are read by the vision model only, less well, and never pass.
- **The numbers come from pages that the vision model read on a Colab GPU.** They went through the service's own code: 207 of 207 values were the same as in the experiment. The live page gives the
  same result on the made-up example as a run on a CPU, but the real test documents were not sent through it.
- **One server process** with SQLite. Many people at the desk need Postgres.

## Files

```
src/document_reader/   the reader, the guard, the approval rule, the desk and the service
app.py                 the demo
examples/              three made-up documents
notebooks/             fine-tuning of the vision model on a free GPU
scripts/               numbered experiments, 00 to 14
results/               every number and chart in this file
tests/                 68 tests
docs/                  study guide, evaluation, interview questions, data and deployment
```

Data: [VRDU](https://github.com/google-research-datasets/vrdu) by Google. It names no licence, so nothing of it is in this repository. A script downloads it.

Built with an AI assistant. [`DECISIONS.md`](DECISIONS.md) records each choice and the experiment behind it.
