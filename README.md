# Document reader

A model reads invoices and is right 95% of the time. Which 5% is wrong? Nobody knows, so a person still checks everything.
This reader decides **which values can skip the person**, and notices when it meets a form it does not know.

**Try it:** [the demo on Hugging Face](https://huggingface.co/spaces/prxsxnn/document-reader), with three made-up invoices. Signed in to Hugging Face, you get GPU time for your own file.

**Results on real invoices and contracts for TV advertising**

- **Known forms.** **83%** of all header values pass without a person, and 3 of those 989 differ from the labels (0.3%). On the original pages all three are right: two dates
  have no label, and one label stops in the middle of an address. Checked again on all 231 documents that no model was trained on: 3 of 1,716. (The scanner had cut 15% of the date labels in half, like `09/15/`.
  A rule joined them before any training. With the labels exactly as published, 41 of the 989 differ, 38 of them such half dates.)
- **The money.** In 76% of the documents the contract number, both dates and the total pass. In 42% all line amounts pass too, because they add up to the total.
- **No document is finished without a person yet.** The program names and dates inside the invoice lines are always checked.
- **Two readers.** A small layout model reads words and places. A fine-tuned Qwen3-VL-2B looks at the picture. Alone, each may pass only 40% of the
  values: numbers, but no names. What both agree on is safe enough to pass. A vision model of twice the size, alone, also stops at 40%.
- **A weak spot: the proof needs more documents.** I trained everything a second time with other forms kept away. The reading was about as good, but 1% **could not be proved**, so nothing would pass there.
  About 100 documents to set the limits are too few, see [below](#is-it-luck-or-leakage).
- **New forms.** The layout model alone would pass 73% of the numbers there, and **1 in 5 of those is wrong**. With both readers it is 1 in 34. That is still too many, so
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
    G -->|yes| V{Both agree?<br/>Possible value?<br/>Lines add up?<br/>Sure enough?}
    V -->|no| P
    V -->|yes| B[Passes]
    B -.->|random 2%| P
    P -.->|corrections| T[Next training]
```

1. **Read.** A small transformer (23 million weights) sees each word and its place on the page. It names the field and says where a new
   invoice line starts. It was trained here, on a CPU, with 200 documents.
2. **Read again.** Qwen3-VL-2B, fine-tuned with LoRA on the same 200 documents, sees the picture and writes the fields. A value that is not printed on the page
   counts half. Agreement makes a value surer, a difference always sends it to a person. Without a GPU, the first reader works alone with its own limits.
3. **Recognise the form.** The words printed on the form and their places are compared with the training documents. An unknown form goes to a person.
4. **Decide.** Almost 100 other documents set how sure the reader must be, so that at most 1% of what passes is wrong, with 95% confidence.
5. **Check.** A missing total, a date like 20/12/20, or lines that do not add up always go to a person. Two or more line amounts that do add up to the total pass:
   a wrong one would break the sum.
6. **Learn.** A person sees the page with a box around the value and the reason. Corrections are kept for the next training.

The vision model was trained on a free GPU with [`train_on_colab.ipynb`](notebooks/train_on_colab.ipynb): 516 pages, three rounds, 387 steps.

![The demo: the total does not match the lines, so a person looks](results/figures/demo.png)

The document in the picture is made up.

## Results

### Reading

F1 on documents the models never saw, read from the original PDFs like the service does. A line counts only if all its fields are right.

| | Known forms (134), header | Known, whole lines | New forms (181), header | New, whole lines |
| --- | ---: | ---: | ---: | ---: |
| Templates, no learning | 87.5% | not tried | 29.4% | not tried |
| Layout model, 23 million weights | 93.9% | 75.7% | 55.9% | 6.3% |
| Vision model, 2 billion weights | 96.4% | 81.9% | **84.2%** | **23.8%** |
| **Both** | 96.3% | **86.1%** | 81.1% | 12.2% |

The templates are the simple way: find the most similar training documents and copy from the same places and after the same printed words. On forms they know, that already goes far.
On forms they know, both models read about equally well, and together they get more lines right. On new forms the picture helps a lot: the layout model has learned places, the vision model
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

Mine is the mean of the benchmark's three splits (64.6, 63.5 and 65.4), 153 to 159 test documents each. Published numbers are from
[Google's LMDX paper](https://arxiv.org/abs/2309.10952), which does not say how many splits it averaged. It is not a fair fight of model against model: mine was built for
this one kind of document, with rows sorted and an output that says where a line starts. The large language model is still 14 points better. Most of this test is not as new as it
sounds, see [`DECISIONS.md`](DECISIONS.md), entry 8.

### What may skip a person

On original PDFs, with at most 1% errors allowed. The limits were set on 97 other documents, separately for one reader and for two.

| Known forms, with guard | Pass without a person | Wrong among them | True error rate is at most |
| --- | ---: | ---: | ---: |
| Numbers, dates, totals: layout model | 90.1% | 3 of 474 | 1.6% |
| Numbers, dates, totals: **both** | **88.4%** | **2 of 465** | 1.3% |
| Names and addresses: layout model | 0% | | |
| Names and addresses: **both** | **78.2%** | **1 of 524** | 0.9% |
| **All header values: both** | **82.7%** | **3 of 989** | 0.8% |

| New forms, numbers, dates, totals | Pass without a person | Wrong among them |
| --- | ---: | ---: |
| Layout model, no guard | 73.0% | 97 of 508 (19%) |
| Both, no guard | 53.0% | 11 of 370 (3.0%) |
| Both, with guard | 0.4% | 0 of 3 |

- **One reader alone gets stuck at the names**, also a larger one. All of them on the same values, each with its own limits at 1%:

| Known forms, all header values | Pass | Wrong among them | Wrong among its 989 surest |
| --- | ---: | ---: | ---: |
| Layout model alone | 39.6% | 3 of 474 | 20 |
| Vision model alone, 2 billion weights | 39.9% | 3 of 477 | 9 |
| Vision model alone, **4 billion** weights | 40.1% | 2 of 480 | 6 |
| **Layout model and 2 billion (the service)** | **82.7%** | **3 of 989** | **3** |
| Layout model and 4 billion | 82.3% | 3 of 984 | |

For the 4 billion this hangs on one station name that can be read two ways. If it counts as right, that model alone passes 81%, with 9 of 971 wrong. More in [`docs/EVALUATION.md`](docs/EVALUATION.md), section 5.

- **What each step does:**

![What each step of the rule adds](results/figures/steps.png)

- Of an invoice line, only the amount can pass, and only when all amounts add up to the total. For whole lines no limit could be proved at 1%, also not with both readers.
- 10 header values on known forms and 26 on new ones are left out, because the scanner misread the spot and there is no label. Looked up on the pages, all 10 were read right.
- The guard refuses 6% of the known forms. That is the price.
- The new forms were chosen by the same kind of likeness that the guard uses. An independent check: it refused all 1,915 registration forms of the same benchmark.

### Is it luck, or leakage?

I tried to break this result.

- **Leakage.** Only 2 of 140 test documents share a contract with training. For names that training never saw, 69% pass instead of 83%, with 1 of 180 wrong.
- **A lucky division?** I divided the documents 1,000 other ways. In 42% of them no limit for the numbers could be proved, and on average only 66% passed. The cause was **one document
  whose two dates have no label**, although they stand on the page. With the three wrong labels corrected, a limit can be proved every time, and 84% pass on average (81 to 87%).
- **Other forms kept away? Here the promise fails.** I trained both models again with a second choice of forms. They read about as well: the vision model gets 96.0% of the header fields on known forms and 85.9% on new ones. But **1% could not be proved, so nothing would pass**.
  To prove 1% you need 299 values without a mistake. There were only 281 numbers that may pass, because one form prints no campaign dates. And 4 labels among the surest values are missing or cut.
  With the looser limit of 5%, 84% pass and 10 of 685 differ from the labels (1.5%). On the pages, 4 of them are not right.
- **So what is safe to say?** The 83% is the result of the split that I had fixed first. How well the models read holds on both. The proof of 1% needs 130 documents or more, with labels checked by hand, and for names perhaps more than that.
- **Are the "right" ones right?** 100 random passed values were compared with the original pages. All 100 were right.
- **More documents.** The same limits on all 231 documents that no model was trained on: 2 of 812 numbers and 1 of 904 names and addresses differ from the labels.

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
pytest              # 77 tests, a few seconds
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
| `GET /quality` | How often the approvals are wrong, from the random checks that people have answered |
| `GET /health`, `GET /metrics` | Health check, Prometheus metrics |

Callers send `Authorization: Bearer <key>`. Full reference at `/docs`.

## Limits

- **One kind of document.** TV ad invoices and contracts, in English. Another kind needs its own labels: about 200 documents to train and 100 to 200 for the limits. The labels
  for the limits must be checked by hand, because two wrong ones can block the proof.
- **The promise is for forms like those it was measured on.** A known form that changes a little can get past the guard. Near the guard's limit, 0 of 138 passed values were wrong, which
  still fits a true rate of 2%.
- **The promise is for all numbers together,** not for each field. For the total alone it is 0 wrong of 187, so at most 1.6%.
- **It trusts the PDF's text.** In one test document that text has only five of the eight digits of the contract number, and the layout model copied them. The vision model read something
  else, so a person sees it.
- **The sum cannot see a line of $0** that was missed. That happened in 1 of 58 documents.
- **Values of one document are not independent,** so the 95% is approximate. Counted by document, 2 of 134 have a passed value that differs from the label. The random 2% that a person sees
  anyway measures the real error (`GET /quality`). An error rate of 5% shows after about 400 documents. To prove 1% takes about 2,000.
- **New forms were chosen by similarity,** so most are clearly different. 31 test documents lie just below the guard's limit. Without the guard, 8 of 182 passed values there would be wrong.
- **The rule for missing and impossible values came last.** I added it after seeing such mistakes in both the validation and the test documents. With both readers it changes nothing: without it, 82.8% pass and 3 of 990 are wrong.
- **Two more rules came later still,** after a second look at the test documents: both readers must agree, and line amounts may pass when they add up. The first makes the service stricter. The second is
  arithmetic with nothing to tune. Neither has seen a fresh test. See [`DECISIONS.md`](DECISIONS.md), entries 29 to 32.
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
scripts/               numbered experiments, 00 to 17
results/               every number and chart in this file
tests/                 77 tests
docs/                  study guide, evaluation, interview questions, data and deployment
```

Data: [VRDU](https://github.com/google-research-datasets/vrdu) by Google. It names no licence, so nothing of it is in this repository. A script downloads it.

Built with an AI assistant. [`DECISIONS.md`](DECISIONS.md) records each choice and the experiment behind it.
