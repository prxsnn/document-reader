# How this project was evaluated

Read this before an interview. Every number comes from `results/`, and the checks here from `scripts/14_leakage_checks.py`.

## The answer in one minute

> I don't only ask how well the model reads. I ask which values may skip a person, and how many of those are wrong. I have four groups of documents: 200 to train, 100 to set the
> limits, 140 with known forms to test, and 201 with forms the training never saw. On the known forms, 85% of the header values pass and 4 of 1,011 are wrong.
> Then I attacked my own result. I looked for shared contracts, tested names the model had never seen, and divided the documents 1,000 other ways. That showed a real
> weakness: 97 documents were too few to set a limit reliably. So I confirmed the limits on all 231 documents that no model was trained on: 4 of 1,754 wrong.

## 1. Preparing the data

| Step | What was wrong | What I did | Effect |
| --- | --- | --- | --- |
| Dates | The scanner cut 15% of the date labels in half | Joined by a rule on the printed text, no model involved | On the benchmark's own test 64.5 becomes 69.6. Both are reported |
| Order of the words | In the scanner's order only 52% of the invoice lines stand together | Sorted into rows by height | 99.7% stand together |
| Words | The benchmark has a scanner's words, the service reads the PDF's own | Labels carried over to the PDF's words, three more training rounds | Header fields 91% before, 94% after |
| Labels | 10 header values of the known test forms have no label, because the scanner misread the spot | Left out and counted openly | 1,196 values can be judged |

## 2. The split

641 documents. **By form, not at random**, because the question is what happens when a new station sends an invoice.

| Part | Documents | Used for |
| --- | ---: | --- |
| Training | 200 | Both models |
| Limits | 100, of which 97 have text in the PDF | How sure is sure enough, and the limit of the guard |
| Test, known forms | 140, of which 134 have text | Final numbers |
| Test, new forms | 201, of which 181 have text | What happens with a form that training never saw |

**Why not the benchmark's own split?** It has a test for "unseen" forms, but 91% of those documents share a form with a training document, because many stations use the same billing program.
I report the benchmark's split only for the comparison with published models.

**Why not cross-validation?** Training takes half an hour on a CPU for one model and a GPU session for the other. So the training part is fixed, and I repeated the cheap part, the choice of the limits, 1,000 times.

## 3. Leakage: what could go wrong, and what I found

| Risk | Check | Found | Without it |
| --- | --- | --- | --- |
| The same contract in training and test | Contract numbers compared | 2 of 140 documents | see next row |
| Almost the same document | At least 60% of all runs of four words in common | 24 of 140, the same station's printed terms | Without both kinds: 83.5% pass, 4 of 797 wrong |
| Names learned by heart | Names and addresses that stood in training, against those that never did | 96.6% against 92.3% read right | New names: 69% pass instead of 84%, 1 of 180 wrong |
| A rule written after seeing the test | Everything again without that rule | No difference with both readers | 84.6% pass, 4 of 1,012 wrong |
| Limits set on training documents | Done on purpose, layout model alone | Passes **fewer**: 24% instead of 40% | See the note below |
| Qwen saw these public files before | Cannot be checked | As published it reads 66% of the header fields, after training 95% | Stays open |

**A surprise.** I expected limits from training documents to look too good. The opposite happened: the model is so sure of what it has learned that even its few mistakes there look certain, so
the limit had to be stricter. It is wrong either way, because the sureness on training documents says nothing about new ones.

**The honest weak spot** is names. The model knows many of them. For a new advertiser, more values go to a person. The share of wrong values stays low.

## 4. Metrics, and why these

- **Share that passes, and wrong among them.** This is what the finance team buys. Accuracy hides which values are wrong.
- **Highest true error rate that fits the result** (Clopper-Pearson, 95%). 0 or 3 mistakes don't mean 0%. The usual formula fails with so few mistakes.
- **F1 for reading**, separately for header fields and whole lines. Accuracy would count the many empty fields.
- **By document, not only by value.** Values of one document are not independent. With documents drawn again, 80 to 89% pass, and 0 to 1.0% of them are wrong. 3 of 134 documents have a wrong value that passed, which
  fits up to 5.7% of all documents.

**Compared with:** the layout model alone (40% pass), the vision model alone (none), the model before training, and published models on the benchmark's own test.

## 5. Challenge, fix, effect

| Challenge | Fix | Effect |
| --- | --- | --- |
| The benchmark's "unseen" forms were not unseen | My own split by form | Header fields on new forms fell from 94% to 32%. That was the real problem |
| New forms are read wrong with high sureness | A guard that recognises forms | Numbers on new forms: 1 in 5 of those that pass was wrong. With the guard almost none pass |
| No limit could be proved on real PDFs | Sideways pages, word cuts and commas repaired, trained on both kinds of words | From nothing to 92% of the numbers |
| Names never passed | A second reader that sees the picture, and both must agree | From 0% to 78%, 1 of 525 wrong |
| **97 documents set the limits, which left them to luck** | The same limits confirmed on all 231 documents that no model was trained on | 4 of 1,754 wrong. See below |

**The last one in detail.** I drew 97 other documents from the 231 and set the limits again, 1,000 times. In only 58% of the cases a limit for the numbers could be proved at all. One bad document near the top is enough to block it.
So how much passes depended on which documents I had. The errors never did.

| Documents that set the limits | A limit for numbers can be proved | Pass on the rest, mean (95% range) | Wrong among them |
| ---: | ---: | ---: | ---: |
| 97 | 58% of 1,000 divisions | 67% (41 to 88) | 0.3% |
| 130 | 91% | 75% (44 to 88) | 0.4% |
| 160 | all | 76% (67 to 90) | 0.4% |
| 200 | all | 80% (72 to 91) | 0.4% |

The limits in the service did not change. Now 231 documents stand behind them: numbers 3 of 847 wrong (at most 0.9%), names and addresses 1 of 907 (at most 0.5%). **For another kind of document I would now ask for 160 to 200 labelled
documents for the limits, not 100.**

**Forms that differ a little.** The guard compares a page with the forms from training. Without the guard:

| Likeness to the nearest known form | Documents | Wrong among those that pass |
| --- | ---: | ---: |
| Clearly known, over 0.65 | 107 | 3 of 872 (0.3%) |
| Just above the guard's limit, 0.57 to 0.65 | 20 | 1 of 143 (0.7%) |
| Just below, 0.30 to 0.57 | 31 | 9 of 188 (4.8%) |
| Clearly new | 157 | 14 of 557 (2.5%) |

So the guard's limit stands in the right place: errors jump just below it.

## 6. What this does not prove

- Nothing about other documents than TV ad invoices and contracts in English.
- One training run per model for the main result. The benchmark's test has three (64.6, 63.5 and 65.4).
- The 231 documents include the 97 that set the limits, so 4 of 1,754 is a confirmation, not a fresh test. The fresh test is 4 of 1,011.
- Whole invoice lines have no limit. Too many of their labels are missing or wrong to prove one. They always go to a person.

## 7. Questions to expect

**Why was your evaluation right, and not only good-looking?**
Four groups with one job each, limits fixed before the test, and then I tried to break it: shared contracts, known names, other divisions, a mistake on purpose. One of these found a real weakness.

**Your headline is 85%, but other divisions average 67%. Did you pick a lucky one?**
I did not pick it, it was the first and only split. But it was on the lucky side, yes. 97 documents are too few for the limit. With 160 or more, a limit can be proved every time. The errors stay at 0.3 to 0.4% in all cases, and that is the promise.

**Why is a random split wrong here?**
Documents of the same station look alike. A random split puts the same form on both sides, and the test only shows that the model learned that form.

**Test documents share advertisers with training. Is that leakage?**
In part. In use, the same advertisers come back too, so I keep them in, and report new names apart: 69% pass and 1 of 180 is wrong.

**Why 1%, and why 95%?**
Both are choices for a finance team, and settings. With 5% allowed, an early version passed 93% of the values with 4.7% wrong, and nobody would sign that.

**Why not take the limit with the best result?**
Then I would find one that looks good by luck. I go from strict to loose and stop at the first failure.

**What would you do with one more week?**
Correct the labels of the invoice lines by hand, so that a limit for lines can be tested, and collect documents of a new station.

## 8. Do it again

```bash
python scripts/11_pdf_words.py read models/small-pdf valid     # also: train, test, new
python scripts/14_leakage_checks.py models/small-pdf           # about 1 minute
```
The readings of the vision model (`results/pages-after.jsonl`) contain text of the benchmark, so they are not published. `notebooks/train_on_colab.ipynb` makes them.
