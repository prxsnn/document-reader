# How this project was evaluated

Read this before an interview. Every number comes from `results/`. The checks here come from `scripts/14_leakage_checks.py`, `15_more_metrics.py`, `16_hard_questions.py` and `18_free_gpu_answers.py`.

## The picture to keep in mind

Airport security does not search every bag. It lets most bags through, and it must know two things: how many go through, and how many dangerous ones are among them.
This project does the same with values on an invoice.

```mermaid
flowchart LR
    A["1,196 values on 134<br/>documents of known forms"] --> B["989 pass<br/>(83%)"]
    A --> C["207 go to a person"]
    B --> D["986 are the same<br/>as the label"]
    B --> E["3 differ. On the page<br/>all 3 are right"]
```

## The answer in one minute

> I don't only ask how well the model reads. I ask which values may skip a person, and how many of those are wrong. I have four groups of documents: 200 to train, 100 to set the
> limits, 140 with known forms to test, and 201 with forms the training never saw. On the known forms, 83% of the header values pass and 3 of 989 differ from the labels.
> Then I attacked my own result. I divided the documents 1,000 other ways, and in 42% of them the 1% promise could not be proved. I looked for the reason and found one document whose
> dates had no label, although they stand on the page. So I checked the passed values that differ from the labels, and 100 random ones that don't, on the original pages. All were right.
> Last, I trained both models again with other forms kept away. They read about as well, but there the 1% could not be proved. So the reading holds, and the proof needs more documents than I had.

## 1. Preparing the data

| Step | What was wrong | What I did | Effect |
| --- | --- | --- | --- |
| Dates | The scanner cut 15% of the date labels in half | Joined by a rule on the printed text, no model involved | On the benchmark's own test 64.5 becomes 69.6. Both are reported. On my test, 41 of the 989 passed values would differ from the labels as published: the 3 below, and 38 whose label is half a date, such as `09/15/` |
| Order of the words | In the scanner's order only 52% of the invoice lines stand together | Sorted into rows by height | 99.7% stand together |
| Words | The benchmark has a scanner's words, the service reads the PDF's own | Labels carried over to the PDF's words, three more training rounds | Header fields 91% before, 94% after |
| Labels | 10 header values of the known test forms have no label, because the scanner misread the spot | Left out and counted openly. Looked up on the pages: all 10 were read right | 1,196 values can be judged. If all 10 were wrong, 1.1% of what passes would be wrong instead of 0.3% |

## 2. The split

641 documents. **By form, not at random**, because the question is what happens when a new station sends an invoice.

| Part | Documents | Used for |
| --- | ---: | --- |
| Training | 200 | Both models |
| Limits | 100, of which 97 have text in the PDF | How sure is sure enough, and the limit of the guard |
| Test, known forms | 140, of which 134 have text | Final numbers |
| Test, new forms | 201, of which 181 have text | What happens with a form that training never saw |

**How many forms are that?** 36 in total. Training, limits and the first test share the same 9 forms, and the four largest are 74% of that test. The new documents have 27 other forms, but two of them are 137 of the 201 documents.
So I also look at each form. The vision model reads 91% and 69% of the header fields of these two, and 85% of the 18 other new forms with text in the PDF. If each form counts once, the mean is 78% instead of 84%.

**Why not the benchmark's own split?** It has a test for "unseen" forms, but 91% of those documents share a form with a training document, because many stations use the same billing program.
I report the benchmark's split only for the comparison with published models.

**Why not cross-validation?** Training takes half an hour on a CPU for one model and a GPU session for the other. So the training part is fixed, and I repeated the cheap part, the choice of the limits, 1,000 times.

## 3. Leakage: what could go wrong, and what I found

| Risk | Check | Found | Without it |
| --- | --- | --- | --- |
| The same contract in training and test | Contract numbers compared | 2 of 140 documents | see next row |
| Almost the same document | At least 60% of all runs of four words in common | 24 of 140, the same station's printed terms | Without both kinds: 81.5% pass, 3 of 778 wrong |
| Names learned by heart | Names and addresses that stood in training, against those that never did | 96.6% against 92.3% read right | New names: 69% pass instead of 83%, 1 of 180 wrong |
| A rule written after seeing the test | Everything again without that rule | No difference with both readers | 82.8% pass, 3 of 990 wrong |
| The test was looked at more than once | Counted honestly, see below | Three rules came after a look at test mistakes | They make the service stricter or are plain arithmetic |
| Limits set on training documents | Done on purpose, layout model alone | Passes **fewer**: 23% instead of 40% | See the note below |
| Qwen saw these public files before | Cannot be checked | As published it reads 66% of the header fields, after training 95% | Stays open |

**A surprise.** I expected limits from training documents to look too good. The opposite happened: the model is so sure of what it has learned that even its few mistakes there look certain, so
the limit had to be stricter. It is wrong either way, because the sureness on training documents says nothing about new ones.

**The test set is no longer fresh.** I looked at mistakes in it when I wrote the rule for missing values, the rule that both readers must agree, and the rule for line amounts. No limit and no model weight was ever
chosen on it, and none of the three rules has a number that could be tuned. Still, the clean answer is: the 83% is a confirmation, and the next version needs new documents.

**The honest weak spot** is names. The model knows many of them. For a new advertiser, more values go to a person. The share of wrong values stays low.

## 4. Metrics, and why these

- **Share that passes, and wrong among them.** This is what the finance team buys. Accuracy hides which values are wrong.
- **Highest true error rate that fits the result** (Clopper-Pearson, 95%). 0 or 3 mistakes don't mean 0%. The usual formula fails with so few mistakes.
- **F1 for reading**, separately for header fields and whole lines. Accuracy would count the many empty fields.
- **By document, not only by value.** Values of one document are not independent. With documents drawn again, 78 to 87% pass, and 0 to 0.8% of them are wrong. 2 of 134 documents have a passed value that differs from
  the label, which fits up to 4.6% of all documents.

**Compared with:** the layout model alone (40% pass), the vision model alone (40%), one of twice the size alone (40%), "both agree" without any limit (see section 5), the model before training, and published models on the benchmark's own test.

### Would another metric tell another story?

The main metrics were fixed before the test. **The numbers here were added afterwards**, from the saved readings (`scripts/15_more_metrics.py`, `results/more_metrics.json`). They cover every header value that the labels can judge, before any limit.

| | Known forms (1,196) | New forms (1,603) |
| --- | ---: | ---: |
| Right without any limit | 96.3% | 79.0% |
| Calibration error (ECE, 10 bins) | 3.6 points | **17.6 points** |
| When the reader is over 90% sure: said, and really right | 99.9%, 99.5% | **99.4%, 94.5%** |
| Chance that a right value is surer than a wrong one (ROC-AUC) | 0.947 | 0.765 |
| Average error along the curve (AURC); without any order | 0.3%; 3.7% | 7.9%; 21.0% |

**Coverage and risk:** pass the surest values first, and count the errors among them.

| Values that pass | 50% | 70% | 80% | 85% | 90% | 95% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wrong, known forms | 0.2% | 0.2% | 0.2% | 0.2% | 0.6% | 1.8% | 3.7% |
| Wrong, new forms | 5.5% | 13.5% | 17.7% | 19.6% | 20.4% | 20.7% | 21.0% |

- **The limit sits in the right place.** Up to about 85% almost nothing wrong passes, and after 90% the errors rise fast. The limits came from other documents, not from this table.
- **New forms look bad, and that is the reason for a rule.** Even among the surest half, 5.5% are wrong. With the same limits, 21 of 611 values would pass wrongly (3.4%, over the promised 1%). So a new form always goes to a person.
- **The 17.6 points are mostly the harmless direction.** Of them, only 2.5 come from values over 90% sure. The rest are values where the reader is far less sure than it needs to be. The dangerous part is small and has one main cause, see
  section 5.
- **Why is ECE not the main metric?** The limits are found by counting errors above them, so "0.99" doesn't have to mean 99%. Only the order must be good. In the low range the reader is far too unsure (58% right where it says 2%), partly because impossible values are set to 0. That raises ECE and costs a look by a person, not a wrong payment.
- **Why not the area under the curve?** It averages over limits nobody would use. The finance team works at one.
- **Why not exact match per document?** One wrong field of nine would fail the whole document, although a person only looks at that field.

## 5. What does each part of the rule add?

The first thing a careful person asks: two models agree, so why do you need limits, a guard and all the rest?

![What each step of the rule adds](../results/figures/steps.png)

- **Agreement does most of the work.** Alone it takes the errors on known forms from 44 of 1,196 to 9 of 1,095.
- **Why is agreement not enough?** On new forms 65 of 870 agreed values are wrong. Both readers learned from the same forms, so there they make the same mistakes. The guard stops these.
- **What do the limits add?** On the documents that set the limits, 2 of 418 agreed names and addresses were wrong. That fits a true rate of up to 1.5%, so 1% cannot be proved. Above the limit it was 0 of 380, and that proves it. The price is 3 points
  less that passes.
- **Is the formula for two readers fair?** It takes them as independent, and they are not. With the most careful formula, where agreement only gets the lower of the two values, 79% pass on known forms instead of 83%, with the same 3
  differences. So the result does not hang on that formula.

### Is the pair better than one reader?

Let each reader choose its 989 surest values, as many as the service passes on known forms:

| | Wrong among 989 |
| --- | ---: |
| Layout model alone | 20 |
| Vision model alone | 9 |
| **Both, with the service's rules** | **3** |

**Could the surer reader decide when they differ?** On known forms they differ in 101 values. The surer one is right in 73, so without a limit 28 more wrong values would pass. In 14 cases neither is right. That is why a person always looks.

### Would one larger model do as well?

I trained Qwen3-VL with **4 billion** weights on the same 200 documents, with the same script, and gave it its own limits from the same documents. Before the run I wrote down what decides: the share of values that pass at 1%.

| Known forms, 1,196 values | Pass at 1% | Wrong among them | Pass at 2% | Wrong among them |
| --- | ---: | ---: | ---: | ---: |
| Layout model alone | 39.6% | 3 of 474 | 39.9% | 3 of 477 |
| Vision model alone, 2 billion | 39.9% | 3 of 477 | 56.9% | 3 of 680 |
| Vision model alone, 4 billion | 40.1% | 2 of 480 | 60.8% | 5 of 727 |
| **Layout model and 2 billion** | **82.7%** | **3 of 989** | 85.8% | 6 of 1,026 |
| Layout model and 4 billion | 82.3% | 3 of 984 | 86.7% | 7 of 1,037 |

- **Every single reader stops at the same place.** Its numbers can pass, its names cannot. For names, each has a sure mistake that nobody contradicts.
- **Twice the size reads hardly better.** Header F1 96.4% for both, whole lines 84.3 against 81.9%. On 40 documents of new forms 82.5 against 81.3%. A training step took more than twice as long.
- **How sure is this?** For the 4 billion it hangs on **one value**: a station that the page prints once alone and once with its city. The label has it alone. If the longer name counts as right, the larger model alone passes 81.2%, with 9 of 971 wrong. So it then passes as much
  as the pair, with three times as many mistakes. In 1,000 other divisions of the documents (labels corrected, see section 6), the larger model could prove a limit for names in 6%, the pair in all.
- **An even cheaper second witness?** "The value must be among the words of the PDF" is a rule without any model. It stops invented values, but not a wrong choice: with it the vision models still pass 39 to 40%.

**A mistake of mine that this run uncovered.** The README said that the vision model alone may pass *nothing*. That was wrong. Values that the labels cannot judge are left out, and for that a reader must say where on the page it read them. The vision model cannot, so
six dates without a label counted as its mistakes and not as mistakes of the pair. Now the same values are left out for every reader. The result of the pair did not change.

### Which fields pass?

| Known forms, 134 documents | Pass | Differ from the label |
| --- | ---: | ---: |
| Contract number | 121 of 134 | 0 |
| First and last day | 118 and 118 of 129 | 1 and 1 (one document without labels) |
| Total | 108 of 134 | 0 |
| Advertiser | 103 of 134 | 0 |
| Agency | 123 of 134, of which 94 say "none" | 0 |
| Product | 110 of 134 | 0 |
| Address of the station | 97 of 134 | 1 (the label stops too early) |
| TV station | 91 of 134 | 0 |

- **Do the empty fields make it look better?** No. Without all values that say "none", 83.1% pass.
- **Why do 207 values wait?** 79 because the readers differ, 69 because the form counts as new, 39 because of the limit, 17 totals because the lines don't add up, 3 were not found.
- **The total alone** has 0 wrong of 187 on all 231 documents, so at most 1.6%. The 1% is proved for all numbers together, not for each field.

### How much of a whole document is done?

| Known forms, 134 documents | Documents |
| --- | ---: |
| Contract number, both dates and total pass | 102 (76%) |
| The same, and every line amount is proved by the sum | 56 (42%) |
| All nine header values pass | 55 (41%) |
| Nothing at all left for a person | 0 |

The last row is the honest limit of this project. Somebody still opens each invoice to look at the program names and dates in its lines, but not at the money.

### Line amounts: proved by the sum

On an invoice, the amounts of the lines must add up to the total. If ten amounts and the total were read separately and the sum is right, a wrong amount is very unlikely: a second mistake would have to cancel it.
So these amounts pass without any sureness.

| | Documents whose amounts add up | Amounts in them | Not the same as the label |
| --- | ---: | ---: | ---: |
| Known forms, documents that set the limits | 42 of 97 | 683 | 5 |
| Known forms, test | 58 of 134 | 934 | 3 |
| New forms (the service does not use it there) | 60 of 181 | 583 | 6 |

- **Are the 14 differences mistakes?** No. Looked up on the pages, the reading is right each time. The scanner lost the point in "$60.00" and made 6000, or an amount has no label at all.
- **Why at least two amounts?** One validation document has a reader that took the total for the only line. That always adds up. So one amount proves nothing.
- **What can the sum not see?** A line of $0 that was missed. That happened in 1 of the 58 documents.
- **Why not on new forms, where it was right 60 times of 60?** 60 documents without a mistake still fit a true rate of 4.9%. And I found this rule after I had seen these documents. It is the first thing I would test on new ones, because arithmetic
  does not depend on the form.

## 6. Challenge, fix, effect

| Challenge | Fix | Effect |
| --- | --- | --- |
| The benchmark's "unseen" forms were not unseen | My own split by form | Header fields on new forms fell from 94% to 32%. That was the real problem |
| New forms are read wrong with high sureness | A guard that recognises forms | Numbers on new forms: 1 in 5 of those that pass was wrong. With the guard almost none pass |
| No limit could be proved on real PDFs | Sideways pages, word cuts and commas repaired, trained on both kinds of words | From nothing to 90% of the numbers |
| Names never passed | A second reader that sees the picture, and both must agree | From 0% to 78%, 1 of 524 differs from the label |
| **The measurement was not the service** | One function decides for both | 85% became 83%. See below |
| **Values passed although the readers differed** | A difference always goes to a person | The only value that was really wrong is stopped now |
| **With other forms kept away, the small reader alone proves nothing** | Trained it again on a second split and looked at its surest mistakes | Two scanned pages carry a wrong digit in the PDF's own text. Only a reader that sees the picture can notice. See below |
| **There the pair cannot prove 1% either** | Trained both again and looked up every blocking value on its page | Not fixed. Too few documents, and labels that are missing or cut. See below |
| **One reader alone was judged more strictly than the pair** | The same values are left out for every reader | The vision model alone passes 40%, not nothing |
| **In 42% of other divisions nothing could be proved** | Looked for the cause: one document without labels | With three labels corrected it is 0%, and 84% pass on average. See below |

**The measurement was not the service.** My first headline was 85%, with 4 of 1,011 wrong. When I went through the code again like a stranger, I found two gaps. The script that measured did not have the rule "if the lines do not add up, the total goes
to a person", but the service has it. And the README said that a difference between the readers goes to a person, but the code only made the value less sure. The limit for numbers was so low (0.50) that seven values passed anyway. One was the contract
number with five digits instead of eight. **Why did this happen?** The rule was written twice, once in the service and once in the measurement. **Fix:** both now call the same function (`blocked` in `approve.py`), and a test checks it. After that the
same procedure set the limit for numbers at 0.99.

**A second choice of forms.** Which forms are kept away was one choice. So I took other ones, trained the small reader again from the start, and set its limits again.

| Small reader alone | First choice | Second choice |
| --- | ---: | ---: |
| Header F1, known forms | 93.9% (134 documents) | 91.8% (92) |
| Header F1, new forms | 55.9% (181) | 75.7% (231) |
| Numbers that pass at 1% | 90% | **none, no limit could be proved** |

That is the most useful bad news of the project. Three sure values on 95 documents broke the proof. One has no label. The other two are contract numbers on scanned pages: the page shows a 3, but the text inside the PDF says 9. An old program had read the scan wrongly and
stored it. A reader of words cannot notice, however good it is. The vision model read both pages right. In 13 of 589 documents the contract number in the PDF's own text is not the one of the label.

**So:** the promise for the small reader alone (used when there is no GPU) held on the first choice and not on the second. And it is the clearest reason for two readers: one of them must look at the picture.

**Then the vision model too, and the pair.** The rule from before the run: the headline stays the first choice, and this result stands next to it, whatever it says.

| Both readers | First choice (the headline) | Second choice |
| --- | ---: | ---: |
| Vision model, header F1, known and new forms | 96.4% and 84.2% | 96.0% and 85.9% |
| Both, header F1, known and new forms | 96.3% and 81.1% | 94.2% and 85.1% |
| **Pass at 1%** | **82.7%, 3 of 989 differ** | **nothing, no limit could be proved** |
| Pass at 5% | 85.8%, 6 of 1,026 differ | 84.2%, 10 of 685 differ (1.5%) |

So the models read about as well, and the share that could pass is about the same. But more of it differs, and the proof fails. I looked up every value that blocks it:

- **Numbers: it was impossible from the start.** 1% needs 299 values without a mistake. Only 281 numbers could pass at all, because 15 of the 90 documents are a form that prints an invoice period but no campaign dates, and a missing date always goes to a person. On top, one contract number that
  both read right has no label.
- **Names: three of the surest 299 count as wrong.** Two addresses whose label stops before the city, and one product without a label. The readings are right on the page.
- **The 10 that differ at 5%:** six have no label and are right on the page. Four are not right: an agency that both readers were sure is missing although it is printed, two stations they did not find, and one agency with a code behind it.

**Would better labels save it?** Only partly. With the labels corrected that I looked up, names can be proved and 39% pass at 1% (2 of 318 not right). For numbers it takes more documents: with 130 instead of 90 and the labels corrected, a limit for
numbers could be proved in all of 1,000 divisions. For names only in 27%, so there the readers of this second training are really not good enough for 1%.

**What I take from it:** 100 documents to set the limits are at the edge. The first choice was on the good side of it, the second was not. The next version gets 150 to 200, with every label checked by hand before anything else.

**One document without labels.** I drew 97 other documents from the 231 and set the limits again, 1,000 times.

| Documents that set the limits | A limit for numbers can be proved | Pass on the rest, mean (95% range) | Differ from the label |
| ---: | ---: | ---: | ---: |
| 97 | 58% of 1,000 divisions | 66% (41 to 86) | 0.3% |
| 130 | 66% | 67% (43 to 87) | 0.4% |
| 160 | all | 75% (66 to 87) | 0.4% |
| 200 | all | 73% (63 to 89) | 0.4% |
| **97, three wrong labels corrected** | **all** | **84% (81 to 87)** | 0.1% |

First I thought that 97 documents are too few. Then I asked why it was always the same divisions that failed. They all had one document among the first 97: its flight dates, 01/18/20 to 01/24/20, stand on the page and have no label. So two right
readings counted as wrong. 97 documents have about 350 numbers, and for "at most 1%" that allows no mistake at all: 0 wrong of 299 proves it, with 1 wrong it takes 473, with 2 it takes 628.

**Is it fair to correct only labels that are against me?** Not alone. So the other side was checked too: 100 random values of the test that pass and count as right, each on its original page. All 100 were right. And every passed value that counts as right
has exactly the letters and digits of its label, so the benchmark's tolerance (three wrong letters in an address, day and month swapped) never helped. So nothing but the date rule of section 1 touches the labels: 83%, 3 of 989.

**What I would do differently:** check the labels of the documents that set the limits by hand, before anything else. They are few, and two wrong ones are enough to block the proof.

The same limits hold on all 231 documents that no model was trained on: 2 of 812 numbers (at most 0.8%) and 1 of 904 names and addresses (at most 0.5%) differ from the labels.

**Forms that differ a little.** The guard compares a page with the forms from training. Without the guard:

| Likeness to the nearest known form | Documents | Wrong among those that pass |
| --- | ---: | ---: |
| Clearly known, over 0.65 | 107 | 3 of 855 (0.4%) |
| Just above the guard's limit, 0.57 to 0.65 | 20 | 0 of 138 |
| Just below, 0.30 to 0.57 | 31 | 8 of 182 (4.4%) |
| Clearly new | 157 | 13 of 466 (2.8%) |

So the guard's limit stands in the right place: errors jump just below it.

**Why is it sure and wrong on new forms?** (looked at afterwards, `scripts/15_more_metrics.py`) 45 of the 813 values over 90% sure are wrong. In 30 of these both readers found nothing, although the page has the value. 23 are the TV station.

- **The place in the code:** `_both` in `src/document_reader/together.py`. When two readers agree, it computes 1 - (1 - a) x (1 - b), as if their mistakes had nothing to do with each other. Example: the station "KXLF" stands on the page, one
  reader is 94% sure that there is none, the other 78%. Together that becomes 99%.
- **Why that is wrong here:** both learned from the same known forms, so on a new form both look in the wrong place. If their mistakes were independent, both would be wrong on 7.6% of the values. It is 13.3%.
- **The other 15 have an empty label.** The text around them shows two kinds. In 4 the readers took the invoice date for the last day of the campaign. The other 11 stand right behind a fitting word, such as "Product Desc" or "Flight Dates",
  so the label is probably missing and the reader right.

| Tried on the saved readings | Wrong over 90% sure, new forms | ROC-AUC, new forms | Known forms: pass, wrong |
| --- | ---: | ---: | ---: |
| As it is | 45 of 813 | 0.765 | 82.7%, 3 |
| **A blank TV station always goes to a person** | **22 of 788** | **0.827** | 82.4%, 3 |
| Every shared blank gets the lower of the two values | 20 of 731 | 0.774 | 81.0%, 3 |
| Every agreement gets the lower of the two values | 14 of 483 | 0.722 | 79.2%, 3 |

The second row is the best trade: half of the confident mistakes are gone, for 4 more values that a person looks at. The calibration error does not improve (17.6 to 18.0 points), because it is mostly the harmless direction.

**What is in the service now:** the second row, for new forms only (`ALWAYS_PRINTED` in `src/document_reader/approve.py`). Every value of a new form goes to a person anyway. But before, a missed station stood there as "(none), 0.99 sure", at the end
of the list. Now it says "not found, 0.00" and comes first. On known forms the rule stays off: it would send 4 more values to a person and stop no mistake, so nothing changes there.

**What it does not prove.** I found the cause on the 181 new documents, so they show what the rule does, and are no fresh test. That needs about 30 other kinds of forms, with labels checked by hand.

## 7. What did the training really change?

Before training, the model got no invoice line fully right, and after it 71%. That sounds like magic, so I read what it had written. It could read the lines, but not in the form I asked for: other separators, a range where one date
belongs, a different number of columns. So I scored both models again with a patient program that takes dates and amounts from any row.

| 40 documents each | Header fields, F1 | Line amounts, F1 | Whole lines, F1 |
| --- | ---: | ---: | ---: |
| Known forms, as published | 65.8% | 14% | 0% |
| Known forms, as published, read with patience | 67.3% | 53% | 0.3% |
| **Known forms, fine-tuned** | **95.0%** | **93%** | **71.0%** |
| New forms, as published, read with patience | 64.1% | 69% | 1.7% |
| **New forms, fine-tuned** | **81.3%** | **87%** | **20.6%** |

So about half of the gain on line amounts is only the format. The gain on header fields is real: patience changes it by 1.5 points, training by 29.

**Would examples in the question do it too?** I showed the untrained model two training pages with their right answers before each page. The run on the free GPU stopped shortly before the end, so this table has the 32 of 40 known documents that were finished.

| Header fields / whole lines, F1 | Known forms (32) | New forms (40) |
| --- | ---: | ---: |
| As published | 65.7% / 0% | 64.1% / 2.5% |
| Two examples shown | 69.7% / 10.5% | 64.8% / 4.0% |
| Fine-tuned | 93.8% / 70.9% | 81.3% / 20.6% |

So examples teach a little of the format and almost nothing about the fields. Two is few, and a larger model may use them better. I could not test that: with two example pages, the model with 8 billion weights did not fit into the 16 GB of the free GPU, not even in 4 bits.

**Did it learn to read, or the forms by heart?** The 40 documents with new forms can tell. 36 of them are read better after training, 3 worse. Names and addresses that never stood in a training document: 62 of 139 right before, 89 after. What changed most is that the
model stopped inventing values that are not on the page: 36 before and 2 after on the known forms (30 of the 36 were an agency), 51 and 17 on the new ones. So it learned what the fields mean. It did learn known forms better than new ones, by 29 points against 17.

**Would something simpler do it?** There are only nine known forms, so why not write templates? I tried it without any learning: take the nine most similar training documents, look where their
fields stood and which printed words stood before them ("Order #"), read the same places, and let them vote.

| | Known forms (134) | New forms (181) |
| --- | ---: | ---: |
| Templates, header F1 | 87.5% | 29.4% |
| Layout model, header F1 | 93.9% (4 to 9 points better) | 55.9% (24 to 29 points better) |
| Passes when templates and the vision model write the same | 86%, 8 of 1,024 wrong | 25%, 42 of 393 wrong |
| Passes when the layout model and the vision model write the same | 91%, 6 of 1,091 wrong | 50%, 50 of 807 wrong |

So on known forms, templates are a serious rival, also as the second witness. The trained layout model earns its place with five more points that pass, with whole lines, with a sureness of its own (without a
GPU it can still pass 40%), and on new forms. I made this comparison late. It should have been the first thing I built.

## 8. What this does not prove

- Nothing about other documents than TV ad invoices and contracts in English.
- During the training of the vision model I only watched the training loss. The best number of rounds was not searched, and neither were rank, rate or picture size.
- **That 1% can be proved with other forms kept away.** The second training could not (section 6). The 83% belongs to the first choice.
- Two choices of the forms to keep away, with one training each. The benchmark's test has three (64.6, 63.5 and 65.4).
- The 231 documents include the 97 that set the limits, so 3 of 1,716 is a confirmation, not a fresh test.
- The rules of section 6 were written after a look at the test.
- Whole invoice lines have no limit. Too many of their labels are missing or wrong to prove one. Only their amounts can pass.
- Nothing about models larger than 4 billion weights. The one with 8 billion did not fit on the free GPU.
- The random checks in daily work are built (`GET /quality`), but nobody has used the service for months. An error rate of 5% would show after about 400 documents, 2% after about 1,800.

The larger model and the second training ran on a free Kaggle GPU with [`notebooks/open_questions_on_a_free_gpu.ipynb`](../notebooks/open_questions_on_a_free_gpu.ipynb), in the 12 hours that one run may take.

## 9. Questions to expect

See [`INTERVIEW.md`](INTERVIEW.md). It starts with the evaluation questions.

## 10. Do it again

```bash
python scripts/11_pdf_words.py read models/small-pdf valid     # also: train, test, new
python scripts/11_pdf_words.py both models/small-pdf           # what may pass, and the limits
python scripts/14_leakage_checks.py models/small-pdf           # about 1 minute
python scripts/15_more_metrics.py models/small-pdf
python scripts/16_hard_questions.py models/small-pdf
python scripts/18_free_gpu_answers.py                          # after the second notebook
```
The readings of the vision model (`results/pages-after.jsonl`) contain text of the benchmark, so they are not published. `notebooks/train_on_colab.ipynb` makes them.
