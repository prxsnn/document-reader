# Study guide

Read this in order. Each part has the idea, a picture or worked example, the file to open, and curious
questions with answers. Cover the answers, say yours out loud, then compare.

| Part | Topic | Time |
| --- | --- | --- |
| 1 | The problem | 20 min |
| 2 | The documents, and two traps in the labels | 40 min |
| 3 | How a model sees a page | 60 min |
| 4 | From words to fields and lines | 45 min |
| 5 | How sure is sure? | 60 min |
| 6 | A promise with a number in it | 75 min |
| 7 | New forms and real PDFs, where it all breaks | 90 min |
| 8 | The vision model and LoRA | 90 min |
| 9 | Two readers and the review desk | 45 min |
| 10 | Prove that you own it | 2 to 3 hours |

---

## 1. The problem

A company gets 10,000 invoices a month. Someone types the amount, the dates and the number of each into a system. A model can
read them, and it is right 95% of the time. Sounds good, until you do the sum: 10,000 invoices with 4 values each are 40,000 values, and
2,000 of them are wrong. Nobody knows which 2,000. So a person checks all 40,000, and the model has saved nothing.

The useful question is not "how often is it right?". It is **"which values can nobody look at, and how many of those are wrong?"**

```mermaid
flowchart LR
    D[Invoice] --> R[Reader] --> Q{Sure enough,<br/>and a form<br/>we know?}
    Q -->|yes| B[Into the books]
    Q -->|no| P[A person looks] --> B
    P -.->|corrections| R
```

**Curious: why not just make the model better?**
Do that too. But at 99% there are still 400 wrong values in 40,000, and you still do not know which. Knowing where you are wrong is
worth more than being wrong a little less often.

**Curious: what is this called at work?**
"Straight-through processing" is the share that no person touches. The whole field is "intelligent document processing".

---

## 2. The documents, and two traps in the labels

Open `src/document_reader/data.py`.

TV stations in the USA must publish who buys political ads. That gives 641 real invoices and contracts from many stations, with 9,163 labelled lines.

**Trap 1: half dates.** A scanner turned `06/02/20-06/08/20` into three pieces: `06/02/`, `20-06`, `/08/20`. The people who labelled the
data could only click on pieces. So the "right" answer for the start date is `06/02/`. A model that says `06/02/20` is marked wrong for being
right. About 15% of the dates are like this. `whole_dates` puts them together from the printed text.

**Trap 2: column order.** The scanner read this table

```
Morning News   09/07/26   $1,400
Noon Report    09/07/26   $675
```

as "Morning News, Noon Report, 09/07/26, 09/07/26, $1,400, $675". Now which amount belongs to which show? `rows_of` sorts words by their
height on the page first. In the scanner's order 52% of the lines stand together, in rows 99.7%.

**Curious: how did you find trap 1?**
By reading the labels, not the score. I printed the targets for one page and saw `flight_from: 06/02/`.

**Curious: are you allowed to change the labels of a benchmark?**
Yes, if you say so, use no model for it, and also report the result on the labels as published. Those are the rules in entries 3 and 6 of
the decision log.

---

## 3. How a model sees a page

Open `src/document_reader/small.py`, class `LayoutEncoder`.

A normal text model gets a sentence. A page is not a sentence: "$1,400" means "total" only because of where it stands. So every word piece
gets eight vectors, added together:

```
word itself  +  left edge  +  top  +  right edge  +  bottom  +  width  +  height  +  row
```

Each position is cut into 128 steps, and each step has its own vector, which is learned. After six layers of attention, two small outputs look at every word:

1. **Which field?** 14 fields with a "begins" and a "goes on" tag each, plus "nothing": 29 classes.
2. **Does a new line start here?** One number.

```
word:    KXMP   Morning   News   09/07/26   ...  $1,400   KXMP  Noon ...
field:   B-ch   B-desc    I-desc B-start         B-amount B-ch  B-desc
start:   yes    no        no     no              no       yes   no
```

**Curious: why add the vectors and not put them side by side?**
Then the vector would be eight times as long, and the pretrained layers could not take it. In a space with 384 dimensions a sum keeps the parts apart well
enough. Word position in BERT works the same way.

**Curious: why does the first training start with tiny position vectors?**
The text part is already trained. Large random vectors would drown it in noise. With small ones the model starts as a text model and
learns, step by step, to look at places.

**Curious: 22 million weights against 113 million in LayoutLM. Why does it do well?**
Two reasons, both cheap: words come in rows, and the "new line" output learns the grouping that others do with rules. Good input often beats a bigger model.

---

## 4. From words to fields and lines

Open `src/document_reader/read.py`.

`spans_of` collects neighbouring words with the same tag. `choose` picks one value per header field: the same text in several places
adds up, and different texts compete. `read` starts a new line item when the model says so, or when a field appears a second time.

**Curious: an address F1 of 55%, and the model was innocent. What happened?**
The model tagged both rows of the address. But between them stood words from another column, and my code only joined the next row. Joining by
distance on the page fixed it. Before you train again, check the code behind the model.

---

## 5. How sure is sure?

A softmax gives a chance for each word. For a value with several words the reader takes the **weakest** word, then lowers it if a
neighbouring word might also belong. "Future" at 0.99 and "Forward" at 0.60 make a name at 0.60.

**Curious: why the minimum, not the mean?**
One wrong word makes the whole value wrong. The mean of 0.99, 0.99 and 0.40 looks fine at 0.79. The minimum does not.

**Curious: does 0.99 mean right in 99 of 100 cases?**
Not at all. Neural networks are often too sure. So nothing in this project trusts the number itself. It is only used to *sort* values, from most to least sure. The next part turns the order into a
promise.

---

## 6. A promise with a number in it

Open `src/document_reader/approve.py`.

The promise: **at most 1% of what passes is wrong.** Take 100 labelled documents, sort their values by sureness, and look for the lowest limit where this holds.

*How many clean values prove it?* Suppose the true error rate is exactly 1%. The chance to see 299 right values in a row is 0.99^299 = 5%. So with 299
values and no mistake you can say "at most 1%" and be wrong in only 1 of 20 cases. With one mistake you need 473.

| Values seen | Mistakes | True rate is at most |
| ---: | ---: | ---: |
| 50 | 0 | 5.8% |
| 299 | 0 | 1.0% |
| 473 | 1 | 1.0% |

That is the Clopper-Pearson bound, in `upper_bound`.

**Curious: why not try every limit and keep the best?**
Try 200 limits and one will look good by luck. `choose_limit` starts at the strictest, goes down, and stops at the first failure. It never gets to pick a
winner. The name for this is fixed-sequence testing, from the paper "Learn then Test".

**Curious: why have numbers and texts different limits?**
A wrong amount costs money. "MIKE BLOOMBERG" instead of "MIKE BLOOMBERG 2020 INC" costs nothing. In the labels, names are also
much messier than numbers. Mixed together, the names would hold back the numbers.

**Curious: is the bound exact?**
Almost. It counts each value as an independent draw, but values from one document are related. The honest test is the other set of documents, which played no part in choosing.

---

## 7. New forms and real PDFs, where it all breaks

Open `src/document_reader/layout.py`.

The benchmark has a test for "unseen templates". Many stations use the same billing program, so 91% of those "unseen" documents look like a
training document. I grouped the documents by form and kept whole groups away. The result is in the README, and it is the heart of the project: the reader falls
apart on new forms, and it **does not notice**.

**Curious: why is it so sure when it is wrong?**
It only ever saw known forms. Training never showed it that "I do not know this" is an answer. Softmax must share out 100%, so it gives it
to something, often to "there is no such field".

**Curious: the bound was correct. Why did the promise fail?**
Every statistical promise has a condition: tomorrow's documents come from the same source as yesterday's. A new supplier breaks it. No formula notices that. You need
a check of the condition itself, and that is the guard.

**How the guard works.** It collects the form's own words with their place, such as `invoice@3`, and compares them with the training documents. Words in only one document
are names and are ignored. Rare words count more (TF-IDF), and the angle between the two lists is the likeness.

**Curious: isn't it cheating to test the guard on forms you chose by likeness?**
Partly, yes, and the README says so. That is why there is a second test: 1,915 registration forms that had no part in the split.

### It broke a second time

Open `src/document_reader/pdf.py`.

All numbers looked fine. Then I ran the real service on the original PDFs, and no limit could be proved any more. The benchmark gives you a scanner's words. The service reads the words in
the PDF. The same page, but other input:

| What | Scanner | PDF |
| --- | --- | --- |
| "Cash/Trade" | three words | one word |
| the box of a comma | full height | tiny, so it fell into the next row |
| a page printed sideways | upright | still sideways |
| a name in a narrow cell | cut off, `US/D` | complete, `US/Dem` |

**How do you find out which way is up?** Take the first and the last letter of each word. If most words run upwards on the page, turn it by 90 degrees. `turn_of` does this, because some PDFs do not say
that they lie on their side.

**Curious: the labels belong to the scanner's words. How can you train on the PDF's words?**
Labels are places. If a PDF word lies on a labelled scanner word, it gets the same label. Words that the scanner missed or misread get no label and are left out of the loss.

**Curious: what were the surest mistakes?**
Not wrong numbers. "There is no date on this page", at 99%. So a missing contract number, date or total never passes, and neither does an impossible one such as 20/12/20. Two lines of
code did more than a better model.

**Curious: what do you take from this?**
Measure on exactly what the service gets, end to end. A benchmark score is about the benchmark.

---

## 8. The vision model and LoRA

Open `src/document_reader/page_text.py`, then `scripts/05_train_vision.py`, then run `notebooks/train_on_colab.ipynb`.

The small reader needs words with places. A scan or a new form has better chances with a model that **looks at the picture**. Qwen3-VL-2B cuts the page
into patches, turns them into about 1,270 tokens, and writes the fields as text:

```
advertiser: Future Forward
agency: -
lines:
WTAE | 6-7am News | 10/13/20 | 10/19/20 | $5,400.00
```

**Curious: why rows and not JSON?**
Fewer tokens, and if the text is cut off half-way, all rows before the cut are still good. Half a JSON is worth nothing. The dash is there so that the model also gives a chance
for "not on this page".

**LoRA in one picture.** A layer multiplies by a big matrix W, say 2048 x 2048, 4.2 million numbers. LoRA leaves W alone and learns two thin
ones next to it:

```
output = W x  +  B (A x) x 2        A: 16 x 2048    B: 2048 x 16     together 65,536 numbers, 1.6%
```

**Curious: why does a thin matrix suffice?**
The model can already read. It only has to learn *this* form of answer. Such a small change needs few directions, and rank 16 gives it 16.

**Curious: why does B start at zero?**
Then B(Ax) is zero, and training starts exactly at the published model. If both started at zero, no gradient would reach either of them.

**Curious: why is the loss only on the answer?**
Otherwise the model would spend its effort on learning to predict the question and the picture. Labels of -100 are skipped by the loss.

**Curious: what is QLoRA?**
The same, with W stored in 4 bits. It makes the 4B model fit on a free GPU: `--four-bit`. The 2B model fits without it.

**Curious: what did 387 steps change?**
Before, the model copied whole table rows into one field. On 40 known forms it had 66% of the header fields and no line fully right. After training: 95% and 71%.

---

## 9. Two readers and the review desk

Open `src/document_reader/together.py` and `src/document_reader/desk.py`.

One reader sees words and places, the other sees the picture. They make different mistakes. If both say `$13,160.00`, that is strong. If they differ, a person looks.

Three more checks that no model can talk its way around:

1. **Is it printed?** A value from the vision model must be found among the words of the page. This catches invented values.
2. **Do the lines add up?** If not, the total and all lines go to a person. If two or more amounts do add up, they pass: think of a shopping receipt.
3. **Look anyway.** 2% of the approved values go to a person at random, and `GET /quality` counts how many were wrong. Without that, nobody would notice when the approvals start to go wrong.

**Curious: why is number 3 worth the work?**
If people see only the doubtful values, you learn nothing about the ones that pass. The random 2% measures the real error rate, week after week.

**Curious: two readers at 90% each. Is agreement then 99% safe?**
Only if their mistakes are independent, and they never fully are. A smudged digit fools both. So the number from agreement is again only used
for sorting, and the limit comes from labelled documents.

**Curious: which reader may pass more values, the better one?**
Guess first. The vision model is better, 96% against 94% on known forms and 84% against 56% on new ones. Alone it may pass **nothing**, because a few of its mistakes are very sure. The weaker
one passes 40%. Both together pass 83%, and 3 of 989 differ from the labels. Look at the chart at the top of the README and explain it in your own words.

**Curious: "if they differ, a person looks". Was that always true?**
No. This sentence stood here from the start, but the code only made such a value less sure, and seven still passed. Read entries 29 and 30 in `DECISIONS.md`, then find the line in `together.py` that fixes it.

---

## 10. Prove that you own it

Do these without help. They are what an interviewer will test.

1. **Rebuild** `choose_limit` and `spans_of` from memory. Run the tests.
2. **Draw** the way of an invoice from upload to "done", with every reason why a value can go to a person.
3. **Predict, then run:**
   - Set the `allowed` error to 2%. How many more values pass, and what happens on new forms without the guard?
   - Take away the row position in `places_of`. Which gets worse, header or lines?
   - Calculate the promise with 50 documents instead of 100. Can it still be made at 1%?
4. **Correct 30 documents** by hand in the demo and compare with the labels. How many labels do you disagree with? This part must be yours.
5. **Break it.** Make an invoice that passes with a wrong amount. Write down how you did it. (A start: what can the sum not see?)
