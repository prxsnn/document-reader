# Decision log

Each entry says what I chose, what else I looked at, and which number decided it. Results are in `results/`.

The numbers in an entry are those of the day it was written. Entries 29 to 33 changed the rule for what passes, so the final numbers are there and in the [README](README.md).

## 1. The question is not "how good is the reader", but "what may skip a person"

Every vendor reports accuracy. A finance team needs something else: which values can go into the books unseen, and how many of those
will be wrong. So the project measures two things: the share of values that pass without a person, and the errors among them.

## 2. Real forms with real mess

VRDU's ad-buy forms are 641 invoices and contracts that TV stations had to publish. They have 9,163 labelled lines, 1 to 12 pages, and
many stations with their own forms. Synthetic invoices would have been easier and proved less. The benchmark names no licence, so a script downloads
it and nothing of it is in this repository.

## 3. Dates that were cut in half

About 15% of the date labels are not dates: `06/02/` or `/08/20`. The scanner had cut `06/02/20-06/08/20` into three pieces, and
the labels follow the pieces. A reader that answers `06/02/20` is then marked wrong. I put the dates together again, in the words and in the labels,
from the printed text alone. No model is involved, so the repair cannot favour one. Results on the labels as published are reported too.

## 4. Rows, not the scanner's order

The scanner often reads a table column by column. In that order only 52% of the invoice lines stand together. Sorted into rows by
their height on the page, 99.7% do. So the model reads rows, and a line item becomes "a stretch of words" instead of a puzzle.

## 5. A small model that can be trained on a laptop

The usual models for this (LayoutLM) have over 100 million weights. I took a 6-layer text encoder with 22 million, added embeddings for the position
of each word, and gave it two jobs: name the field of each word, and say where a new line starts. That second job replaces rules for
grouping. It trains on 200 documents in about 30 minutes on 4 CPU cores and reads a page in 0.13 seconds.

## 6. Is it any good? The benchmark's own program

With the published labels, the published scoring program and the published "unseen template" splits it scores 64.5 (micro F1, mean of 64.6, 63.5 and 65.4 on the three splits). LayoutLMv2
has 46.3 and Google's LMDX, a large language model, 78.4, both as [reported by Google](https://arxiv.org/abs/2309.10952). With whole dates in the labels, my readings score 69.6.

My first score was 53.8. The program wants the fields of a line in the order of the scanner's text, and I gave them in the order on the page. The readings of 156 of the 159 documents were identical. So
before I compared with anyone, I had to read how the program counts.

## 7. An address is not one row

First, addresses had an F1 of 55%. The model had marked them perfectly. My code cut them, because the second line of an address often has words from
other columns in between. Joining by distance on the page instead of by row number gave 85% on the validation documents.

## 8. "Unseen" forms that were not unseen

The benchmark's hard test holds back templates. But many stations use the same billing program. I grouped documents by the
position of the form's own words, and 91% of the "unseen" test documents share a group with a training document. So I made my own split: 200 for training, 100 to choose limits, 140 with
known forms, and 201 whose forms training never saw.

## 9. The result that changed the project

On known forms the small reader gets 94% on header fields and 81% on whole lines. On new forms it gets 32% and 6%. And it does
not know it: many of the wrong values come with high confidence.

## 10. A promise with a number in it

A limit on the sureness comes from 100 labelled documents: "at most 1% of what passes is wrong", with a 95% bound (Clopper-Pearson), testing from strict
to loose and stopping at the first failure. My first version had one limit for all header fields and allowed 5%. It passed 93% of the values, with 4.7% wrong. That
is no promise a finance team would sign. Contract numbers, dates and totals are read far better than names, and they matter more. With their own limit, 1% became possible.

Names and addresses, and whole invoice lines, get no limit at 1%. They always go to a person. I looked at the surest "mistakes" there. Most were missing labels or harmless
differences such as "2020 INC". Better labels would help more than a better model.

## 11. The promise breaks in silence on new forms

Without a guard, the first model let 46% of the numbers on new forms pass, and 21% of those were wrong, not 1%. The mathematics is right. Its condition, that tomorrow's documents
look like yesterday's, is not.

## 12. So the first question is: do I know this form?

A guard compares the page with the forms from training, by the words printed on the form and where they stand. Below a limit, everything goes to a
person, however sure the model is. With the scanner's words it let in 91% of the known test forms and none of the 201 new ones. The new forms were chosen
with the same kind of measure, so that is partly by design. As an independent check, none of 1,915 registration forms
from the same benchmark got through, and those played no part in the split.

I also tried the distance between the model's inner vectors. It separates the two groups less well (AUC 0.957 against 0.9997) and nobody can
see why a document was refused.

## 13. Training with moved pages, and why it does not replace the guard

The model had learned places by heart. So in training, every page is now shifted by up to a sixth and stretched by up to a fifth, and 15% of the words are hidden.
Header fields on new forms went from 32% to 55%, and on known forms from 94% to 96%. Lines on new forms stayed at 6%.

The better model is also more confident on new forms. Without the guard, 72% of the numbers there now pass instead of 46%, and 19% of those are wrong. So a better model
made more silent mistakes, not fewer. The guard stays.

## 14. A new form is a matter of ten documents

`scripts/09_new_form.py` takes the largest form that training never saw. A few of its documents play the part of those that a person has corrected, 50 others are the test.
With 10 documents and 90 seconds of training on a CPU, header fields go from 62% to 93% and lines from 2% to 48%. With 20 documents, lines were not better (43%). I kept the training
steps the same for all sizes, so the larger set was seen less often. The price: on known forms, lines lose 3 to 7 points. Before such a model goes live, the limits must be set
again.

## 15. The promise was made on the wrong words

Up to here every number used the words of the benchmark's scanner. The service reads the words that are inside the PDF. When I ran the whole service on the original
PDFs, header fields fell from 96% to 91%, and **no limit could be proved any more**. The approvals that looked so safe would have been worth nothing. The causes, one by one:

- **Pages lying on their side.** Some PDFs store the page turned and say so. Others are printed sideways and do not say so. Now the direction of the letters decides, and tests cover all 16
  combinations.
- **Words cut differently.** The scanner makes "Cash/Trade" three words. The service now cuts the same way.
- **Commas in the wrong row.** The box of a comma is tiny and low, so it landed in the next row. Boxes now have the full height of the letters.
- **Labels that fit only the scanner.** It read "US/D" where the PDF says "US/Dem". For names, the PDF's own text at the labelled place now counts too. For numbers it does not, because
  a wrong digit in the PDF stays wrong.

This is the lesson I would tell first: measure the promise on exactly the input that the service gets.

## 16. Teach the model both kinds of words

Labels point to places, so they can be carried over to the PDF's words. After three more rounds with both kinds of words, header fields on PDFs reach 94%, and limits can be
proved again.

## 17. Missing and impossible values never pass

The surest mistakes were not wrong numbers. They were "there is no date here" at 99%, and dates like 20/12/20 from a bad text layer. A contract
without a total is rare enough that a person should look. This rule raised the share that passes on known forms from 84% to 92%, because the limit no longer has to be strict to keep such cases
out. Errors went from 1.6% to 0.6%. I saw these mistakes in the validation documents and in the test documents before I wrote the rule, so the test is no longer fully blind for it.

With the rule, the limit on known forms falls to 0.22. So there the sureness does little, and the rules and the guard do the work. I kept the limit, because it is what notices a weaker model
after the next training.

## 18. Labels that cannot judge

In 10 header values of the known test forms, the reader finds a date that is printed on the page and has no label, because the scanner had read `10/06/2010/12/20`. Those are left out of the count and
reported. Three such cases from the validation documents I compared with the words on the page, and the reader was right each time.

## 19. The desk shows why, and nobody overwrites a colleague

Each waiting value has a reason: new form, lines do not add up, not found, looks wrong, not sure enough, always checked, or random check. A file that is sent twice keeps its
corrections. A value that somebody has answered cannot be changed by somebody else.

A random 2% of the approved values go to a person as well. That is the only way to notice in daily work that the error rate is rising.

## 20. A vision model as the second reader

A picture of the page has what the words lack: lines, columns, and pages without text. `scripts/05_train_vision.py` fine-tunes Qwen3-VL-2B with LoRA, and `together.py` joins both readers. They have
to agree, and a value that is not printed on the page counts half. The rules for joining were written before the vision model was trained, so its results had no influence on them.

Training took 387 steps on a free Colab GPU. The published model found the header fields of 40 known forms with an F1 of 66% and got no line fully right. After training it was 95% and 71%.

## 21. Two readers pass more than one better reader

The vision model reads new forms far better than the layout model, 84% of the header fields against 56%. So I expected it to pass more values. It passes **none**: some of its mistakes are as sure
as its right answers, and no limit could be proved at 1%.

Together it is different. Names and addresses, where neither reader could prove a limit, pass in 78% of the cases, with 1 of 525 wrong. That one is an address where the label stops
early. On new forms without the guard, wrong numbers among those that pass fall from 20% to 2.6%. What counts is not how often a reader is right, but that two readers rarely make
the same mistake.

On new forms the vision model alone reads better than both together (84% and 81%), since the weaker reader also has a vote. I left it so: new forms go to a person anyway.

## 22. Each number of readers has its own limits

The limit for two readers must not be used when only one has read the page. So a reading carries the limits of the readers that took part. If the GPU is busy, the layout model works
alone and names and addresses go to a person again. The service gets slower to pass values, and it is a little less careful: see entry 36.

## 23. The online page crashed at the first start

The page loaded the trained part of the vision model straight onto the GPU. A free Space has no GPU at the start, only an imitation, and it gets a real one for each question. Reading
a file onto the imitation failed with "No CUDA GPUs are available". Now everything is read into normal memory and moved to the GPU afterwards. I had tested the page against my own imitation of the GPU
service, which was more forgiving than the real one. The fix was tested with the `spaces` package of Hugging Face itself.

Then the page ran, but the vision model never answered. A Space runs each question with a GPU in a copy of the main process. The small reader ran in the main process, and there `transformers` asks how many
GPUs there are. The driver remembers its first answer, none, so every later copy failed with the same message. A small library that reports every such question, loaded before Python, showed the exact line. The small reader now has
a process of its own, and the main process never asks.

## 24. Visitors without GPU time

Visitors who are not signed in to Hugging Face get almost no GPU time, so they would only see the small reader. The page now says which readers took part and why. For the three made-up examples, it uses
what the vision model wrote earlier, and says so. The comparison of the readers and the checks still run live.

## 25. The limits had too few documents behind them

Before interviews I tried to break my own result. I put the 97 documents that set the limits and the 134 test documents together and divided them 1,000 other ways. In 42% of the divisions no limit for the numbers could be proved, because one
document with two wrong dates can block it. Then only names pass, and the share falls from 85% to about 45%. The errors stayed at 0.3%. So the promise was sound, but how much passes was partly luck.

Three ways out:

- **Allow more errors.** Rejected. 1% is the promise.
- **Drop the document that blocks.** Rejected. That is choosing the result.
- **More documents.** With 130, a limit could be proved in 91% of the divisions, with 160 always. No model was trained on the 134 test documents, so they can support the limits too.

At the limits that the service already used, all 231 documents together have 3 of 847 wrong numbers and 1 of 907 wrong names. Both are proved below 1%, so the limits stay as they are. The price: these documents are used up. The next version needs a new test set.

## 26. Names it has never seen are reported apart

Many test documents name an advertiser or a station that also stands in training. Removing them would test something that does not happen, since customers come back. Hiding it would be wrong too. So the result is split: known names are read right in 96.6% of the cases and
new ones in 92.3%. Of the new ones 69% pass instead of 84%, and 1 of 180 is wrong. The models are less sure about new names, as they should be.

## 27. The rule from entry 17, tested without it

I had seen test mistakes before I wrote that rule. With both readers the result without it is the same: 84.6% pass, 4 of 1,012 wrong. The second reader already catches these cases. The rule stays for the times without a GPU.

## 28. When both readers find nothing, that is no proof

On new forms 45 of 813 values with over 90% sureness are wrong. In 30 of them both readers said "not on this page". The formula for agreement treats two readers as independent witnesses, but both learned from the same forms and miss the same new places.
Sending a blank TV station to a person, because every ad order names one, halves these mistakes (22 of 788) for 0.3 points less that pass on known forms. It is in the service for new forms only: such a blank now says "not found" and
comes first in the list, instead of last with "0.99 sure". **Why not on known forms?** There it would not have stopped a single mistake. **Why not take the lower sureness for every agreement?** Then 79% pass on known forms instead of 83% (measured again after entry 29), and new forms go to a person anyway.
**Why not treat every blank like this?** An agency or an address is often really missing on a new form (82 of 89 shared blanks are right), so a person would look for things that are not there.

## 29. The measurement and the service were two different rules

I read my own project like a stranger, claim by claim, and compared each sentence with the code. The headline was 85%. But the script that measured it did not have one rule that the service has: if the lines do not add up, the total goes to a person.
With it, 83% pass. **Why did it happen?** The rule was written twice. **What I did:** one function, `blocked` in `approve.py`, decides for both, and a test checks that they agree. **Why not drop the rule from the service and keep the 85%?** It stopped 17 totals in the
test, and all 17 were read right. But it also catches something that no reading model can see: an invoice that is itself wrong. The demo shows such a case. That is worth 1.4 points.

## 30. A difference between the readers now always goes to a person

The README said so, but the code only made such a value less sure. The limit for numbers was 0.50, because almost everything on known forms is right, and so seven values passed although the readers had read different things (three in the test, four in the validation
documents). One of them was the only passed value in the test that was really wrong: a contract number with five digits instead of eight. Now a difference blocks. The same procedure as before then set the limit for numbers at 0.99.

"The same" also became stricter. The benchmark's rule for comparing forgives three wrong letters in an address, and day and month swapped. That is fine for scoring a model and wrong for paying an invoice. Now all letters and digits must be equal. In these documents that costs
nothing: no passed value ever used the tolerance.

**Why not simply raise the limit?** It would have caught this one case. But a limit moves with every training, and the rule "two witnesses must agree" does not.

## 31. The 1% promise failed in 42% of the divisions because of one missing label

Entry 25 said that 97 documents are too few. I now looked at which divisions fail. They are exactly those that have one document among the 97: its flight dates stand on the page, but have no label, so two right readings count as wrong. With 97 documents, "at most 1%" has room for no
mistake at all. With the three wrong labels of the test corrected, a limit can be proved in all 1,000 divisions, and 84% pass on average (81 to 87%).

**Why not change the headline to the corrected labels?** Correcting only labels that are against me would be choosing the result. The headline keeps the labels as they are after the date rule of entry 3, which was written before any model and never looks at a reading. The other side was checked too: 100 random passed values that count as right were compared with the page, and all 100 are.
**What I learned:** the labels of the documents that set the limits need to be checked by hand first. That is a day of work, and cheaper than 60 more documents.

## 32. Line amounts pass when they add up

No document could be finished without a person, because invoice lines had no limit. A model cannot prove its own lines. Arithmetic can: when two or more amounts add up to the total, a wrong one would need a second mistake of the same size. So these amounts pass on known forms. In the test that
is 934 amounts in 58 documents. Three differ from the labels, and on the page the reading is right each time.

- **Why at least two?** In one validation document a reader took the total for the only line. That always adds up.
- **Why only the amount, not the whole line?** The sum says nothing about program names and dates.
- **Why not on new forms?** There it was right 60 times of 60, with 583 amounts. But 60 is too few to promise 1% per document, and I found the rule after I had seen these documents. It is the first thing to test on new ones.
- **What it cannot see:** a missed line of $0. One of the 58 documents has one.

## 33. The random checks are now counted

A random 2% of the passed values went to a person, "to notice when the approvals go wrong". But nothing counted the answers. `GET /quality` now gives the checked values, the wrong ones, and the range of true error rates that fits. It also says how slow this is: an error rate of 5%
shows after about 400 documents, 2% after about 1,800, and to prove 1% takes about 2,000. **Why not check more than 2%?** It is a setting (`CHECKED`). I would start a new customer with 20% and go down.

In the same review I fixed three small faults of the service: the same file sent twice at the same moment gave an error, so did asking for a document that is still being read, and a service without a key now says so in its log.

## 34. The baseline that I should have built first

Nobody had asked the simplest question: nine forms, why not templates? So I built the simple way (`scripts/17_simple_baseline.py`): look in the most similar training documents where each field stood and which words stood before it, read the same places, and
vote. No learning. On known forms it gets 87.5% of the header fields, the layout model 93.9% and the vision model 96.4%. On new forms it gets 29.4%, 55.9% and 84.2%.

**Is the layout model needed, then?** With templates as the first reader, 86% would pass by agreement (8 of 1,024 wrong), with the layout model 91% (6 of 1,091). So it is not a miracle on known forms. It stays, because it also reads whole lines, says how sure it is, and
so works alone when no GPU is free, and because it learns a new form from 10 documents.

**Why not use all three?** A third witness may let more pass or fewer errors, but it adds a part to explain and to keep running, and the errors that pass are already 0.3%.
**What I learned:** build the simplest thing first. It tells you how much of the result is the model, and how much is that the task is easy.

## 35. When the readers differ, the surer one does not decide

It is tempting: let the surer reader win and more values pass. I counted on the known forms. The readers differ in 101 values. The surer one is right in 73 of them, so without a limit 28 more wrong values would pass. In 14 cases neither is right. So a person looks, always.

**Is the pair worth it at all?** Among its 989 surest values, the layout model alone has 20 wrong, the vision model alone 9, both with the service's rules 3. **Why not one larger model instead?** When I wrote this entry I did not know. So I fixed the test before running it: a model with 4 billion weights, the same 200 documents, its own limits from the same 100. **What decides:** the share of values that pass at 1%, on the same 134 documents. The number in the
README stays the one of the pair, whatever comes out. The answer is in entry 37.

## 36. A second choice of forms, and a wrong digit inside the PDF

The main result rests on one choice of forms to keep away. So I kept other ones away and trained the small reader again. It reads known forms nearly as well (91.8% of the header fields against 93.9%) and the new ones better (75.7% against 55.9%, they are easier). But no limit could be proved at 1%.

**Why?** Three sure values on 95 documents. One has no label. Two are contract numbers on scanned pages, where the text stored inside the PDF has one wrong digit. The small reader copies it, very sure. The vision model, which sees the page, read both right.

**What I decided:** the service stays as it is. With both readers such a value goes to a person, because they differ. Without a GPU the small reader works alone, with limits that held on the first choice. **Why not switch that off?** A careful customer should do it (`null` for the limits in `limits.json`): then
nothing passes while the GPU is away. I say it in the README instead of hiding it. **What I learned:** a second split is worth more than a tenth metric.

## 37. Two small readers stay, one larger model does not replace them

**The test:** Qwen3-VL with 4 billion weights, trained like the one with 2 billion (`notebooks/open_questions_on_a_free_gpu.ipynb`, scored by `scripts/18_free_gpu_answers.py`). Alone it passes 40.1% at 1%, the pair 82.7%. Inside the pair it changes nothing (82.3%).

**What I decided:** nothing changes in the service. **Why not take the 4 billion into the pair anyway?** It reads the header fields equally well (96.4%) and whole lines a little better (84.3 against 81.9%). For that it needs twice the memory and more than twice the training time.
**What speaks against my result:** for the larger model alone it hangs on one station name that can be read two ways. If that counts as right, it passes 81%, but with 9 of 971 wrong instead of 3 of 989. So the honest sentence is "the pair makes fewer sure mistakes", not "a larger model is useless".

**A mistake that this uncovered:** I had written that the vision model alone may pass nothing. Six dates without a label counted against it, and not against the pair, because only the pair can say where on the page it read them. Now every reader is judged on the same values, and the
vision model alone gets 39.9%. **What I learned:** when a comparison comes out as clearly as "83 against nothing", check first whether both sides were measured in the same way.

## 38. With other forms kept away, the 1% cannot be proved

I trained both models again with the second choice of forms. The reading holds (vision model 96.0% of the header fields on known forms, 85.9% on new ones). The promise does not: no limit could be proved at 1%, so nothing would pass. At 5%, 84% pass and 10 of 685 differ from the labels.

**Why?** 1% needs 299 values without a mistake. One form prints no campaign dates, so only 281 numbers could pass at all. And four of the surest values have a label that is missing or cut.

**What I decided:** the 83% stays the headline, because I had fixed that rule before the run, and this result stands next to it in the README. The limits in the service stay too. They come from the first choice, where the proof worked. **Why not put both choices together and publish the mean?**
They are two different systems with other training documents. A mean of "83%" and "nothing" describes neither. **Why not just take 2% or 5%?** Then I would choose the promise after seeing the result.

**What I would do for a real customer:** 150 to 200 documents for the limits, with labels checked by hand first. With 130 and corrected labels, a limit for the numbers could be proved in all of 1,000 divisions. For names only in 27%, so names would stay with a person at first.
