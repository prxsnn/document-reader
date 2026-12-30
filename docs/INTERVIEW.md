# Interview pack

Every number comes from `results/`. Say only what you can defend. The long version of all checks is in [`EVALUATION.md`](EVALUATION.md). If asked, say "I built this with an AI assistant and can explain every decision". Then show it.

**How to practise:** cover the answer, say yours out loud, then compare. Each answer starts with a picture. If you remember the picture, you can rebuild the rest.

## 1. The two-minute explanation

![What each step of the rule adds](../results/figures/steps.png)

> **The problem.** A model reads invoices and is right 95% of the time. That sounds good, but nobody knows which 5% is wrong. So a person still checks everything, and the model has saved nothing.
>
> **The idea.** Think of airport security. It does not search every bag. It lets most through, and it knows how many dangerous ones slip by. My reader does this with values: it decides which ones may skip the person.
>
> **How it works.** Two very different models read every page. A small one, 23 million weights, sees the words and where they stand. A fine-tuned vision model, Qwen3-VL-2B, sees the picture. Like two witnesses: if both say the same, it is probably true. Then come four checks: do I know this
> form, is the value possible, are the readers sure enough, and do the lines add up to the total. How sure is enough was measured on 97 other documents, so that at most 1% of what passes is wrong.
>
> **The result.** On 134 invoices of known forms, 83% of the header values skip the person. 3 of 989 differ from the labels, and on the page those three are right.
>
> **What surprised me.** On forms it has never seen, the first model is just as sure and wrong 1 time in 5. A better model did not fix that, it only made more values pass. So a guard recognises the form first, and a new form goes to a person.
>
> **What it can't do.** No invoice is finished without a person yet. The money is: in 76% of the documents the number, dates and total pass, and in 42% all line amounts too. And when I trained everything again with other forms kept away, the reading was as good, but the 1% could not be proved. 100 documents are too few for that proof.

**In 30 seconds:** the problem, the two witnesses, "83% skip the person, 3 of 989 differ from the labels", and the new forms.

## 2. Evaluation, the questions that always come

### How did you evaluate your model?

*Picture: four boxes that never mix. Learn, set the limit, test, and the unknown.*

I split 641 documents by form, not at random. 200 to train, 100 to set the limits, 140 with known forms to test, 201 with forms that training never saw. For reading I use F1. But the main measure is what the customer buys: how many values skip the person, and how many of those are wrong.

- **"Why not just accuracy?"** 95% accuracy doesn't say which 5%. And most empty fields are easy, so they lift accuracy.
- **"Why not a random split?"** Invoices of one station look like twins. A random split puts one twin on each side, and the test only shows that the model knows the twin.
- **"Why is the test only 134 documents?"** 140, of which 6 have no text in the PDF. That gives 1,196 values. With 3 differences in 989, the true rate is at most 0.8%, with 95% confidence. It is enough for this promise, not for one per field.

### 3 of 989. How do you know the labels are right?

*Picture: a teacher who marks an exam with a wrong answer key.*

I didn't trust them. The three differences were looked up on the pages, and the reading is right each time: two dates have no label at all, and one label stops in the middle of an address. Then the other side: 100 random values that count as right were compared with the page. All 100 were right.

- **"Is 100 enough?"** It shows that at most 3% of those labels can be wrong, not that none is. For more, I would check more.
- **"So your error is zero?"** No. Zero seen is not zero. 0 of 989 still fits a true rate of 0.3%.
- **"Why do you still say 3?"** Correcting only the labels that are against me would be choosing my result. So I leave the labels alone and explain the three.
- **"Did you change any labels?"** Yes, one kind, and I say it first. 15% of the date labels were cut in half by the scanner, like `09/15/`. A rule joins them from the printed text. It was written before any model and never sees a reading. With the labels exactly as published, 41 of the 989 differ: 38 of them are such half dates.
- **"What about values without a label?"** 10 were left out and counted openly. If all 10 were wrong, the error would be 1.1% instead of 0.3%. Looked up on the pages, all 10 are right.

### Was that one lucky split?

*Picture: shuffle the same cards 1,000 times and deal again.*

I drew the documents for the limits 1,000 other ways. In 42% of the cases the 1% could not be proved. That scared me. Then I saw that these were exactly the cases with one certain document, the one whose dates have no label. With the three wrong labels corrected it always works, and 84% pass on average, 81 to 87%.

- **"Why can one document do that?"** To prove "at most 1%" with no mistake you need 299 values. With one mistake 473, with two 628. 97 documents have about 350 numbers. So there is no room for even one.
- **"And the models, are they one run?"** No, two. See the next question. It is the most honest one in this pack.

### You trained it twice. Was the second result the same?

*Picture: a bridge test. The bridge holds, but you had too few trucks to prove how much.*

No, and I say it before they find it. I trained both models again with other forms kept away. **The reading was as good:** the vision model has 96.0% of the header fields on known forms, against 96.4%. **The promise failed:** at 1% no limit could be proved, so nothing would have passed.

- **"Why?"** To prove 1% I need 299 values without one mistake. In the second choice there is a form without campaign dates, so only 281 numbers could pass at all. And four of the surest values have a label that is missing or cut.
- **"So the readers were right and the labels wrong?"** Mostly, not always. With a limit of 5%, 84% pass and 10 of 685 differ from the labels. I looked at all ten pages. Six are right. Four are not: once both readers were sure that there is no agency, and it was printed there.
- **"Then your 83% is luck?"** The reading is not. The proof partly is: 100 documents to set the limits are at the edge, and the first choice fell on the good side. That is why both results stand in the README.
- **"Why do you still show the 83% first?"** I fixed that before the second run: the first choice is the headline, the second stands next to it, whatever it says. Choosing afterwards would be cheating in both directions.
- **"How would you fix it?"** 150 to 200 documents for the limits, with the labels checked by hand first. With 130 and corrected labels, the numbers could be proved in all of 1,000 divisions, the names only in 27%. So I would start a customer with numbers and let people check the names.

### Why did the small model fail alone on the second choice?

- **The reason.** *Picture: a photo with a wrong caption.* On two scanned pages, the text stored inside the PDF has one wrong digit in the contract number: the page shows a 3, the text says 9. A model that reads the words sees only the caption. The vision model looks at the photo, and it read both right. That is my best argument for two readers.

### Is there leakage?

*Picture: did somebody see the exam paper before?*

I looked for it. 2 of 140 test documents share a contract with training. 24 share most of their text, the same printed terms. Without all of them: 81.5% pass, 3 of 778. The real weak spot is names. The model knows many advertisers from training. For new names 69% pass instead of 83%, with 1 of 180 wrong.

- **"Did Qwen see these documents before?"** I can't check that. They are public files. Before my training it read 66% of the header fields, so it did not know the answers by heart.
- **"Did you look at the test while you worked?"** Yes, and I say so. Three rules came after a look at mistakes in the test. None has a number to tune, no limit was chosen on the test, and they mostly make the service stricter. But the test is no longer fresh. The next version needs new documents.

### Two models agree. Why do you need all the rest?

*Picture: two witnesses who went to the same school make the same mistake.*

On known forms agreement alone is already good: 9 of 1,095 wrong. But on new forms 65 of 870 agreed values are wrong, because both learned from the same forms. That is what the guard is for. And on known forms, agreement on names could not be proved below 1% (2 wrong of 418). With a limit it could (0 of 380).

- **"You multiply the chances as if they were independent."** Right, and they are not. I tested the most careful formula instead, where agreement only gets the lower of the two values. Then 79% pass instead of 83%, with the same 3 differences. So the result doesn't hang on it.
- **"Is the sureness calibrated?"** On known forms nearly: 3.6 points off on average. On new forms 17.6, but mostly in the harmless direction, less sure than needed. I don't need "0.99 means 99%". I need a good order, because the limit is found by counting mistakes.

### How did you choose 1%, and what does "95% confidence" mean?

*Picture: walk down a staircase and stop at the first broken step.*

I sort the values from most to least sure. After each step down I ask: with this many mistakes, how bad could the true rate be? As long as the answer is below 1%, I go on. At the first failure I stop. 95% means: if I did this again and again with new documents, the promise would hold at least 19 times in 20.

- **"Why not take the best limit of all?"** Trying all and keeping the best finds one that only looks good by luck.
- **"Which formula?"** Clopper-Pearson. It uses the binomial distribution directly, so it also works with 0 mistakes. The usual formula says "plus or minus nothing" there.
- **"Values of one invoice belong together."** True, so the 95% is approximate. I also drew whole documents again: 78 to 87% pass, 0 to 0.8% wrong.
- **"Is the total below 1% too?"** Not proved. The promise is for all numbers together. For the total alone it is 0 wrong of 187, so at most 1.6%.

### Why is LMDX better than you? 78 against 64.5

*Picture: a bicycle and a truck.*

LMDX is a large language model. Mine has 23 million weights and reads a page in 0.12 seconds on 4 processor cores, without a GPU. On this benchmark it is 14 points behind LMDX and 18 ahead of LayoutLMv2, which is several times larger than mine. For the approvals I need two readers that fail in different ways, not the best single one.

- **"Beating LayoutLMv2 with a tiny model sounds wrong."** I built mine for this one kind of document. I sort the words into rows, and a second output says where an invoice line starts. The LayoutLM numbers in the paper are weak on whole lines (25 of 100 on the mixed test), and lines dominate this score. So it is a win of
  the preparation, not of the network.
- **"Did you use the same rules?"** The benchmark's program, labels and splits. My first score was 53.8, because the program wants the fields of a line in the order of the scanner's text. I had to learn how it counts before comparing.

### What did fine-tuning really change?

*Picture: a good reader who does not know your form yet.*

On 40 documents each: header fields from 66 to 95% on known forms, and from 64 to 81% on new ones. Whole lines from 0 to 71%, but that one flatters me. When I read the untrained model's text with patience, it had 53% of the line amounts already, only in the wrong format. After training 93%.

- **"Would a better prompt do it too?"** Hardly, with this small model. I showed it two pages with their right answers first. On 40 new forms, header fields went from 64.1 to 64.8%, training brings 81.3%. Whole lines went from 2.5 to 4%. A larger model may use examples better. The one with 8 billion weights did not fit on the free GPU.
- **"Why not a big model from an API?"** Three reasons to own a small one: invoices don't leave the company, the cost per page is fixed, and I get a chance for every token. But I haven't measured a really big one on these documents, only one of twice the size. If it reads better, it can replace the second reader, and the approval works the same.

### Did it learn to read, or did it learn the forms by heart?

*Picture: a student who saw last year's exam. To find out, you ask something that was not in it.*

So I looked only at the 40 documents whose forms it never saw. 36 are read better after training, 3 worse. And inside them, only at names and addresses that never stood in a training document: 62 of 139 right before, 89 after. It cannot know those by heart.

- **"Then what did it learn?"** Mostly what the fields mean. Before, it invented things: 36 values on the 40 known forms that are not there, 30 of them an agency that does not exist. After: 2. On new forms 51 became 17.
- **"And no memory at all?"** Some. On known forms, names it saw in training pass more often (83 against 69%). And known forms gained 29 points, new ones 17.
- **"Why is the gain on new forms smaller?"** There it learned the fields, but not where this form prints them. And what counts as "product" or "station" is a habit of each form.

### How do you prove that two readers are better than one larger model?

*Picture: one very good witness, or two normal ones who never met?*

First, why two at all: in 13 of 589 documents the contract number stored inside the PDF is not the one of the label. A reader of words can't see that, a reader of pictures can.

Then I tested it. I trained a model of twice the size, 4 billion weights, on the same 200 documents, and gave every reader its own limits from the same 100.

| Known forms, at most 1% wrong | Passes | Wrong |
| --- | ---: | ---: |
| Layout model alone | 40% | 3 of 474 |
| Vision model alone, 2 billion | 40% | 3 of 477 |
| Vision model alone, **4 billion** | 40% | 2 of 480 |
| **The two small ones together** | **83%** | **3 of 989** |

All single readers stop at the same place: numbers pass, names don't. Each has a sure mistake in a name, and nobody objects. My problem is not how often a model is wrong, it is whether it knows when.

- **"Is that a clear win?"** Be careful here. For the larger model it hangs on one station name that can be read two ways. If it counts as right, that model alone passes 81%. But then 9 of 971 are wrong, three times as many as with the pair. So I say: the pair makes fewer sure mistakes.
- **"Why not put the larger one into the pair?"** I tried. 82% pass, the same. It costs twice the memory and more than twice the training time.
- **"And a really large one?"** Not tested. The one with 8 billion weights did not fit on the free GPU.
- **"Did this test change anything you had said before?"** Yes. I had written that the vision model alone may pass nothing. It was judged more strictly than the pair: dates without a label counted against it only. Now all are judged on the same values, and it passes 40%.
- **"They differ. Why not take the surer one?"** I counted: on known forms it is right in 73 of 101 such cases. Without a limit, 28 more wrong values would pass. In 14 cases neither is right. So a person looks, always.

### Only nine known forms. Why not simple templates?

*Picture: a stencil. You lay it on the form and read through the holes.*

Good question, so I built it: no learning, just copy from the places where the most similar training documents had their fields. On known forms the stencil gets 87.5% of the header fields, my small model 93.9%, the vision model 96.4%. On new forms the stencil falls to 29%, the vision model stays at 84%.

- **"So your model adds only six points?"** On known forms, yes. That is half of the stencil's mistakes. The rest of its value: whole lines, a sureness for each value, and learning a new form from 10 documents.
- **"Could the stencil be the second witness?"** Nearly. 86% would pass by agreement instead of 91%, with 8 instead of 6 wrong.
- **"When did you build it?"** Late, in the review. It should be the first thing. It shows how much of a result is the model and how much is an easy task.

### Did you use Ragas or DeepEval?

No. They judge written answers with a language model. Here every value has one right answer, so I can compare directly. Exact numbers beat a judge when you can have them.

## 3. One failure, told well

**The headline that was not true.** (Say it in this order: what I believed, how I found out, why it happened, what I changed.)

> My headline was 85%, with 4 mistakes in 1,011. I had checked it many times. Then I read my own project like a stranger and compared every sentence with the code. The README said "if the two readers differ, a person looks". The code didn't do that. It only made the value less sure, and the limit was so low that seven
> values passed anyway. One was a contract number with five digits instead of eight, the only passed value in the test that was really wrong.
>
> And the script that measured the result did not have a rule that the service has. So I had measured something that nobody runs.
>
> The reason was the same for both: the rule was written in two places. Now one function decides for the service and for the measurement, and a test checks it. The honest number is 83%. It is lower, and I trust it more.

**What they may ask next**

- **"How do you stop it from happening again?"** One function for both, and tests that build two readings that differ and check that nothing passes.
- **"Did you hide the old number?"** No, it is in the decision log, entry 29 and 30.

**A second one, if they want more:** all my limits were proved on the words of the benchmark's scanner. The service reads the words inside the PDF. The first time I ran it end to end, header fields fell from 96 to 91% and no limit held. Pages lay on their side, commas landed in the wrong row. Lesson: measure on exactly what the
service gets.

## 4. Documents, from the beginning

**What is this field called?** Intelligent document processing: a document comes in, data comes out that a program can use. Three steps: read the characters (OCR), find what they mean (extraction), check it. This project is about the second and the third.

**OCR or document understanding?** *Picture: OCR is a person who can spell, but does not know what an invoice is.* It gives you `12,055.00`. Understanding says: that is the total, not the price of one line.

**Classification or extraction?** Classification puts one label on the whole page. Extraction picks values out of it. I do both: the guard asks "do I know this form?", the readers pick the values.

**Why not take the text from the PDF and give it to a language model?** The text loses the table. In the file's own order, only 52% of the invoice lines stay together. A scan has no text at all. And the answer comes without a place on the page, so nobody can check it quickly.

**A two-column invoice?** *Picture: a newspaper. Read straight across, and you mix two stories.* The small model gets the place of every word, so it learns that "left block" and "right block" differ. The vision model sees the gap.

**What is a key-value pair, and a header field?** "Order #" is the key, `2519548` the value. Header fields appear once per document, such as contract number or total. Invoice lines repeat.

**Handwriting?** Not tested, and I say so. The small model only sees printed text, the vision model would see the pen. If a pen changed a number, they differ, and a person looks. If only the pen says it, the small one finds nothing, and a person looks too.

**Dates and amounts in different formats?** For the score, `06/02/20` and `6/2/2020` are the same day, and `$1,250.00` equals `1250`, to one cent. The benchmark also forgives a swapped day and month. For passing I don't: there both readers must have the same letters and digits.

**A field that is not there?** The model writes a dash, and that counts as an answer with its own sureness. For F1: a missed value costs recall, an invented one costs precision, a right blank brings nothing. So blanks can't make my F1 look better.

**F1 with nine fields?** Count right, found and labelled values over all fields and documents, then calculate one F1. That is micro. An F1 of 96% does not mean that 96% of the documents are perfect: all nine header values are right in 102 of 134 (76%).

## 5. Data

**What was wrong with the data?** 15% of the date labels were cut in half: `06/02/` and `20-06`. The scanner had read `06/02/20-06/08/20` as three pieces. I joined them by a rule on the printed text, without any model, and I report both scores: 64.5 with the published labels, 69.6 with whole dates.

**Why rows?** A scanner reads a table column by column. In that order only 52% of the invoice lines stand together. Sorted by height 99.7% do.

**The benchmark has a test for unseen forms. Why your own?** Many TV stations use the same billing program. 91% of its "unseen" documents look like a training document. So I grouped all documents by the form's printed words and kept whole groups away. Header fields fell from 94 to 32%. That was the moment the project changed.

**How many different forms?** 36. Nine in training, 27 new. But two of the new ones are 137 of the 201 documents. If each form counts once, the vision model has 78% on new forms instead of 84%.

## 6. The guard and new forms

**How does it know a form?** *Picture: you recognise a tax form by its printed words, not by the names in it.* It makes words like `invoice@3`: a printed word and its place on the page. Then it compares them with the training documents (TF-IDF and cosine likeness).

**Isn't that test circular? You chose the new forms with the same likeness.** Partly. So I added 1,915 documents of another type that had no part in it. None got through. And I looked at the border: just above the guard's limit 0 of 138 passed values are wrong, just below it would be 8 of 182.

**So every new supplier means full manual work?** At first, yes. Then the corrections teach the form. With 10 corrected documents and 90 seconds of training, the header fields of the layout model went from 62 to 93%.

**A known form that changes a little?** It can get past the guard. Then the sum, the agreement and the random 2% are the net. The guard looks at the first page only.

**Why did a better model make more silent mistakes?** Training with moved pages lifted new forms from 32 to 55%. But the model also became surer. Without the guard 72% passed instead of 46%, and still 1 in 5 was wrong.

## 7. Lines and the sum

**Why do whole lines never pass?** A line is right only if all its parts are, and many labels are missing or wrong. Even the surest lines disagree with the labels too often to prove 1%.

**But the amounts pass?** *Picture: a shopping receipt.* If the items add up to the total, you don't check each price. On the test this passes 934 amounts in 58 documents. Three differ from the labels, and on the page they are right.

- **"Two mistakes could cancel each other."** They must have exactly the same size. I saw none.
- **"One line?"** Then it proves nothing: a reader that takes the total for the line always adds up. I found that case, so two amounts are needed.
- **"What does it miss?"** A line of $0. It happened once.
- **"Would it work on new forms?"** It looks like it: right in 60 of 60 documents. Arithmetic doesn't care about the form. But I found it after I had seen those documents, so I haven't switched it on there. It is my next test.

## 8. The models

**Walk me through the small one.** Each word gets eight vectors added up: the text, the four sides of its box, width, height, and its row. Six layers of attention. Two outputs per word: which field it belongs to (B, I or O), and whether a new line starts here.

**Why so small?** It trains in 30 minutes on 4 processor cores, so I could try many ideas. And it can only point at words on the page, so it never invents a value.

**How is that different from LayoutLMv2?** LayoutLMv2 also looks at the picture, has about 200 million weights and learned from millions of pages. Mine has 23 million, no picture, and starts from a small text model (MiniLM). In exchange it knows the row of each word and where a line starts.

**What is multimodal fusion?** Joining two kinds of information. Early: in one model, as when I add the vectors for the place to the vector of the word. Late: two models finish, then you compare. I do both.

**How sure is a text model of a value?** Each token has a chance. I take the lowest one in the value, plus the token after it, which shows that the model was done. A chain is as strong as its weakest link.

**The vision model reads better. Why not use it alone?** Alone it passes 40%, the same as the small one: the numbers, but no names. A few of its mistakes in names are as sure as its right answers. Both together pass 83%. The gain is in the comparison.

**Can it invent values?** The vision model can. So a value that is not found among the printed words counts half, and the other reader must agree.

## 9. The vision model, LoRA and memory

### How does a vision-language model read a page?

*Picture: cut the page into postage stamps, describe each stamp with numbers, and lay the stamps into the sentence.*

```mermaid
flowchart LR
    P["Page<br/>1.3 million pixels"] --> S["5,078 patches<br/>of 16 x 16"] --> E["Visual encoder<br/>24 layers"] --> M["4 neighbours become 1:<br/>1,270 tokens"] --> L["Language model<br/>28 layers"]
    Q["Question as<br/>text tokens"] --> L --> A["advertiser: ...<br/>one token at a time"]
```

1. **Patches.** The page is cut into squares of 16 x 16 pixels. Each becomes a vector.
2. **Visual encoder.** A transformer in which every patch looks at all others. After it, a patch "knows" that it is part of a 7 in a table.
3. **Merge.** Four neighbours become one token, and a small network brings it to the size of a word vector. That is the bridge between picture and text.
4. **One sentence.** The picture tokens stand in the prompt where the picture belongs. From here on, the language model treats them like words, and attention lets the answer look back at the right place.

- **"What are positional embeddings?"** Without them, attention sees a bag of patches. They say which row and column a patch has. For text it is only the order.
- **"What is alignment?"** In training on pictures with text, the vector for a picture of a "7" and the word "7" learn to fit together. That happened at Qwen, not here.
- **"Something special in Qwen3-VL?"** It also hands details from the middle of the visual encoder (layers 5, 11 and 17) to the first layers of the language model. They call it DeepStack. It helps with small print.
- **"What does a sharper picture cost?"** Tokens grow with the area. Twice the width and height is four times the tokens. I took 1.3 million pixels: small print stays readable, and a page is about 1,270 tokens. I did not test other sizes.
- **"Limits of a small one?"** It reads well and reasons badly. It should not add up the lines, so a program does. And it is sure when it is wrong.
- **"How do you stop invented values?"** Three nets. It may answer with a dash. A value that is not among the printed words counts half. And the other reader, which can only point at words on the page, must agree.

### Why Qwen3-VL-2B?

It reads whole pages, its licence is free (Apache 2.0), and it can be trained on a free GPU with 16 GB. I also trained the one with 4 billion weights. It reads header fields equally well (96.4% on known forms, 82.5 against 81.3% on 40 new ones) and whole lines a little better (84 against 82%), for twice the memory and more than twice the training time. So the small one stays. The one with 8 billion did not fit on the free GPU.

### What does 2B mean, and how much memory is that?

*Picture: weights times bytes. Nothing more.*

2B is two billion weights, exactly 2.13 billion here: 1.72 in the language part, 0.41 in the visual part.

| Format | Bytes per weight | This model | In one sentence |
| --- | ---: | ---: | --- |
| FP32 | 4 | 8.5 GB | Exact, slow, used for the small LoRA matrices |
| FP16 | 2 | 4.3 GB | Small range (up to 65,504), so training needs a loss scaler |
| BF16 | 2 | 4.3 GB | Range of FP32, fewer digits. Needs a newer GPU to be fast |
| INT8 | 1 | 2.1 GB | 256 steps and a scale per block |
| 4 bits | 0.5 | 1.1 GB | For large models on small GPUs |

- **"Is that all?"** No. While it writes, it remembers keys and values of every token: about 0.1 MB per token here, so 0.3 GB for a page of 2,500 tokens. Six pages at the same time are almost 2 GB.
- **"And training?"** Full training with Adam needs for each weight: the weight, its gradient and two memories, all in FP32. That is 16 bytes, so 34 GB. LoRA keeps 4.3 GB frozen and pays the 16 bytes only for 17 million weights, 0.3 GB. Plus the activations. That is why it fits.
- **"FP16 or BF16?"** Training in FP16, because the free T4 has no fast BF16. The demo runs in BF16.

### Explain LoRA

*Picture: a printed book with a thin sheet of corrections. The book stays, only the sheet is written.*

```
new layer = W x  +  (alpha / r) · B (A x)        W: 2048 x 2048, frozen, 4,194,304 numbers
                                                  A: 16 x 2048 and B: 2048 x 16, together 65,536 (1.6%)
```

- **"What do A and B do?"** A presses the input down to 16 numbers, B spreads them out again. The change BA can only have rank 16.
- **"Why does B start at zero?"** Then the first step starts exactly at the published model. If A were zero too, no gradient would reach either.
- **"Rank?"** How many independent directions the change may have. Higher: more can be learned, more memory, and more room to learn 200 documents by heart.
- **"Alpha?"** A volume knob. The change is multiplied by alpha / r. I have alpha 32 and rank 16, so 2. If you double the rank and leave alpha, the volume halves. That is why people quote both.
- **"Which layers?"** All seven matrices in each of the 28 language layers: query, key, value, output, and the three of the feed-forward part. 17.4 million weights, 0.8% of the model.
- **"Why not the visual part?"** It could already read the letters. What had to change is which text it picks and how it writes it. I did not test the other choice.
- **"What is parameter-efficient fine-tuning?"** The family name: change few weights and leave the rest. LoRA is one of them. Prompt tuning and adapters are others.

### How did you train it?

200 documents, 516 pages, three rounds, four pages per step: 387 steps. Rate 0.0001, slowly up in the first 5%, then down. The loss counts only the answer, not the question.

- **"How did you choose these values?"** Common starting values. I did not search, because each run takes a GPU session. So there may be more in it.
- **"How did you notice overfitting?"** Honestly: not during the training. I only saw the training loss. It fell from 0.13 (average of the first 43 steps) to 0.02. I should have read some of the 100 other documents after each round and stopped at the best. What I have is the test after it: 96% on other documents of known forms, 84% on new forms. That gap is the
  overfitting that matters, and the guard exists because of it.
- **"Why 200 documents?"** It is the largest training size of the benchmark, so I can compare. And 200 corrected invoices is what a company can really give you.
- **"What happens with a small training set?"** The model learns it by heart. LoRA, few rounds and a test on new forms are the answer to that.

## 10. The service

**One invoice, from start to end.** Open `examples/known-form-wrong-total.pdf` in the demo. The form is known. The total is read as $13,055.00, very sure. The lines add up to $12,055.00. So the total and all lines go to a person. Most other header values pass, because both readers agree. The person sees the page with a box around each value and the reason.

**How would you notice in daily work that the promise breaks?** 2% of the passed values go to a person at random, and `GET /quality` counts them. If 5% were wrong, it would show after about 400 documents. If 2%, after about 1,800. That is slow, so a new customer should start with 20%.

**What if the GPU is down?** The small reader works alone with its own limits, and names go to a person again. But it can't see a wrong digit in the PDF's own text, and with other forms kept away its limit could not be proved. A careful customer switches this off: set the limits in `limits.json` to `null`, and everything waits for a person or for the GPU.

**What if somebody hides other text in a PDF?** The small reader sees the hidden text, the vision model sees the picture. They differ, so a person looks. That is one more reason for two readers. Without the GPU this protection is missing.

**100,000 documents a day?** Several reader processes behind a queue, Postgres instead of SQLite, files in object storage. The small reader needs 0.12 seconds a page on 4 cores, so 300,000 pages take 10 hours on one such machine. The vision model needs GPUs, and that is the real cost.

**What broke when it went online?** "No CUDA GPUs are available", although there was one. The free GPU service copies the main process for each question. My small model had asked there how many GPUs exist, the driver remembered "none", and every copy inherited it. I gave the small model its own process.

**How is it tested?** 77 tests: dates, rows, limits, sums, two readers that differ, a page turned in all 16 ways, and the whole service with a fake reader.

## 11. Short definitions

| Word | In one sentence |
| --- | --- |
| Precision, recall, F1 | How much of what I found is right; how much of what is there I found; F1 is low if one of them is low |
| Micro and macro F1 | Micro counts all values together, macro gives each field the same weight |
| BIO tags | B starts a field, I continues it, O is nothing |
| Calibration | Of the values with "0.9 sure", nine in ten are right |
| Distribution shift | The data in use differs from the data you tested on. Here: a new form |
| Clopper-Pearson | The highest true error rate that still fits the mistakes you saw |
| Conformal prediction | The same family as my limit. It gives sets that contain the truth with some chance. I need one number: the error among passed values |
| Vision-language model | Cuts the picture into patches, turns them into tokens, and a language model reads them |

## 12. They push back

Practise these out loud. Answer first, then open the hint.

1. "Google reads invoices. Why would I need this?" <details><summary>Hint</summary>Google sells the reading. You still have to decide which values nobody looks at, and that depends on your documents. The approval and the guard work with any reader that gives a sureness.</details>
2. "A person still opens every invoice. So what did you save?" <details><summary>Hint</summary>True, and I say it first. But the person looks at the program names in the lines, not at the money. If a company only books the header, 41% of the documents need nobody.</details>
3. "You changed the labels and then you score well." <details><summary>Hint</summary>The 64.5 uses the labels exactly as published. The 83% uses joined dates: a rule on the printed text, written before any model. Without it 41 of 989 differ, 38 of them because the label is half a date.</details>
4. "6% of the known forms are rejected too. Isn't that waste?" <details><summary>Hint</summary>Yes, it is the price, and it is a setting. Compare the cost of a look with the cost of a wrong payment.</details>
5. "TV ads? We do insurance claims." <details><summary>Hint</summary>Other fields and labels: about 200 documents to train, 100 to 200 for the limits, and those checked by hand. The method does not know what an advertiser is.</details>
6. "Which part did you write yourself?" <details><summary>Hint</summary>Be honest about the assistant. Then offer to write `choose_limit` on the whiteboard.</details>
7. "What would you do with one more month?" <details><summary>Hint</summary>New documents that nobody has looked at. Test the sum rule on new forms. 150 to 200 of them for the limits, with labels checked by hand, because the second training could not prove 1%. Correct the line labels, so that a limit for lines can be tried.</details>

## 13. The numbers on one page

| | |
| --- | --- |
| Documents | 641: 200 train, 100 limits, 140 known forms, 201 new forms |
| Header values that pass, known forms | **83%** (989 of 1,196), documents drawn again: 78 to 87% |
| Differ from the labels | **3 of 989** (0.3%, at most 0.8%); on the page all 3 right |
| 100 random passed values, looked up | 100 right |
| One reader alone: layout model, vision model, vision model of twice the size | 40%, 40%, 40% |
| Trained again with other forms kept away | reading as good (96.0% known, 85.9% new); 1% **not provable**; at 5%: 84% pass, 10 of 685 differ, 4 really wrong |
| Number, dates and total pass | 76% of the documents |
| The same and all line amounts | 42% of the documents |
| New forms without the guard | layout model 19% wrong, both 3.0% wrong |
| Fine-tuning, header F1 (40 documents each) | 66 to 95% known, 64 to 81% new |
| All test documents, header F1, vision model | 96% known, 84% new |
| Templates without learning, header F1 | 87.5% known, 29% new |
| Benchmark | 64.5; LayoutLMv2 46.3; LMDX 78.4 |
| The same 989 values from one reader alone | layout model 20 wrong, vision model 9 wrong, both 3 |
| Names never seen in training, new forms, before and after training | 62 and 89 of 139 right |
| A new form with 10 corrected documents | 62 to 93%, 90 seconds on a CPU |
