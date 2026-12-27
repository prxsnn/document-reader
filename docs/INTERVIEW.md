# Interview pack

Every number here comes from `results/`. Say only what you can defend. For everything about data, splits, leakage
and testing, read [`EVALUATION.md`](EVALUATION.md) first. Say "I built this with an AI assistant and can explain every decision" if asked. Then show it.

## Level 1: tell the story

### 30 seconds

> Companies let models read their invoices, but then a person checks every value, because nobody knows which ones are wrong. My
> reader decides which values can skip the person. On invoice forms it knows, 85% of the header values pass, and 4 of 1,011 were
> marked wrong. Two models read every page, one from the words and one from the picture, and what both agree on is safe. The surprise was new forms. There,
> the first model alone would let 80% of the numbers through, and one in five of those is wrong. So I built a guard that notices a new form and sends it to a person.

### 1 minute

Add:

> The data is 641 real invoices and contracts for TV ads. I trained a small layout model, 23 million weights, on a CPU, and fine-tuned a vision model, Qwen3-VL-2B, with LoRA on a free GPU. On the
> benchmark's own program the small one scores 64.5, where published models five times its size have 46 or less. But the interesting part comes after the model. I
> use 100 labelled documents to set a limit on its confidence, with a statistical bound. That promise holds only for documents like those 100. The
> benchmark's test for new forms did not show the problem, because 91% of its "unseen" documents look like a training document. I made a harder one, and
> there it broke. It broke a second time when I ran the real service, because the PDF's own words differ from the benchmark's.

### 3 minutes

1. **Problem (20 s).** 95% right sounds good. On 40,000 values that is 2,000 mistakes, and nobody knows where.
2. **Data (30 s).** Real scans. 15% of the date labels were cut in half by the scanner. I repaired them by rule and also report the published labels.
3. **Model (35 s).** Words in rows, eight vectors for each word, two outputs: which field, and does a new line start.
4. **Approval (35 s).** Sort by sureness, Clopper-Pearson bound, strict to loose, stop at the first failure. Amounts and dates apart from names.
5. **New forms (30 s).** Header fields fall from 96% to 55%. The promise of 1% became 20%. The guard compares the form's own words and their places.
6. **The real service (20 s).** On original PDFs, header fields fell to 91% and no limit held. Sideways pages, commas in the wrong row, other word cuts. After the fixes and three
   more rounds of training, 92% pass.
7. **What did not work (10 s).** No limit could be proved for whole invoice lines. They all go to a person.

### 5 minutes

Use the 3-minute version, then follow one invoice.

Show `examples/known-form-wrong-total.pdf` in the demo while you talk.

1. The PDF comes in. The direction of its letters says which way is up. The words and their places are sorted into rows.
2. The guard compares the first page with the forms from training. Its likeness of 0.60 is just above the limit of 0.57, so it is a known form.
3. The model names each word. "$13,055.00" is the total, and it is very sure.
4. The lines are added up. They give $12,055.00. So the total and all lines go to a person, however sure the model is.
5. The contract number and the dates pass. The advertiser passes only if the vision model read the same name and is sure enough. Without a GPU it goes to a person, because the first reader alone has no limit for names.
6. The person sees the page with a box around each value and the reason. Their correction is stored for the next training.
7. A random 2% of the values that passed also go to a person. That is how we would notice if the approvals went wrong.

Then open `new-form.pdf`. The total is right and its sureness is 0.999. Still nothing passes, because the form is new.

## Level 2: fundamentals

**What is token classification with BIO tags?**
Each word gets a label. B begins a field, I continues it, O is nothing. "Future Forward" as advertiser is B I. Two neighbouring values of the same
field stay apart because the second starts with B.

**Precision, recall, F1?**
Precision: how much of what I found is right. Recall: how much of what is there I found. F1 is their harmonic mean, so it is low if
one of them is.

**Micro or macro F1?**
Micro counts all values together, so invoice lines dominate. Macro is the mean over fields, so a rare field counts as much as a common one.

**What is calibration?**
Of the values with a chance of 0.9, nine in ten should be right. Networks are often too sure. I only need a good order, because
the limit is set on labelled documents.

**What is a confidence interval for a rate?**
The range of true rates that fit what I saw. Clopper-Pearson uses the binomial distribution directly, so it also works with 0 or 1 mistakes, where the usual
formula with the normal distribution says "plus or minus nothing".

**What is distribution shift?**
The data in use differs from the data the model was tested on. Here: a new form. Any promise from old data can then be void.

**What is LoRA?**
Freeze the model, add two thin matrices next to some layers, train only those. For a 2048 x 2048 layer at rank 16 that is 1.6% of the weights.

**How does a vision-language model read a page?**
It cuts the picture into patches, an image encoder turns them into tokens, and the language model reads those together with the question.

## Level 3: implementation

**Walk me through the reader.**
`rows_of` sorts the words. `windows` cuts long pages into overlapping pieces. The encoder adds word and position vectors. The two outputs give a chance
for each field and for a new line. `read` joins words to values, and values to lines.

**How do you handle a page with more words than the model can take?**
Overlapping windows. A word in two windows gets the mean of both scores.

**How is the limit chosen?**
`choose_limit` sorts the validation values by sureness. It starts with the strictest limit, computes the bound, and goes on while the bound is under the
allowed error. The last one that passes is the limit.

**How does the guard work?**
It builds words like `invoice@3`: a form word and its place on the page. Then TF-IDF and cosine likeness to the nearest training document. Its own limit lets in 95% of the validation documents.

**What does a person see?**
A list, least sure first. Each entry has the value, its box on the page, and the reason: new form, lines do not add up, not found, looks wrong, not sure enough, always checked,
or random check.

**What happens when two people work on the list at once?**
The first answer wins. The second person gets an error, not silence. SQLite takes one writer at a time, so for many people I would move it to Postgres.

**How did you test it?**
68 tests. Units such as dates, rows, limits and sums, and the whole service with a fake reader. One test turns a page in all 16 ways and checks that there is ink inside every word's
box. The models are measured by the scripts, on documents they never saw.

## Level 4: advanced

**You show 0.6% wrong for numbers. Can you promise 1%?**
Not from the test alone. 3 of 486 fits any true rate up to 1.6%. On all 231 documents that no model was trained on it is 3 of 847, so at most 0.9%. Values from one document are not
independent either. That is why a random 2% is checked for ever.

**The benchmark said it works. Why did the service fail at first?**
The benchmark's words come from a scanner, the service's words from the PDF. Same page, other cuts, other boxes, some pages sideways. The bound is only valid for the input it was measured
on. It is the same lesson as with new forms.

**Your limit on known forms is only 0.22. Does the sureness do anything?**
Little, on known forms. Once missing and impossible values are taken out, almost everything left is right. The guard and the simple rules do most of the work. The limit is there for the
day when a new model is weaker.

**You added the rule for missing values after looking at the test. Isn't that cheating?**
It is a weakness, and the README says so. The same mistakes were at the top of the validation list, and the rule is plain business sense. And I tested what it does: with both readers, the result without the rule is the same, 84.6% and 4 of 1,012 wrong.

**Why not conformal prediction?**
It is the same family. Conformal gives sets that contain the truth with some chance. Here the business question is a single number: the error among approved values. Learn-then-Test answers that directly.

**Training with moved pages made new forms much better, 32% to 55%. Then why is the danger bigger?**
Because the model also became more confident there. Before, 46% of the values passed without the guard, now 72%. The error among them stayed about
the same, 21% and 19%. So more wrong values pass. A better model does not replace the guard.

**Could the model's own confidence find new forms?**
Not here. I also tried distances between the model's inner vectors. They separate the two groups with an AUC of 0.957. The form's words reach 0.9997 and are easier to explain.

**Isn't your guard test circular?**
Partly. New forms were chosen with a likeness of the same kind. So I added 1,915 documents of another type that had no part in it: none got through. And I looked at the documents near the guard's limit. Just above it 1 of 143
passed values is wrong, just below it would be 9 of 188. So the limit stands in the right place.

**How would you handle a known form that changes a little?**
The guard may let it in. Then the sum check, the printed-on-page check and the random 2% are the net. I would also watch the mean likeness for each sender.

**Why is there no limit for lines?**
A line counts as right only if all its fields are. Even the surest ones disagree with the labels too often. When I looked, most of those were
missing labels, not wrong readings. With this many label errors, no limit can be proved. Better labels come first.

**Text model with places, or vision model?**
Both. The first is fast, cheap and never invents a value, because it can only point at words on the page. The second can read scans without a text layer and strange forms, but needs a
GPU and can invent. That is why an invented value is caught by looking for it on the page.

**Your vision model reads better. Why not use it alone?**
Because it could pass nothing. Some of its mistakes are as sure as its right answers, so no limit holds at 1%. The layout model alone passes 40% of the header values. Both
together pass 85%, with 4 of 1,011 wrong. The gain is in the comparison, not in the better model.

**What did fine-tuning change?**
On the same 40 known forms, header fields went from 66% to 95% and whole lines from 0% to 71%. The published model could read, but did not know which columns I wanted. On 40 forms that training
never saw, header fields went from 64% to 81%.

**What happens when the GPU is down?**
The layout model works alone, with the limits that were measured for it alone. So names and addresses go to a person again. The limits belong to the readers that took part, not to the
service.

**What went wrong when you put it online?**
The vision model never answered: "No CUDA GPUs are available", although a GPU was there. The free GPU service runs each question in a copy of the main process. The small model ran in the main process on the CPU, and the
library asked how many GPUs there are. The driver remembers its first answer, none, and every copy inherits it. I found the line by catching that one driver call, and gave the small model its own process.

**With both readers, new forms have only 2.6% errors. Why keep the guard?**
The promise is 1%, and 2.6% is not 1%. The limits were proved on known forms only.

**What would change at 100,000 documents a day?**
Several reader processes behind a queue, Postgres instead of SQLite, PDFs in object storage, and one limit for each large sender. The reader needs 0.12 seconds a page on 4 cores, so
300,000 pages take about 10 hours on one such machine.

## Level 5: they push back

Practise these out loud, one at a time. Answer first, then open the hint.

1. "Google reads invoices. Why would I need this?" <details><summary>Hint</summary>Google sells the reading. You still have to decide which values nobody looks at, and that depends on your documents. The approval and the guard work with any reader that gives a sureness.</details>
2. "Is 64.5 against 46 luck?" <details><summary>Hint</summary>Three splits: 64.6, 63.5 and 65.4, on the official test lists. The spread is far smaller than the gap. One training run per split, so say that too.</details>
3. "You changed the labels and then you score well." <details><summary>Hint</summary>The 64.5 uses the published labels. The repair is a rule on the printed text, no model takes part.</details>
4. "Your guard rejects every new form. So a new supplier means full manual work." <details><summary>Hint</summary>At first, yes. Then script 09: a few corrected documents teach the form. Ten documents lift header fields from 62% to 93%, in 90 seconds.</details>
5. "6% of the known forms are rejected too. Isn't that waste?" <details><summary>Hint</summary>Yes, it is the price, and it is a setting. Compare the cost of a check with the cost of a wrong payment.</details>
6. "TV ads? We do insurance claims." <details><summary>Hint</summary>Fields and labels change, 160 to 200 labelled documents for the limit. The method does not know what an advertiser is.</details>
7. "Which part did you write yourself?" <details><summary>Hint</summary>Be honest about the assistant. Then offer to write `choose_limit` on the whiteboard.</details>
8. "Tell me something that failed." <details><summary>Hint</summary>Addresses at 55% because of my own joining code. The first guard with inner vectors. The promise that broke on real PDFs. No limit for lines.</details>
