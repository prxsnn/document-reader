# Put it online for free

**First, on GitHub:** the trained model is too large for the normal upload. Open **Releases > Create a new release**, tag `v1.0.0`, and attach `models-small.zip`.

The demo runs on a Hugging Face Space with the free shared GPU (ZeroGPU). In December 2026, Hugging Face gives it to free accounts with a
confirmed email address that are older than 30 days. A free Space needs no card. **If a page asks for payment or marks Gradio as "Paid", stop
there.**

1. Unpack `models-small.zip` so that `models/small/reader.pt` exists. Or train it yourself, see [`DATA.md`](DATA.md).
2. Copy the folder `vision` that the notebook made from your Google Drive to `models/vision`. The file `training.pt` in it is not needed. Without this folder, the demo uses the small reader only.
3. Run `python deploy/make_space.py`. It collects the files in the folder `space-upload`.
4. On Hugging Face choose **New Space**, name `document-reader`, license **mit**, SDK **Gradio** with the **Blank** template, hardware
   **ZeroGPU**, visibility **Public**.
5. In the Space open **Files**, then **Contribute** or **Add file**, then **Upload files**. Drag in everything **inside** `space-upload`, not
   the folder itself. `README.md` replaces the one that is there.
6. Before you commit, check that the list shows paths such as `src/document_reader/small.py` and `models/small/reader.pt`. If the folders are
   gone, use the command below instead.
7. Commit. The first start takes a few minutes. Then try the three example documents.

The same upload from a terminal, inside `space-upload`:

```
pip install -U huggingface_hub
hf auth login
hf upload YOUR-NAME/document-reader . --repo-type space
```

`hf auth login` asks for a token with write access from [your settings](https://huggingface.co/settings/tokens). Keep it to yourself.

If the build fails, copy the last 20 lines of the log.

Good to know before you share the link:

- Visitors' files are deleted after half an hour. Still, the page is public, so nobody should send real invoices.
- A Space without visitors goes to sleep. Open it a few minutes before an interview.
- Every visitor has a little free GPU time a day, and hardly any without signing in. Then the small reader works alone on the CPU, and the page says why. For the three
  made-up examples, the page shows what the vision model read earlier.
- The small reader is fast enough on the CPU. Only the vision model books the GPU.
- The Space pins PyTorch 2.13.0, since ZeroGPU supports only some versions.
- The page was tested live on December 26, 2026: both readers, 8 of 9 fields of `known-form.pdf`, 14 seconds.
- The first start downloads Qwen3-VL-2B, about 4 GB. Later starts are quicker.

## As a service

`uvicorn document_reader.app:from_environment --factory --env-file .env` starts the API with the review desk. It keeps PDFs and the database in
`STATE`. One server process is enough for tens of thousands of pages a day with the small reader.
