# Train the scoring model locally

**Storage reminder** — In the signed-in web app, Save and rank stores originals and extracted text in your database. Use authorized documents, then delete them from Saved resumes when done. Clearing the tab alone leaves the saved copies in place.

The web version has two models. A fixed quantized MiniLM encoder makes 384-dimensional vectors. A small nonnegative linear ranker combines three signals. The trainer changes the ranker, leaving MiniLM and Ollama unchanged. You need Python 3.12 and NumPy, not a GPU or an API key.

## Try the file format

From the project root, in a virtual environment:

    python -m pip install numpy==2.3.5
    python train.py training/train.json --test training/validation.json --out weights.json

These two tiny JSON files are synthetic format examples. Their agreement scores have no predictive value. Do not use their fitted weights for hiring.

## Build a useful dataset

1. Use synthetic or appropriately authorized resumes. Remove names and irrelevant personal attributes. Define job-specific requirements and what counts as evidence before reviewing results. Start with several job families, 20 or more different jobs and at least 10–20 candidates per role if possible.
2. In New review, enter requirements, select the resumes, and run MiniLM. Verify that the runtime reads WebGPU or CPU · WASM. In Settings choose Export training features. Keep a separate file per job. The file contains only three numeric features per row, in current rank order, and a null grade. Store this data outside Git. Do not mix keyword-only and semantic reviews.
3. Have independent reviewers grade evidence without seeing the model scores. Reconcile disagreements. Preserve row order when mapping the grades back to each exported file. Use integers 0 (no support), 1 (weak), 2 (substantial) or 3 (strong). Use every grade only as appropriate. Each job needs at least two distinct grades. Do not use hiring, rejection, protected traits or school prestige as labels. Include realistic hard cases such as a keyword list without project evidence.
4. Split by job and candidate so no person, duplicate or near-identical job appears across partitions. Keep a final untouched test set. The script rejects file reuse, but it cannot detect repeated candidates because exports omit identity.

    python train.py data/job1.json data/job2.json --test data/holdout.json --out weights.json

5. Read the default and fitted mean pair agreement. Each unequal-grade pair within the same job is a comparison, ties in score receive half credit and each job counts equally. The trainer uses a pairwise logistic objective with a small penalty for moving far from defaults. Prefer default weights unless held-out performance improves consistently. Check top-10 ranking, missed qualified candidates, layout failures and differences across lawful evaluation slices. This setup has no evidence that a weight change will generalize.
6. Choose Settings → Import weights and select weights.json. The app validates the schema, recomputes scores, and clears earlier answers. Weights apply only to this tab. Use defaults to roll back. Keep an offline record of encoder revision, label rubric, dataset split and validation results.

## Signals and limitations

The three numbers are the fraction of unique job terms found anywhere, the mean best passage similarity per requirement passage (floored at zero), and coverage inside detected experience/project sections. Imported weights sum to 1. Without a working encoder the lexical weights are renormalized. The score measures textual evidence, not a probability or hiring recommendation. PDFs with unusual layouts or ambiguous headings can alter scores. A match can reflect negation. Always inspect the quoted text.

This trainer only changes web ranking. For Q&A improvements, separately label question, correct document ID, page, supporting text and whether a question is unanswerable. Hold out documents and track evidence recall, citation precision and abstention. Changing the encoder requires a compatible ONNX model, tokenizer, vector size and pooling, plus rerunning those evaluations and regenerating ranker features. Do not import arbitrary model code.
