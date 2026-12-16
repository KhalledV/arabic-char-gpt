# Arabic Character-Level GPT, built from scratch in PyTorch

A decoder-only Transformer language model (~10.8M parameters) written from scratch in PyTorch and trained on a custom Arabic text corpus. It reads Arabic one character at a time and learns to predict the next character, which lets it generate new Arabic text.

> **Open in Colab:** upload `arabic_char_gpt.ipynb` to [Google Colab](https://colab.research.google.com/), select a **T4 GPU** and run the cells in order.

## Pipeline

```
raw text -> cleaning -> character tokenizer -> chunk-shuffled train/val/test split
-> token + position embeddings -> N x (masked self-attention + feed-forward)
-> next-character logits -> generated text
```

## What is implemented (no `nn.Transformer`, no pretrained weights)

- **Text cleaning for Arabic:** removes diacritics (tashkeel), stray Latin letters and extraction artifacts, normalises quotes and whitespace.
- **Character-level tokenizer:** vocabulary built directly from the corpus.
- **Leak-resistant split:** the text is cut into 5,000-character chunks, shuffled with a fixed seed, then split 80/10/10 into train/val/test, so validation and test cover all books rather than only the end of the file.
- **Causal multi-head self-attention** with a lower-triangular mask, scaled dot-product scores and dropout.
- **Pre-LayerNorm Transformer blocks** with residual connections and a 4x feed-forward expansion.
- **Training loop** with AdamW, periodic train/val loss estimation, and best-validation checkpointing with automatic versioning (`gpt_model_v2.pt`, `v3`, ...).
- **Final evaluation** on a held-out test set, used once at the end, plus text generation.

## Model configuration

| Setting | Value |
|---|---|
| Context length (`block_size`) | 256 characters |
| Embedding size (`n_embd`) | 384 |
| Heads / layers | 6 / 6 |
| Dropout | 0.2 |
| Batch size | 64 |
| Learning rate | 3e-4 (AdamW) |
| Training steps | 5,000 |
| Parameters | ~10.8M (depends slightly on vocabulary size) |

## Results

Trained for 5,000 steps on a T4 GPU. The best checkpoint (by validation loss) was kept; it was the last one.

| Metric | Value |
|---|---|
| Final training loss | 1.3454 |
| Best validation loss | 1.6496 |
| Test loss (held-out, evaluated once) | 1.7083 |
| Vocabulary size | 66 characters |
| Data used for train / val / test | 1,295,000 / 165,000 / 160,000 characters |
| Parameters | 10.79M |

A uniform guess over 66 characters would give a loss of about 4.19 (ln 66), and training started at about 4.31. A test loss of 1.71 means the model is, on average, choosing between roughly 5-6 plausible next characters instead of 66.

Validation loss was still falling at the end of training (1.6778 at step 4500, 1.6496 at step 4999), but the gap to the training loss widened steadily (about 0.30 at the end), so a longer run on this corpus would likely start to overfit. More data, a higher dropout rate or weight decay would be the first things to try.

### Sample generated text

Output of the trained model (unprompted, sampled at temperature 1.0). It produces Arabic words and phrase-like fragments with correct local spelling and punctuation, but it does not stay coherent over a sentence:

```
التعافي لذا تنساها في ابتلاع النهاية عملية التسليم للفرار» فمواطن العقل»
فالعقل يكون لديهم ممتلئة» بسبب مثل المشاعر السلبية التي ترتبط
بالطفل الذي تنزف في الإصلاح وتحريك تفاعلات البيوت العاطفية إلى التوتر
```

## How to run

1. Open the notebook in Colab and set **Runtime > Change runtime type > T4 GPU**.
2. Upload your own Arabic text file as `all_books.txt` (raw) or `all_books_clean.txt` (already cleaned).
3. Run the sections in order. Section 2 (cleaning) is only needed once for a raw file.
4. In a new session you do not need to retrain: run sections 1 and 5-9, upload a checkpoint, then run section 13.

If you run out of memory, reduce `batch_size`, `block_size`, `n_embd` or `n_layer` in section 1.

## Generate text from a trained checkpoint (no notebook needed)

After training, download the `.pt` checkpoint and run `generate.py` anywhere with PyTorch installed (CPU is fine):

```bash
pip install -r requirements.txt
python generate.py --ckpt gpt_model_v2.pt --tokens 500
python generate.py --ckpt gpt_model_v2.pt --prompt "بسم الله" --temperature 0.8 --top_k 40
```

The checkpoint stores the weights, the character vocabulary and the model configuration, so no dataset is required. Lower `--temperature` gives more conservative text; `--top_k` restricts sampling to the k most likely characters.

## Repository structure

```
arabic-char-gpt/
├── arabic_char_gpt.ipynb   # full pipeline: cleaning, training, evaluation (Colab)
├── generate.py             # standalone text generation from a checkpoint
├── requirements.txt
├── LICENSE
└── README.md
```

Trained checkpoints (`*.pt`) are not stored in git; see the Releases page for the downloadable model.

## Data

The training corpus is **not included** in this repository. Use any Arabic text you have the right to use, saved as UTF-8.

## Limitations and next steps

- Character-level models learn spelling and local structure well but struggle with long-range meaning; output is Arabic-looking text, not reliable prose.
- Possible improvements: subword (BPE) tokenization, a learning-rate schedule with warmup, gradient clipping, GELU instead of ReLU, and sampling controls (temperature / top-k).

## Acknowledgements

The architecture follows the standard GPT design described in *Attention Is All You Need* (Vaswani et al., 2017) and Andrej Karpathy's "Let's build GPT" walkthrough; the Arabic cleaning, data split, checkpoint versioning and evaluation setup are my own additions.

## Author

Khaled Metri, Data Analyst: ikhalled32@gmail.com
