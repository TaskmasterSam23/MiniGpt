# MiniGPT: Project Blueprint and Self-Study Curriculum

> A technical specification and learning roadmap for building a small GPT-style language model from scratch in Python and PyTorch.
> **This document contains no project code.** It describes what to build, in what order, how to check each part, and where to learn the background.

**Target machine (from this repo's environment):** Windows 11, 14 CPU threads, no NVIDIA GPU, Python 3.14 installed. Everything below assumes **CPU-only training**. If you later get a CUDA GPU, the same code runs there after changing one config value.

**Link verification:** Every external link in this document was fetched on **2026-11-28**. Section 8 lists each link's status. Links that could not be verified are marked ⚠️.

---

## Table of Contents

1. [Project Specification (summary)](#1-project-specification)
2. [Technical Architecture](#2-technical-architecture)
3. [Technology Stack and Build-vs-Use Decisions](#3-technology-stack-and-build-vs-use-decisions)
4. [Hardware and Model Configuration](#4-hardware-and-model-configuration)
5. [Repository Structure](#5-repository-structure)
6. [Implementation Roadmap](#6-implementation-roadmap)
7. [Training Data](#7-training-data)
8. [Research Library (verified links)](#8-research-library)
9. [Mathematics Prerequisites](#9-mathematics-prerequisites)
10. [Testing and Debugging Strategy](#10-testing-and-debugging-strategy)
11. [Training, Evaluation and Inference in Depth](#11-training-evaluation-and-inference-in-depth)
12. [Development Workflow](#12-development-workflow)
13. [Scope Control and Future Extensions](#13-scope-control-and-future-extensions)
14. [Final Checklists, Definition of Done, First Five Tasks](#14-final-checklists)

---

## 1. Project Specification

| Item | Specification |
|---|---|
| **Goal** | An educational, from-scratch, decoder-only Transformer language model that holds very simple conversations in a terminal. |
| **Language / framework** | Python 3.12+ and PyTorch (CPU). |
| **Tokenizer** | Written by you: character-level first, then byte-level BPE with a vocabulary of about 2,048 tokens and reserved special tokens. |
| **Model** | GPT-2-style: learned token and position embeddings, N pre-LayerNorm Transformer blocks (causal multi-head self-attention plus a GELU MLP), a final LayerNorm, and a linear LM head whose weights are tied to the token embedding. |
| **Size** | About 1M parameters to start (Config B). Scales to about 6M (Config C). |
| **Training** | Stage 1: pretrain on simple English stories (TinyStories subset). Stage 2: fine-tune on short conversations formatted with special tokens. |
| **Inference** | Autoregressive generation with greedy, temperature, top-k and (optionally) top-p sampling. Generation stops at an end-of-turn token. |
| **Interface** | A terminal chat loop that keeps conversation history inside the context window. |
| **Persistence** | Checkpoints (weights, optimizer state, config, step) and the tokenizer saved as JSON. Both reload to bit-identical behaviour. |
| **Non-goals** | Competing with real LLMs, factual accuracy, GPUs, distributed training, a web UI, RLHF. |

**Realistic expectation:** A 1–6M-parameter model trained on a CPU will produce grammatical, simple, TinyStories-like English and short, plausible chat replies such as "Hi! I'm doing well, thanks. How are you?". It will not reason, will not know facts, and will often go off topic. That is a successful outcome for this project.

---

## 2. Technical Architecture

### 2.1 Vocabulary used throughout

| Term | Meaning |
|---|---|
| **Token** | One unit of text the model sees: a character, a byte, or a merged byte sequence. |
| **Token ID** | The integer index of a token in the vocabulary (0 … V−1). |
| **V** | Vocabulary size. |
| **B** | Batch size: how many sequences are processed in parallel. |
| **T** | Sequence length (≤ context length / `block_size`). |
| **C or d_model** | Embedding dimension: the width of every token's vector. |
| **h** | Number of attention heads. Head size is `d_head = C / h`. |
| **Logits** | Raw, unnormalised scores (one per vocabulary entry) output by the model. |
| **Parameter** | A trainable number (weight or bias) that is updated by gradient descent. |
| **Residual stream** | The (B, T, C) tensor that flows through all blocks. Each block *adds* its output to it. |

### 2.2 Pipeline diagram

```
                              ┌──────────────────────── OFFLINE (once) ────────────────────────┐
 Raw text files ──► Cleaning/normalisation ──► Train/val split ──► Tokenizer training (BPE merges)
                                                      │                       │
                                                      ▼                       ▼
                                              Encode text to IDs ◄──── tokenizer.json
                                                      │
                                                      ▼
                                       train.bin / val.bin  (flat uint16 arrays of token IDs)
                              └─────────────────────────────────────────────────────────────────┘

 ┌──────────────────────────────────────── MODEL (trainable parts marked ★) ─────────────────────────────────────┐
 │                                                                                                                 │
 │ Batch sampler ──► idx (B,T) int64                                                                              │
 │                        │                                                                                        │
 │                        ├──► ★ Token embedding  wte: V×C ──► (B,T,C) ─┐                                          │
 │                        │                                             (+)──► x (B,T,C)  residual stream          │
 │       positions 0..T-1 └──► ★ Position embedding wpe: block_size×C ──┘          │                               │
 │                                                                                 ▼                               │
 │   ┌───────────────────────── Transformer block  × n_layer ─────────────────────────────┐                      │
 │   │  x ──► ★LayerNorm1 ──► ★Q,K,V projections (C→3C) ──► split into h heads            │                      │
 │   │                         scores = Q·Kᵀ / √d_head      (B,h,T,T)                     │                      │
 │   │                         causal mask (−∞ above diagonal)                            │                      │
 │   │                         softmax over last dim ──► weights                          │                      │
 │   │                         weights · V ──► concat heads ──► ★output proj (C→C)         │                      │
 │   │  x = x + attention_output                                                          │                      │
 │   │  x ──► ★LayerNorm2 ──► ★Linear C→4C ──► GELU ──► ★Linear 4C→C                       │                      │
 │   │  x = x + mlp_output                                                                │                      │
 │   └────────────────────────────────────────────────────────────────────────────────────┘                      │
 │                                                                                 │                               │
 │                                                              ★ Final LayerNorm ─┘                               │
 │                                                                       │                                         │
 │                                     ★ LM head  C→V  (weight tied to wte) ──► logits (B,T,V)                    │
 └─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
          │ TRAINING                                                   │ INFERENCE
          ▼                                                            ▼
  cross_entropy(logits (B·T,V), targets (B·T))           take logits[:, -1, :]  (B,V)
          │                                              ÷ temperature → top-k / top-p filter
          ▼                                              softmax → probabilities
  loss.backward()  (autograd)                            sample next ID (multinomial / argmax)
          │                                              append to idx, repeat until <|end|> or max tokens
          ▼                                                            │
  clip grads → AdamW.step() → zero_grad                                ▼
                                                             decode IDs → text
```

### 2.3 Component reference

| # | Component | Input | Output | Why it is necessary | Trainable? |
|---|---|---|---|---|---|
| 1 | **Dataset preparation** | Raw text files / dataset rows | Cleaned UTF-8 text, split into train/val | Garbage in, garbage out. Inconsistent whitespace, odd Unicode and HTML waste a small vocabulary and model capacity. | No (script) |
| 2 | **Tokenizer** (train) | Training text | Merge rules + vocabulary (`tokenizer.json`) | Models operate on integers. BPE produces a compact vocabulary of frequent sub-words, so sequences are shorter than with characters. | No. It is "learned", but by a counting algorithm, not gradients. |
| 3 | **Tokenizer** (encode/decode) | String ↔ list of IDs | IDs ↔ string | Needed to turn data into training IDs and model output back into text. | No |
| 4 | **Batching** | Flat ID array | `x` (B,T) and `y` (B,T), where `y` is `x` shifted left by one | Next-token prediction: position *t* in `x` must predict position *t* in `y`, which is token *t+1*. Random windows give varied mini-batches. | No |
| 5 | **Token embedding** | IDs (B,T) | Vectors (B,T,C) | Turns a discrete ID into a learned dense vector (a lookup table row). | **Yes**: V×C matrix |
| 6 | **Positional embedding** | Positions 0…T−1 | (T,C), broadcast-added | Attention by itself is order-blind (permutation-invariant). Without positions, "dog bites man" = "man bites dog". | **Yes**: block_size×C (learned, GPT-2 style) |
| 7 | **LayerNorm** | (B,T,C) | (B,T,C), normalised per token | Keeps activations at a stable scale, so deep stacks train reliably. | **Yes**: gain and bias, C each |
| 8 | **Q/K/V projections** | (B,T,C) | Q, K, V each (B,h,T,d_head) | A *query* asks "what am I looking for?", a *key* says "what do I contain?", and a *value* is "what I pass on if selected". | **Yes**: C×3C (+bias) |
| 9 | **Scaled dot-product attention** | Q, K, V | (B,h,T,d_head) | Lets each token gather information from other tokens, weighted by relevance. Dividing by √d_head keeps the softmax from saturating. | No (an operation) |
| 10 | **Causal mask** | Score matrix (T,T) | Same, with future positions set to −∞ | Training predicts all positions in parallel. Without the mask, position *t* could read token *t+1*, which is the answer. | No (a constant lower-triangular buffer) |
| 11 | **Multi-head + output projection** | h head outputs | (B,T,C) | Several heads attend to different relations in parallel (syntax, recent token, quote matching…). The projection mixes them. | **Yes**: C×C (+bias) |
| 12 | **Feed-forward network (MLP)** | (B,T,C) | (B,T,C) | Per-token non-linear processing. Holds most of the "knowledge" parameters. | **Yes**: C×4C and 4C×C (+biases) |
| 13 | **Residual connections** | x, sublayer(x) | x + sublayer(x) | Gradients flow straight through the additions, so deeper networks train. | No |
| 14 | **Transformer block** | (B,T,C) | (B,T,C) | One unit of "communicate (attention) then compute (MLP)". Stacked n_layer times. | Yes (contains 7, 8, 11, 12) |
| 15 | **Final LayerNorm** | (B,T,C) | (B,T,C) | Normalises the residual stream before the head (needed in pre-LN designs). | **Yes** |
| 16 | **LM head** | (B,T,C) | Logits (B,T,V) | Scores every vocabulary entry as the next token. | **Yes**, but you **tie** it to the token embedding (same matrix), so it adds no parameters. |
| 17 | **Softmax** | Logits | Probabilities summing to 1 | Turns scores into a distribution to compute loss or sample from. | No |
| 18 | **Cross-entropy loss** | Logits, targets | Scalar | Measures how much probability the model gave the correct next token: −log p(correct). | No |
| 19 | **Sampling** | Last-position logits | One token ID per sequence | Chooses the next token (greedy / temperature / top-k / top-p). | No |
| 20 | **Generation loop** | Prompt IDs | Prompt + new IDs | Repeats forward → sample → append, cropping to the context length. | No |
| 21 | **Decoding** | IDs | Text | Byte-level BPE: look up the bytes for each ID, concatenate, then UTF-8 decode with `errors="replace"`. | No |

### 2.4 Training vs inference

| Aspect | Training | Inference |
|---|---|---|
| Mode | `model.train()` (dropout active) | `model.eval()` + `torch.no_grad()` / `torch.inference_mode()` |
| Input | Random windows `x` (B,T) and shifted targets `y` | A single prompt (1,T), growing one token at a time |
| Positions used | **All T positions** produce a prediction, so one forward pass gives B·T training examples | Only the **last** position's logits are used each step |
| Output | Scalar loss → gradients → parameter update | A sampled token appended to the sequence |
| Causal mask | Essential: prevents cheating | Still applied. The last position can see everything anyway, but earlier positions must behave as during training. |
| Cost | Forward + backward + optimizer (about 3× forward) | Forward only, but repeated once per generated token |

```
TRAINING STEP                                   INFERENCE STEP (repeated)
x,y ← get_batch("train")                        ctx ← ids[-block_size:]
logits ← model(x)            (B,T,V)            logits ← model(ctx)[:, -1, :]   (1,V)
loss ← CE(logits, y)                            probs ← softmax(filter(logits / temp))
loss.backward()                                 next ← sample(probs)
clip_grad_norm_; opt.step(); opt.zero_grad()    ids ← ids + [next]; stop if next == <|end|>
```

---

## 3. Technology Stack and Build-vs-Use Decisions

### 3.1 Libraries

| Package | Used for | Needed? | Could you write it yourself? | Does using it defeat the purpose? |
|---|---|---|---|---|
| **Python 3.12** (see note) | Everything | Required | – | – |
| **`torch`** | Tensors, autograd, `nn.Module`, `nn.Linear`/`Embedding`/`LayerNorm`, `F.cross_entropy`, `AdamW`, `torch.save/load`, CPU threading / CUDA | Required | Autograd: yes in toy form (micrograd). The rest: not at useful speed. | **No.** The learning target is the architecture and training process, not BLAS kernels. |
| **`numpy`** | Storing token arrays as `uint16` `.bin` files with `np.memmap`; small stats | Required | Partly (`array` module), but memmap is the clean solution | No |
| **`pytest`** | Unit tests | Required (dev) | – | No |
| **`tqdm`** | Progress bars for tokenizer training and data encoding | Optional | Trivially (print every N steps) | No |
| **`matplotlib`** | Plotting train/val loss curves from your CSV log | Optional | – | No |
| **`datasets`** (Hugging Face) | Downloading TinyStories / conversation datasets once, in the prepare script only | Optional | Yes: download the Parquet files by hand and read them with `pyarrow` | No, as long as it is used **only** for downloading, never for tokenizing |
| `tokenizers` / `tiktoken` | **Not a dependency.** Use only as a *reference* to compare your BPE behaviour, if at all. | No | You are writing this yourself | **Yes**, if used in place of your own tokenizer |
| `transformers` | **Do not use.** | No | – | **Yes.** It would hand you the model. |

**Python version note:** Your machine has Python 3.14. The PyTorch "Get Started" page states that the latest stable PyTorch requires Python ≥ 3.11. Whether a wheel exists for 3.14 on Windows at the time you install could not be verified. Create a venv with 3.14 and run `pip install torch`. If pip reports "no matching distribution", install Python 3.12 from python.org and create the venv with `py -3.12 -m venv .venv`. On Windows the default `pip install torch` installs the CPU build.

**Final stack (requirements.txt contents, unpinned. Pin with `pip freeze` once it works):**
```
torch
numpy
pytest
tqdm
matplotlib
datasets
```

### 3.2 Build-vs-use for each component

| Component | Decision | Reasoning |
|---|---|---|
| Character-level tokenizer | **Build** | 30 minutes of work, and it teaches the encode/decode contract. |
| Byte-Pair Encoding | **Build** (byte-level) | The heart of "own tokenizer". Algorithmically simple, with a few hard parts (speed, special tokens) that are worth learning. |
| Vocabulary management (special tokens, save/load) | **Build** | You must control special-token IDs and file format. Mistakes here silently break the model. |
| Dataset preprocessing | **Build** | Cleaning, splitting and formatting are project-specific. Use `datasets` only to download. |
| Batching | **Build** | Simple slicing of a memmap with random offsets. Understanding the x/y shift is critical. |
| Token embeddings | **Use `nn.Embedding`**, understand it | It is just a lookup into a V×C weight matrix. Optional exercise: prove it equals one-hot × matrix. |
| Positional embeddings | **Build** the logic with `nn.Embedding` | You decide how positions are formed and added. |
| Causal masking | **Build** | Use `torch.tril` to create the mask and `masked_fill` to apply it. This is the most bug-prone part. |
| Q/K/V projections | **Build** using `nn.Linear` | Decide one fused C→3C layer vs three. Do the head reshaping yourself. |
| Scaled dot-product attention | **Build first**, then optionally switch to `F.scaled_dot_product_attention` | Your version teaches the mechanism. The built-in is faster and more memory-efficient. Test that the two agree. |
| Multi-head attention | **Build** | The `view`/`transpose` choreography is a core skill. |
| Feed-forward network | **Build** with `nn.Linear` + `nn.GELU` | Small, but you choose the expansion and activation. |
| LayerNorm | **Use `nn.LayerNorm`** | Optional exercise: implement it and compare outputs. |
| Transformer block | **Build** | You decide on pre-LN and the residual wiring. |
| GPT model | **Build** | Assembly, weight tying, initialisation, parameter counting. |
| Loss calculation | **Use `F.cross_entropy`**, but write the reshape yourself | The built-in is numerically stable (log-softmax fused). Optional exercise: compute it manually once and compare. |
| Backpropagation / autograd | **Use PyTorch autograd** | Study micrograd for understanding. Don't reimplement it. |
| Optimizer | **Use `torch.optim.AdamW`**. Build the parameter grouping and LR schedule yourself. | Grouping (decay vs no-decay) and warmup/cosine are the educational parts. |
| Training loop | **Build** | The core of the project. |
| Checkpoint management | **Build** on `torch.save`/`torch.load` | You design what goes into a checkpoint and how to validate it on load. |
| Text generation | **Build** | The autoregressive loop, context cropping and stop conditions. |
| Sampling strategies | **Build** | Temperature, top-k, top-p are each a few tensor operations. Use `torch.multinomial` for the actual draw. |
| Chat interface | **Build** | Prompt formatting, history truncation, stop tokens. |
| Hardware acceleration | **Delegate** to PyTorch | `torch.set_num_threads`, device placement. No custom kernels. |

---

## 4. Hardware and Model Configuration

### 4.1 Three configurations

All three use: GELU MLP with 4× expansion, pre-LN, tied embeddings, AdamW (β₁=0.9, β₂=0.95), weight decay 0.1 on 2-D weight matrices only, gradient clipping at 1.0, and **float32** precision.

| | **A: Experiment** | **B: Recommended start** | **C: After B works** |
|---|---|---|---|
| Purpose | Debugging, overfitting tests, the Shakespeare sanity run | First real TinyStories + chat model | Better fluency and longer replies |
| Tokenizer | char-level (~65–100) or BPE 512 | BPE **2,048** | BPE 4,096 |
| `n_layer` | 2 | 4 | 6 |
| `n_embd` (C) | 64 | 128 | 256 |
| `n_head` (h) | 4 (d_head 16) | 4 (d_head 32) | 8 (d_head 32) |
| `block_size` (context) | 64 | 128 | 256 |
| FFN hidden | 256 | 512 | 1,024 |
| Dropout | 0.0 | 0.0 → 0.1 if val loss diverges from train | 0.1 |
| Batch size | 32 | 32 | 16 (use grad accumulation ×2 for an effective 32) |
| Peak learning rate | 1e-3 | 1e-3 | 6e-4 |
| LR schedule | constant | linear warmup (~100–200 steps) → cosine decay to 10% of peak | same |
| **≈ Parameters** | ~0.14 M (BPE 512) | **~1.07 M** | ~5.9 M |
| Weights + grads + AdamW states (fp32, 16 bytes/param) | < 3 MB | ~17 MB | ~95 MB |
| Activations (rough, dominated by B·h·T² attention tensors) | < 50 MB | ~200–400 MB | ~0.6–1.2 GB at batch 16 |
| Realistic outcome | Memorises / babbles. Proves the code works. | Simple grammatical story sentences. Short chat replies after fine-tuning. | Noticeably more coherent multi-sentence replies |

**How parameter counts are derived** (do this yourself in M11 and check that it matches your model's actual count):
- Per block ≈ attention `4C² + 4C` + MLP `2·C·4C + 4C + C` + two LayerNorms `4C` ≈ **12C²**
- Embeddings: token `V·C` + position `block_size·C`. The LM head is tied, so it adds 0.
- Config B: 4 × 198k + 262k + 16k + 256 ≈ 1.07M.

### 4.2 What each knob does

| Setting | Effect when increased | Cost |
|---|---|---|
| `n_embd` | Richer representations per token | Parameters ∝ C², compute ∝ C² |
| `n_layer` | More processing steps, more abstract features | Linear in parameters and compute. Harder to train when very deep. |
| `n_head` | More parallel relation types. Smaller head size. | Same parameters. Attention memory ∝ h·T². |
| `block_size` | Longer memory (conversation history!) | Attention compute and memory ∝ **T²** |
| `vocab_size` | Shorter sequences (more text per context), but rarer tokens get fewer training examples | Embedding parameters V·C. Softmax cost ∝ V. |
| Batch size | Smoother gradients | Memory ∝ B |
| Learning rate | Faster learning, up to the point where loss explodes or plateaus high | – |
| Dropout | Less overfitting on small data | Slower convergence. Leave at 0 until you see overfitting. |

### 4.3 Troubleshooting resources

**Out of memory (RAM):** (1) halve batch size and use gradient accumulation to keep the effective batch, (2) reduce `block_size`, (3) reduce `n_head` (fewer T² score matrices), (4) switch your attention to `F.scaled_dot_product_attention` once it is verified equal to yours (it avoids materialising some intermediates), (5) memory-map the dataset instead of loading it into RAM.

**Training too slow:** (1) measure tokens/second first (B·T / seconds per step) and print it, (2) check `torch.get_num_threads()`. Try `torch.set_num_threads(n)` for n in {4, 8, 12, 14} and keep the fastest, since more is not always faster. (3) Reduce `n_layer` and `n_embd` before reducing data. (4) Evaluate validation loss less often and on fewer batches. (5) Make sure there are no `.item()` calls or Python loops over tokens inside the training step. (6) Use Config A to debug and launch B only once everything is verified.

**Budgeting training without promising times:** After M12, measure `tokens_per_sec`. A training run of S steps processes S·B·T tokens. For example, if you measure 20k tok/s and want 20M tokens, that is ~1,000 s. Decide steps from your own measurement.

---

## 5. Repository Structure

### 5.1 Layout

```
MiniGpt/                          (repo root)
├── README.md                     overview, setup, how to run each script
├── pyproject.toml                package metadata + pytest config (enables `pip install -e .`)
├── requirements.txt              pinned dependencies
├── .gitignore                    ignores .venv/, data/, checkpoints/, artifacts/, __pycache__/
├── configs/
│   ├── tiny.json                 Config A
│   ├── small.json                Config B
│   └── medium.json               Config C
├── minigpt/                      the importable library (no CLI parsing here)
│   ├── __init__.py
│   ├── config.py                 ModelConfig / TrainConfig dataclasses, JSON load/save, validation
│   ├── utils.py                  seeding, device selection, logging setup
│   ├── chat_format.py            the ONE definition of conversation formatting
│   ├── tokenizer/
│   │   ├── __init__.py           load_tokenizer(path) → correct tokenizer class
│   │   ├── base.py               Tokenizer interface, special-token handling, JSON (de)serialisation
│   │   ├── char_tokenizer.py     character-level tokenizer
│   │   └── bpe.py                byte-level BPE: train, encode, decode
│   ├── model/
│   │   ├── __init__.py
│   │   ├── embeddings.py         token + positional embedding module
│   │   ├── attention.py          causal (multi-head) self-attention
│   │   ├── transformer.py        MLP + Block
│   │   └── gpt.py                MiniGPT model: assembly, weight tying, init, loss, param count
│   ├── training/
│   │   ├── __init__.py
│   │   ├── dataset.py            memmap token loading + get_batch(split)
│   │   ├── optim.py              AdamW param groups + LR schedule function
│   │   ├── checkpoint.py         save/load/validate checkpoints
│   │   └── trainer.py            training loop, evaluation, logging
│   └── inference/
│       ├── __init__.py
│       ├── sampling.py           pure functions on logits: temperature, top-k, top-p, sample
│       └── generate.py           autoregressive loop with stop conditions
├── scripts/                      thin command-line entry points (argparse → library calls)
│   ├── prepare_data.py           download, clean, split, write raw .txt files
│   ├── train_tokenizer.py        train BPE → artifacts/tokenizer/<name>.json
│   ├── encode_data.py            text → train.bin / val.bin using a tokenizer
│   ├── train.py                  run training from a config
│   ├── sample.py                 free-text generation from a checkpoint
│   └── chat.py                   terminal chatbot
├── tests/
│   ├── conftest.py               shared fixtures (tiny config, tiny tokenizer, fixed seed)
│   ├── test_tokenizer.py
│   ├── test_dataset.py
│   ├── test_model_shapes.py
│   ├── test_attention.py
│   ├── test_training.py
│   ├── test_checkpoint.py
│   ├── test_sampling.py
│   └── test_chat_format.py
├── docs/
│   ├── BLUEPRINT.md              this document
│   └── JOURNAL.md                your experiment log: config, data, result, observations
├── data/          (gitignored)   raw/ and processed/ (*.txt, *.bin, meta.json)
├── artifacts/     (gitignored)   tokenizer/*.json, loss logs, plots
└── checkpoints/   (gitignored)   *.pt
```

**Changes from your proposed structure, and why:**
- **`vocabulary.json` moved out of source code** into `artifacts/tokenizer/`. It is a *generated artifact*, like a checkpoint, not code. It goes into git only if it is small and you want it versioned. Do not hand-edit it.
- **`chat_format.py` added at the package level.** The conversation format must be byte-identical between data preparation (training) and the chatbot (inference). One shared module guarantees that. This is the most common cause of "the chatbot talks nonsense although val loss was fine".
- **`scripts/` separated from the library.** Library modules are importable and testable without side effects. Scripts only parse arguments and call the library. `chat.py` lives here too.
- **`optimizer.py` renamed to `optim.py`** and limited to param grouping and the LR schedule. The loop lives in `trainer.py`.
- **`data/` split into code and files.** Data-loading *code* lives in `minigpt/training/dataset.py`. The `data/` *directory* holds only (gitignored) files.
- **`configs/*.json` added** so experiments are reproducible from a file instead of edited constants.

### 5.2 Dependency graph

```
                    config.py        utils.py
                     ▲  ▲  ▲  ▲         ▲
     ┌───────────────┘  │  │  └──────┐  │ (seed/device/logging used by scripts & trainer)
     │                  │  │         │  │
tokenizer/base.py       │  │         │  │
  ▲         ▲           │  │         │  │
char_tok   bpe.py       │  │         │  │
  ▲         ▲           │  │         │  │
  └─tokenizer/__init__──┼──┼─────────┼──┼────────────┐
            ▲           │  │         │  │            │
     chat_format.py ────┼──┼─────────┼──┼──────┐     │
                        │  │         │  │      │     │
   model/embeddings.py ─┤  │         │  │      │     │
   model/attention.py ──┤  │         │  │      │     │
   model/transformer.py (imports attention) ───┤     │
   model/gpt.py (imports embeddings, transformer, config)
            ▲                        │  │      │     │
            │      training/dataset.py (numpy, config)│
            │      training/optim.py (torch, config)  │
            │      training/checkpoint.py (config, gpt)
            │      training/trainer.py (gpt, dataset, optim, checkpoint, utils)
            │                                         │
   inference/sampling.py (torch only)                 │
   inference/generate.py (sampling; takes a model)    │
            ▲                                         │
   scripts/*.py  ── import from everything above ─────┘
   tests/*.py    ── import the module under test (+ conftest fixtures)
```

**Rules that keep the architecture clean:**
1. `model/` never imports `tokenizer/`, `training/` or `inference/`. The model only knows integers.
2. `tokenizer/` never imports `torch`. It works with Python lists of ints.
3. `inference/sampling.py` contains pure functions (tensor in → tensor out) with no model and no tokenizer.
4. Only `scripts/` reads command-line arguments, prints to the user or calls `input()`.
5. `config.py` imports nothing from the project, so every module can depend on it.

### 5.3 File-by-file reference

Format: **Responsibility** · **Belongs inside** · **Does NOT belong** · **Imports** · **Used by** · **Concepts first** · **How to test**

---

#### `pyproject.toml` / `requirements.txt` / `.gitignore`
- **Responsibility:** Make the repo installable (`pip install -e .` so `import minigpt` works from tests and scripts), declare dependencies, configure pytest (`testpaths = ["tests"]`), and keep data out of git.
- **Not:** Any logic.
- **Test:** In a fresh venv, `pip install -e .` followed by `python -c "import minigpt"` and `pytest` (0 tests collected is fine at first).

#### `minigpt/config.py`
- **Responsibility:** Single source of truth for hyperparameters.
- **Inside:** `ModelConfig` (vocab_size, block_size, n_layer, n_head, n_embd, dropout, bias), `TrainConfig` (batch_size, lr, warmup_steps, max_steps, weight_decay, grad_clip, eval_interval, eval_iters, grad_accum_steps, seed, device, paths), `from_json`/`to_json`, validation (`n_embd % n_head == 0`, positive sizes).
- **Not:** Default *file paths* that are hard-coded across modules, or model code.
- **Imports:** `dataclasses`, `json`. **Used by:** almost everything.
- **Concepts:** Python dataclasses, `asdict`.
- **Test:** JSON round-trip equality. An invalid config (e.g., C=130, h=4) raises `ValueError`.

#### `minigpt/utils.py`
- **Responsibility:** Cross-cutting helpers.
- **Inside:** `set_seed(seed)` (Python `random`, NumPy, `torch.manual_seed`), `get_device(pref)` ("auto" → cuda if available, else cpu), `setup_logging()` (standard `logging` to console + file).
- **Not:** Anything model- or data-specific.
- **Used by:** scripts, trainer, tests.
- **Concepts:** PRNG seeding. See the PyTorch "Reproducibility" note.
- **Test:** After `set_seed(0)`, two `torch.randn(3)` calls in fresh processes are equal.

#### `minigpt/tokenizer/base.py`
- **Responsibility:** The tokenizer *contract* and the shared machinery.
- **Inside:** Abstract interface `encode(text, allow_special=...) -> list[int]`, `decode(ids) -> str`, `vocab_size`, `special_tokens: dict[str,int]`, `save(path)`, `load(path)`. Splitting text on special-token strings before normal encoding. JSON writing/reading with a `type` field ("char"/"bpe") and a `version` field.
- **Not:** BPE merge logic, torch, file downloading.
- **Imports:** `json`, `re`, `abc`. **Used by:** `char_tokenizer.py`, `bpe.py`, `tokenizer/__init__.py`.
- **Concepts:** Abstract base classes. Why special tokens must never be produced by encoding ordinary user text (otherwise a user typing `<|end|>` could end the turn, a mini "prompt injection").
- **Test:** Through the subclasses (below).

#### `minigpt/tokenizer/char_tokenizer.py`
- **Responsibility:** Character-level tokenizer built from the set of characters in a corpus.
- **Inside:** Build vocabulary from text (sorted unique chars for determinism), `stoi`/`itos` maps, unknown-character policy (map to an `<|unk|>` ID or raise; decide and document).
- **Not:** Special-token parsing logic (inherit it).
- **Concepts:** Vocabulary as a bijection between strings and ints.
- **Test:** `decode(encode(s)) == s` for corpus text. Vocab is deterministic across runs. Unknown characters behave as documented.

#### `minigpt/tokenizer/bpe.py`
- **Responsibility:** Byte-level BPE.
- **Inside:**
  - `train(text, vocab_size, special_tokens)`: start from 256 byte tokens, repeatedly merge the most frequent adjacent pair, record merges in order, then append special tokens at the end of the vocabulary.
  - Pre-tokenisation: split text into "word-like" chunks with a simple regex (e.g., optional leading space + letters, digits, punctuation, whitespace) and **count unique chunks**. Run BPE over chunk frequencies rather than over the raw stream. This is the speed trick that makes pure-Python training feasible.
  - `encode`: per chunk, apply merges in rank order (lowest merge index first). **Cache** chunk → IDs.
  - `decode`: concatenate each ID's bytes, then `bytes.decode("utf-8", errors="replace")`.
- **Not:** File I/O beyond what `base.py` provides, torch.
- **Concepts:** UTF-8 (1–4 bytes per character), the BPE algorithm, merge ranks, determinism under ties (break ties consistently, e.g., by the pair's numeric value).
- **Test:** Round-trip on ASCII, German umlauts, emoji and empty string. Learned vocab size is exactly as requested. Training twice gives identical merges. Encoding a held-out text gives fewer tokens than bytes (compression ratio > 1). A hand-worked example: train on `"aaabdaaabac"` with 3 merges and compare with the classic Wikipedia BPE example.

#### `minigpt/tokenizer/__init__.py`
- **Responsibility:** `load_tokenizer(path)` reads the JSON `type` field and returns the correct class.
- **Used by:** scripts, chat.
- **Test:** Save a char tokenizer and a BPE tokenizer, load both via `load_tokenizer`, and check their classes and round-trips.

#### `minigpt/chat_format.py`
- **Responsibility:** Converts a list of `{"role": "user"|"assistant", "content": str}` messages to the exact training/inference string (or ID list) and back.
- **Inside:** Special-token constants (`<|bos|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, `<|pad|>`), `format_conversation(messages)`, `format_prompt(history)` (ends with `<|assistant|>` so the model continues as assistant), `truncate_history(ids, max_len)` that drops whole oldest turns. Optionally `assistant_mask(ids)` for loss masking (category B).
- **Not:** Calling the model, `input()`.
- **Imports:** tokenizer base (for type hints / encoding with `allow_special`).
- **Used by:** `scripts/prepare_data.py`/`encode_data.py`, `scripts/chat.py`.
- **Concepts:** Prompt templates, why train-time and run-time formats must match exactly.
- **Test:** A 2-turn conversation formats to an exact expected string (snapshot test). Truncation never cuts inside a turn and always keeps the newest user message.

#### `minigpt/model/embeddings.py`
- **Responsibility:** `idx (B,T)` → `token_emb + pos_emb` → dropout → `(B,T,C)`.
- **Inside:** `nn.Embedding(V,C)`, `nn.Embedding(block_size,C)`, a position index built on the same device as `idx`, an assertion `T <= block_size`.
- **Not:** LayerNorm, LM head.
- **Concepts:** Lookup tables, broadcasting (T,C) over (B,T,C).
- **Test:** Output shape. Same token at different positions gives different vectors. T > block_size raises a clear error.

#### `minigpt/model/attention.py`
- **Responsibility:** Causal multi-head self-attention.
- **Inside:** Fused `c_attn: Linear(C,3C)`, split into q, k, v, reshape to (B,h,T,d_head), scores `q @ kᵀ * d_head^-0.5`, causal mask registered as a **buffer** (`register_buffer`, so it moves with `.to(device)` but is not a parameter), softmax, attention dropout, `@ v`, transpose/reshape back to (B,T,C), `c_proj: Linear(C,C)`, residual dropout. Later: a flag to use `F.scaled_dot_product_attention(..., is_causal=True)`.
- **Not:** LayerNorm or residual additions (those belong to the block).
- **Concepts:** Matrix multiplication with batch dimensions, `view` vs `reshape` vs `contiguous`, `transpose`, `masked_fill`, softmax over the right dimension, numerical stability with −∞.
- **Test:** Shapes. **Causality test** (Section 10). Attention weights rows sum to 1. Upper triangle of the weights is exactly 0. Your implementation `allclose` to `F.scaled_dot_product_attention` with the same weights.

#### `minigpt/model/transformer.py`
- **Responsibility:** `MLP` (Linear C→4C, GELU, Linear 4C→C, dropout) and `Block` (pre-LN wiring: `x = x + attn(ln1(x))`, `x = x + mlp(ln2(x))`).
- **Imports:** `attention.py`, `config.py`.
- **Concepts:** Residual connections, pre-LN vs post-LN, GELU.
- **Test:** Shape preservation (B,T,C)→(B,T,C). With all sub-layer output weights zeroed, the block is the identity (proves the residual wiring).

#### `minigpt/model/gpt.py`
- **Responsibility:** The full model.
- **Inside:** Embeddings + `nn.ModuleList` of blocks + final LayerNorm + `lm_head: Linear(C,V,bias=False)` whose weight **is** the token embedding weight (tying). Weight init (normal std 0.02, biases zero). `forward(idx, targets=None) -> (logits, loss_or_None)`: when targets are given, reshape logits to (B·T, V) and targets to (B·T), call `F.cross_entropy(..., ignore_index=-100)`. `num_parameters()` (counting tied weights once). Optionally `configure_optimizer` delegating to `training/optim.py`.
- **Not:** The generation loop (inference/), tokenizer, file I/O.
- **Concepts:** `nn.Module`, `ModuleList`, parameter sharing, cross-entropy, why initial loss ≈ ln(V).
- **Test:** Logit shape (B,T,V). Loss at init ≈ ln(V) ± ~0.3. Parameter count equals your hand calculation. Tied weights share memory (`data_ptr()` equal). `loss.backward()` leaves no parameter with `grad is None`.

#### `minigpt/training/dataset.py`
- **Responsibility:** Provide training batches.
- **Inside:** Open `train.bin`/`val.bin` with `np.memmap(dtype=np.uint16)`, `get_batch(split, B, T, device, generator)` that picks B random start offsets in `[0, len − T − 1]`, slices `x = data[i:i+T]`, `y = data[i+1:i+T+1]`, converts to int64 tensors. For chat fine-tuning: optional `targets` masking array (category B).
- **Not:** Tokenisation, downloading, model code.
- **Concepts:** Memory mapping, uint16 range (vocab ≤ 65,535), int64 requirement of `nn.Embedding`/`cross_entropy`.
- **Test:** Shapes and dtypes. `y[:, :-1] == x[:, 1:]` for every batch. Offsets never exceed bounds. Deterministic given a seeded generator.

#### `minigpt/training/optim.py`
- **Responsibility:** Optimizer construction and learning-rate schedule.
- **Inside:** Parameter groups: 2-D+ tensors (Linear and Embedding weights) get weight decay. 1-D tensors (biases, LayerNorm) don't. `AdamW(groups, lr, betas=(0.9,0.95))`. `get_lr(step)` = linear warmup then cosine decay to `min_lr`.
- **Concepts:** Weight decay, why norms and biases are excluded, warmup.
- **Test:** Every parameter is in exactly one group. `get_lr(0)` is small, `get_lr(warmup)` = peak, `get_lr(max_steps)` = min_lr, and the schedule is monotonic after warmup.

#### `minigpt/training/checkpoint.py`
- **Responsibility:** Persisting and restoring training state.
- **Inside:** `save_checkpoint(path, model, optimizer, step, best_val_loss, model_config, train_config, tokenizer_info)`, where tokenizer_info = path + vocab size + a hash of the tokenizer JSON. Write to a temp file then rename (avoids corrupt files if interrupted). `load_checkpoint(path, device)` uses `torch.load(..., weights_only=True)` (the default in current PyTorch). Store configs as plain dicts so this works. Validate that the tokenizer vocab size equals the model vocab size.
- **Not:** Training logic.
- **Concepts:** `state_dict`, why optimizer state matters for resuming, `map_location`.
- **Test:** Save → load into a fresh model → identical logits on a fixed input. Resume: train 10 steps, save, load, train 10 more; this equals 20 uninterrupted steps (with seeds handled), or at least the loss continues smoothly. A mismatched tokenizer raises an error.

#### `minigpt/training/trainer.py`
- **Responsibility:** The training loop.
- **Inside:** For each step: set LR → (accumulate) forward/backward → clip grad norm → `optimizer.step()` → `zero_grad(set_to_none=True)`. Every `eval_interval`: `estimate_loss()` (eval mode, no_grad, average over `eval_iters` batches for train and val), log, save the best checkpoint, generate a short sample for eyeballing. CSV logging of step, lr, train_loss, val_loss, tokens/sec.
- **Not:** Argument parsing, model definition.
- **Concepts:** Train vs eval mode, gradient accumulation (divide loss by accumulation steps), gradient clipping.
- **Test:** The overfit-one-batch test (Section 10). Loss on a tiny dataset decreases over 50 steps.

#### `minigpt/inference/sampling.py`
- **Responsibility:** Pure functions on a (B,V) logits tensor: `apply_temperature`, `top_k_filter`, `top_p_filter`, `sample(logits, temperature, top_k, top_p, greedy, generator)`.
- **Concepts:** Softmax, cumulative sums, `torch.topk`, `torch.sort`, `torch.multinomial`.
- **Test:** Greedy returns argmax. top_k=1 equals greedy. After top-k filtering exactly k entries are finite. Top-p keeps the smallest set with mass ≥ p and always keeps at least one token. Very low temperature ≈ greedy.

#### `minigpt/inference/generate.py`
- **Responsibility:** `generate(model, idx, max_new_tokens, stop_ids, **sampling_kwargs)`: loop crop to `block_size` → forward → last logits → sample → append → stop on any stop ID.
- **Not:** Prompt formatting (chat_format), printing.
- **Test:** Output length ≤ input + max_new_tokens. Stops right after emitting a stop token. Deterministic under a fixed generator. Works when the prompt is longer than block_size.

#### `scripts/prepare_data.py`
- **Responsibility:** Download (once), clean, normalise, split, write `data/raw/<name>/{train,val}.txt` (stories) and `data/raw/chat/{train,val}.jsonl` (conversations).
- **Test:** Run on a tiny sample. Check file sizes and that the split ratio is correct. No conversation appears in both splits.

#### `scripts/train_tokenizer.py` / `scripts/encode_data.py`
- **Responsibility:** Train the tokenizer on a sample of the training text. Encode all splits into `.bin` and write `meta.json` (tokenizer path/hash, vocab size, token counts).
- **Test:** `max(train.bin) < vocab_size`. Decoding the first 200 tokens reproduces the beginning of the text.

#### `scripts/train.py`, `scripts/sample.py`, `scripts/chat.py`
- **Responsibility:** CLI wrappers. `train.py --config configs/small.json [--resume path]`. `sample.py --ckpt ... --prompt "Once upon a time"`. `chat.py --ckpt ...` runs the REPL with commands such as `/reset`, `/temp 0.7`, `/quit`.
- **Test:** Manual runs plus one end-to-end smoke test in pytest on Config A with ~20 steps (marked slow).

#### `tests/conftest.py`
- **Responsibility:** Fixtures: a tiny `ModelConfig` (V=64, T=16, L=2, C=32, h=4), a seeded generator, a tiny trained BPE tokenizer.

---

## 6. Implementation Roadmap

**Why this order differs slightly from your sequence:** Milestone 6 builds a **bigram model with a full training loop** before any Transformer code. That gives you an end-to-end "data → loss goes down → generated text" pipeline in a day, so every later piece (attention, blocks) is tested inside a working system rather than in isolation. This is the same pedagogical order Karpathy uses in "Let's build GPT". Positional embeddings are added together with attention because they are useless without it. Checkpointing comes before long training runs so you never lose a run.

Each milestone has: **Objective · Learn first · Implement · Files · Expected result · Test · Common mistakes · Definition of Done (DoD) · Depends on**.

---

### M0: Development environment
- **Objective:** A reproducible, testable Python project skeleton.
- **Learn first:** venv, `pip install -e .`, pytest basics (test discovery, `assert`, fixtures), git basics.
- **Implement:** venv (`python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` in PowerShell), `pyproject.toml`, `requirements.txt`, `.gitignore`, empty package folders with `__init__.py`, `tests/test_smoke.py` asserting `torch.tensor([1,2]).sum() == 3`, `minigpt/utils.py` (seed + device).
- **Expected result:** `pytest` → 1 passed. `python -c "import torch; print(torch.__version__, torch.get_num_threads())"` prints a version and a thread count.
- **Common mistakes:** Running pytest with the system Python instead of the venv. Committing `.venv/`.
- **DoD:** Fresh clone + 3 commands → tests pass. Committed.
- **Depends on:** –

### M1: Character-level tokenizer
- **Objective:** Understand the encode/decode contract on the simplest tokenizer.
- **Learn first:** Python `str` vs `bytes`, dicts, sorting for determinism.
- **Implement:** `tokenizer/base.py` (interface, save/load skeleton) and `char_tokenizer.py`. Download Tiny Shakespeare into `data/raw/`.
- **Expected result:** On Tiny Shakespeare (1,115,394 characters), the vocabulary has 65 characters, and `decode(encode(text)) == text`.
- **Test:** Round-trip, determinism, unknown-char behaviour, save/load round-trip.
- **Common mistakes:** Building the vocab from an unordered `set` without sorting (IDs change between runs). Forgetting `\n` is a character.
- **DoD:** Tests green. You can explain why the model needs integers and what V is.
- **Depends on:** M0

### M2: Byte-level BPE tokenizer
- **Objective:** A subword tokenizer trained by you.
- **Learn first:** UTF-8 encoding. The BPE algorithm (Sennrich et al. §3; HF course chapter on BPE; Karpathy tokenizer lecture; minbpe `exercise.md`).
- **Implement:**
  1. Basic version: operate on the raw byte list of a *small* text (≤100 KB). Find the most frequent pair, replace it everywhere with a new ID, record `merges[(a,b)] = new_id`, repeat.
  2. Encode: given text → bytes → repeatedly apply the *lowest-rank* applicable merge until none applies.
  3. Decode: `vocab[id] -> bytes`, concatenate, UTF-8 decode with replacement.
  4. Speed-up (needed before M4): pre-split text into chunks (regex for words with an optional leading space, numbers, punctuation runs, whitespace runs), count chunk frequencies with `collections.Counter`, and run merges over *(chunk, count)* pairs. Merges never cross chunk boundaries. Cache chunk encodings during `encode`.
- **Expected result:** On Tiny Shakespeare, a 512-token BPE encodes the text into noticeably fewer tokens than characters. Print the compression ratio (bytes/token) and the first 20 learned merges. They should look like `"e "`, `" t"`, `"th"`, `" the"`, ….
- **Test:** Round-trip on diverse Unicode (umlauts, emoji, CJK). Exact vocab size. Deterministic merges. Hand-checked toy example. Encoding is identical with and without the cache.
- **What makes it hard:** (a) Speed: naive training is O(merges × text length) in pure Python. The chunk-frequency trick reduces "text length" to "number of unique chunks". Train the tokenizer on a 5–20 MB sample, not the full corpus. (b) Tie-breaking: equal pair counts must be resolved deterministically. (c) Decoding partial UTF-8: a single token can be half of a multi-byte character, which is why `errors="replace"` is needed.
- **Common mistakes:** Merging overlapping pairs incorrectly ("aaa" with pair "aa" must produce "Xa", scanning left to right). Applying merges in frequency order instead of rank order during encode.
- **DoD:** Tests green. `docs/JOURNAL.md` records the compression ratio for vocab 512/1024/2048.
- **Depends on:** M1

### M3: Special tokens and vocabulary serialisation
- **Objective:** A tokenizer file that fully defines the model's vocabulary, including chat control tokens.
- **Learn first:** Why special tokens exist (document/turn boundaries, padding). JSON can't store raw bytes (store byte values as lists of ints or hex).
- **Implement:** Reserve special tokens at the **end** of the vocabulary from the start: `<|bos|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, `<|pad|>`. Reserve them even though pretraining (TinyStories) won't use the chat ones, so the embedding matrix never needs resizing. `encode(text, allow_special=True|False)`: with True, literal special strings in the text are mapped to their IDs (used by `chat_format`). With False, they are encoded as ordinary bytes (used for user input). Save: `{type, version, vocab_size, merges: [[a,b,new_id],...], special_tokens: {...}}`. Load reconstructs `vocab` from merges.
- **Expected result:** `artifacts/tokenizer/bpe_512_shakespeare.json` exists. Loading it gives identical `encode` output for 1,000 random lines.
- **Test:** Save/load round-trip equality. Special-token IDs are unique and ≥ the regular vocab. `encode("<|end|>", allow_special=False)` does **not** contain the end ID. `vocab_size` = 256 + merges + specials.
- **Common mistakes:** Special tokens accidentally merged with neighbouring text. Off-by-one in vocab_size. Saving merges as a dict with tuple keys (not JSON-serialisable).
- **DoD:** Tests green. Tokenizer files are versioned by name.
- **Depends on:** M2

### M4: Dataset preparation
- **Objective:** Clean, split, tokenised training data on disk.
- **Learn first:** Train/validation split rationale, Unicode normalisation (`unicodedata.normalize("NFC")`), dataset licences (Section 7), `np.memmap`.
- **Implement:** `scripts/prepare_data.py` for Tiny Shakespeare (sanity) and a TinyStories subset (e.g., the first 20–50 MB of training text). Normalise whitespace and Unicode, drop empty or very short items, separate stories with `<|end|>` or `<|bos|>` (choose one convention and document it). Split train/val by **document**, not by character position, for stories (TinyStories ships its own validation split; use it). `scripts/train_tokenizer.py` trains a 2,048-token BPE on a ~10 MB sample. `scripts/encode_data.py` writes `train.bin`/`val.bin` (uint16) + `meta.json`.
- **Expected result:** `.bin` files whose size in bytes = 2 × token count. `meta.json` lists the token counts. Decoding the first 300 tokens of `val.bin` prints readable stories.
- **Test:** `max(ids) < vocab_size`. No NaN or empty documents. The token count roughly matches characters ÷ compression ratio.
- **Common mistakes:** Training the tokenizer on validation data (minor leakage). Writing int64 (4× bigger) or int8 (overflow). Encoding the whole corpus without the chunk cache (hours).
- **DoD:** Data files exist and can be regenerated with documented commands. Numbers recorded in the journal.
- **Depends on:** M3

### M5: Input/target batching
- **Objective:** Correct `(x, y)` batches for next-token prediction.
- **Learn first:** Tensor shapes and dtypes, `torch.from_numpy`, why targets are inputs shifted by one.
- **Implement:** `training/dataset.py: get_batch`.
- **Expected result:** For Tiny Shakespeare with char tokens, decoding `x[0]` and `y[0]` shows the same text with `y` starting one character later.
- **Test:** Shapes (B,T), dtype int64, `y[:, :-1] == x[:, 1:]`, bounds, determinism with a seeded `torch.Generator`.
- **Common mistakes:** Off-by-one so that `y` is not shifted or the last window overflows. Converting the whole memmap to a tensor (loads everything into RAM).
- **DoD:** Tests green. You can explain why one window gives T training examples.
- **Depends on:** M4 (or just M1 using Shakespeare)

### M6: Bigram baseline + loss + minimal training loop
- **Objective:** A complete, trainable, generating system with the simplest possible model.
- **Learn first:** `nn.Module`/`forward`, `nn.Embedding`, logits → softmax → cross-entropy, `F.cross_entropy` input shape (N,C), `loss.backward()`, `optimizer.step()`, `zero_grad`. Micrograd lecture (concept of autograd).
- **Implement:** A temporary `BigramModel` (in `model/gpt.py` or a scratch file): an embedding of size V×V whose row *i* contains the logits for the token following *i*. Forward returns logits (B,T,V) and loss. A 30-line training loop with AdamW. A naive generate (argmax or multinomial on the last position).
- **Expected result:** On Tiny Shakespeare char-level (V=65), the initial loss is ≈ ln(65) ≈ **4.17**. After a few thousand steps it drops to ≈ 2.5. Samples look like Shakespeare-shaped gibberish with plausible letter pairs.
- **Test:** Initial loss within ±0.3 of ln(V). Loss decreases monotonically when smoothed.
- **Common mistakes:** Passing (B,T,V) directly to `cross_entropy` (it treats dim 1 as classes: wrong!). Forgetting `zero_grad` (gradients accumulate). Sampling from logits without softmax.
- **DoD:** Loss curve and a sample saved in the journal. You understand every line of the loop.
- **Depends on:** M5

### M7: Token + positional embeddings
- **Objective:** Replace the bigram table with a proper embedding front-end.
- **Learn first:** Why attention needs position information. Learned vs sinusoidal positions (you'll use learned, GPT-2 style).
- **Implement:** `model/embeddings.py`. Temporarily put `embeddings → Linear(C,V)` in the model to keep the pipeline working.
- **Expected result:** Same as M6 or slightly better. The pipeline still trains.
- **Test:** Shape. Position sensitivity. Error for T > block_size.
- **Common mistakes:** Creating `torch.arange` on CPU while the input is on another device. Using absolute positions > block_size.
- **DoD:** Tests green.
- **Depends on:** M6

### M8: Causal masking + single-head self-attention
- **Objective:** Implement attention once, slowly, with full understanding.
- **Learn first:** Dot product as similarity. Softmax. The formula `softmax(QKᵀ/√d_k)V` (Attention Is All You Need §3.2.1). Illustrated Transformer (self-attention section). "Let's build GPT" segment on the "mathematical trick in self-attention" (averaging the past with a lower-triangular matrix).
- **Implement:** In `attention.py`, a single head: q, k, v Linear layers (C → head_size), scores (B,T,T), scale, `masked_fill(mask==0, -inf)`, softmax(dim=-1), dropout, `@ v`.
- **Expected result:** Plugged into the model (embeddings → one head → Linear to V), the Shakespeare loss beats the bigram.
- **Test:**
  - **Weight test:** returned/inspected attention weights are 0 above the diagonal and rows sum to 1.
  - **Causality test:** for a random input, change only token *t* and check that outputs at positions < *t* are identical (`torch.equal` or `allclose(atol=1e-6)`) while outputs at ≥ *t* change.
  - **First-position test:** position 0 output equals v₀ (it can only attend to itself).
- **What makes it hard:** Shapes. Write the shape after every line as a comment while developing. The mask must be sliced to `[:T, :T]` when T < block_size.
- **Common mistakes:** Mask using `triu` instead of `tril` (the model sees the future, train loss becomes suspiciously low, and generation is garbage). Softmax over the wrong dimension. Forgetting the √d scaling (training is unstable for larger d). Masking with 0 instead of −∞ (0 is a valid score, so the future still leaks).
- **DoD:** All three attention tests green.
- **Depends on:** M7

### M9: Multi-head attention
- **Objective:** Efficient, batched multi-head attention.
- **Learn first:** `view`, `transpose`, `contiguous`. Why heads run in parallel as an extra batch dimension.
- **Implement:** The fused C→3C projection, split, reshape (B,T,C)→(B,T,h,d)→(B,h,T,d), attention batched over (B,h), back to (B,T,C), output projection. Keep the single-head version only in tests as a reference. Then add an optional path through `F.scaled_dot_product_attention(q,k,v, is_causal=True)`.
- **Expected result:** Same API (B,T,C)→(B,T,C) as before.
- **Test:** Causality test again. **Equivalence test:** with h=1 your multi-head equals the single-head version (copy weights across). Your manual path is `allclose` to `F.scaled_dot_product_attention`.
- **Common mistakes:** `view` after `transpose` without `contiguous()` (error) or `reshape`ing in the wrong order, which mixes heads and positions silently. Always transpose back before merging heads.
- **DoD:** Tests green.
- **Depends on:** M8

### M10: Feed-forward network + Transformer block
- **Objective:** The repeated unit of the model.
- **Learn first:** Residual connections, LayerNorm (what it normalises: each token's C features), pre-LN wiring (GPT-2 paper §2.3 moves LN to each sub-block's input), GELU.
- **Implement:** `MLP` and `Block` in `transformer.py`.
- **Expected result:** A block maps (B,T,C)→(B,T,C).
- **Test:** Shape. Causality through the block. Identity test with zeroed output projections.
- **Common mistakes:** Post-LN by accident (`ln(x + attn(x))`). Forgetting the residual (deep models then fail to train).
- **DoD:** Tests green.
- **Depends on:** M9

### M11: Full GPT model, forward pass, logits, loss
- **Objective:** The final architecture.
- **Learn first:** `nn.ModuleList`, weight tying (GPT-2 / "Using the output embedding" idea; observe it in nanoGPT `model.py`), initialisation std 0.02.
- **Implement:** `model/gpt.py` as described in §5.3. Remove the bigram model.
- **Expected result:** Config B, `num_parameters()` ≈ 1.07M (matches your hand calculation). Initial loss ≈ ln(2048) ≈ **7.62**.
- **Test:** Shapes, init loss, param count, tying (`model.lm_head.weight is model.wte.weight`), every parameter has a gradient after backward, causality end-to-end.
- **Common mistakes:** Counting tied weights twice. Init loss much higher than ln(V) (init std too large, or tying broken). Forgetting the final LayerNorm.
- **DoD:** Tests green.
- **Depends on:** M10

### M12: Proper training loop with validation and logging
- **Objective:** A reliable, observable training process.
- **Learn first:** AdamW, LR warmup + cosine decay, gradient clipping, `model.eval()` + `torch.no_grad()`, gradient accumulation, overfitting vs underfitting.
- **Implement:** `training/optim.py`, `training/trainer.py`, `scripts/train.py`, CSV logging, a periodic sample print, `configs/*.json`.
- **Expected result:**
  1. **Overfit test:** on a single fixed batch, Config A reaches loss < 0.1 within a few hundred steps.
  2. **Shakespeare char, Config A-sized:** val loss well below the bigram (~2.5), heading towards ≈ 1.6–2.0 depending on size and steps.
  3. Train and val loss curves are plotted.
- **Test:** Overfit test in pytest (small, seeded). Param group test. LR schedule test.
- **Common mistakes:** Evaluating in train mode (dropout on). Computing val loss on one batch (too noisy). Not dividing loss by accumulation steps. A learning rate that is too high (loss NaN/oscillates) → reduce ×3.
- **DoD:** Reproducible run from `configs/tiny.json`. Plot in `artifacts/`. Tokens/sec recorded.
- **Depends on:** M11

### M13: Checkpoint saving and loading
- **Objective:** Never lose a run. Load models for inference.
- **Learn first:** `state_dict`, `torch.save`/`torch.load(weights_only=True)`, `map_location`.
- **Implement:** `training/checkpoint.py`. `--resume` in `train.py`. Save the best val checkpoint + latest.
- **Expected result:** Kill training at step N, resume, and the loss curve continues without a jump.
- **Test:** Identical logits after the round-trip. Optimizer state restored (resume test). Mismatched vocab raises an error.
- **Common mistakes:** Saving only the model (resuming resets AdamW moments, causing a loss spike). Pickling custom objects (fails under `weights_only=True`).
- **DoD:** Tests green. Resume demonstrated.
- **Depends on:** M12

### M14: Autoregressive generation and sampling strategies
- **Objective:** Controllable text generation.
- **Learn first:** Greedy decoding, temperature, top-k, top-p (Holtzman et al. "The Curious Case of Neural Text Degeneration", §3.1 for nucleus sampling).
- **Implement:** `inference/sampling.py`, `inference/generate.py`, `scripts/sample.py`.
- **Expected result:** Same seed → same text. Temperature 0.2 → repetitive but grammatical. 1.2 → creative / chaotic.
- **Test:** All sampling tests in §5.3. Generation stops at the stop token. Prompts longer than block_size work.
- **Common mistakes:** Applying temperature after softmax. Top-p filtering that removes all tokens (always keep the top one). Forgetting to crop the context to block_size (IndexError in the position embedding).
- **DoD:** Tests green. Sample outputs for 3 temperatures in the journal.
- **Depends on:** M13

### M15: Pretraining run on TinyStories
- **Objective:** A model that writes simple English.
- **Learn first:** TinyStories paper (abstract, §1–2: why tiny models can be coherent on simple data).
- **Implement:** No new modules. Run Config B on the TinyStories subset with the 2,048 BPE tokenizer. Evaluate every few hundred steps.
- **Expected result:** Val loss falls steadily. Samples prompted with "Once upon a time" become grammatical sentences with named characters and simple events. Train and val losses stay close (TinyStories is large relative to 1M params, so overfitting is unlikely).
- **Test:** Loss curve. Qualitative sample review in the journal (grammar? repetition? consistency of names?).
- **Common mistakes:** Changing the tokenizer after encoding data (IDs no longer match). Stopping too early because the curve "looks flat" on a linear y-axis (use a log scale or a moving average).
- **DoD:** A best checkpoint with samples you'd describe as "simple but readable English".
- **Depends on:** M14

### M16: Conversational dataset, special tokens, fine-tuning
- **Objective:** Teach the pretrained model the turn-taking format.
- **Learn first:** Pretraining vs fine-tuning (§11). Chat templates. Loss masking (optional).
- **Implement:**
  - `chat_format.py`. Format: `<|bos|><|user|>Hi, how are you?<|end|><|assistant|>I'm good, thanks! How about you?<|end|><|user|>...`
  - Prepare the conversations (Section 7), encode with `allow_special=True` **only for the template tokens** and `False` for message content.
  - Fine-tune from the TinyStories checkpoint with a lower LR (e.g., 1/3 to 1/10 of the pretraining peak) for far fewer steps. Watch val loss on held-out conversations. Stop when it rises.
  - Optional: mix ~10–20% TinyStories text into the fine-tuning data to reduce forgetting.
- **Expected result:** Given `<|bos|><|user|>Hello!<|end|><|assistant|>`, the model generates a short reply and then emits `<|end|>`.
- **Test:** `chat_format` snapshot tests. A stop-token rate check: in N generations, what fraction end with `<|end|>` before max tokens? Target > 80%.
- **Common mistakes:** Train/inference template mismatch (missing or extra newline/space). Fine-tuning LR too high (catastrophic forgetting: grammar degrades). Too many epochs on a 2k-conversation dataset (memorisation: replies copied verbatim).
- **DoD:** The fine-tuned checkpoint meets the stop-rate target. Example dialogues in the journal.
- **Depends on:** M15, M3

### M17: Terminal chatbot
- **Objective:** A usable REPL.
- **Implement:** `scripts/chat.py`: load checkpoint + tokenizer (validate they match), keep `history` as a list of messages, build the prompt with `chat_format.format_prompt`, truncate oldest turns to fit `block_size − max_new_tokens`, generate until `<|end|>`, print the reply (optionally token-by-token), append to history. Commands: `/reset`, `/temp X`, `/topk K`, `/quit`.
- **Expected result:** A multi-turn conversation in the terminal that never crashes, even with long inputs, empty input or emoji.
- **Test:** End-to-end test with a Config A model and scripted inputs (assert no exception, non-empty replies, history truncation length ≤ block_size).
- **Common mistakes:** Printing the prompt along with the reply. Never truncating the history (crash after a few turns). Letting user text produce special tokens.
- **DoD:** A 10-turn conversation runs without errors. A screenshot or transcript is in the README.
- **Depends on:** M16

### M18: Evaluation and improvements
- **Objective:** Measure, then improve deliberately.
- **Implement:** A fixed evaluation prompt set (~20 prompts) and saved outputs per checkpoint for side-by-side comparison. Metrics: val loss, perplexity = exp(val loss), stop-token rate, average reply length, distinct-n (unique n-grams / total n-grams, a repetition measure). Then pick category B improvements from §13 one at a time, each with a before/after journal entry.
- **DoD:** See §14.
- **Depends on:** M17

---

## 7. Training Data

### 7.1 Recommended data plan

| Stage | Dataset | Why | Licence (as stated on its card/page, verified 2026-11-28) |
|---|---|---|---|
| Sanity / debugging | **Tiny Shakespeare** (1,115,394 chars, single text file) | Tiny, standard, results comparable with the Karpathy lecture | Public-domain text (Shakespeare). File hosted in Karpathy's char-rnn repo. |
| Pretraining | **TinyStories** (`roneneldan/TinyStories`, ~2.1M stories, train/validation splits, `text` column) | Vocabulary a 3–4 year old understands. Designed so tiny models produce coherent text. | **CDLA-Sharing-1.0** |
| Chat fine-tuning (primary) | **everyday-conversations-llama3.1-2k** (`HuggingFaceTB/everyday-conversations-llama3.1-2k`, 2,379 conversations, `messages` column) | Short, simple, everyday multi-turn chats. Exactly the target behaviour. | **Apache-2.0** |
| Chat fine-tuning (more volume) | **DailyDialog** (`li2017dailydialog/daily_dialog`, 13,118 dialogues, `dialog` = list of utterances) | Human-written everyday dialogues | **CC BY-NC-SA 4.0**: **non-commercial only**, share-alike. Fine for a private learning project. Note it in the README if you publish weights. |
| Optional later | **SmolTalk** (`HuggingFaceTB/smoltalk`, includes an `everyday-conversations` subset) | Bigger and more diverse, but mostly long, complex assistant replies, too hard for a 1–6M model | Apache-2.0 for the new parts. Subsets keep their source licences. |
| Optional | **Synthetic conversations you write or generate** | Full control over style, e.g., templated greetings, name questions, small talk | Yours. If generated with another model, check that service's terms. |
| Avoid initially | Cornell Movie-Dialogs Corpus | Movie scripts: noisy and dramatic. **No licence stated on its page**, so clarify before redistributing. | Unclear |
| Optional | Project Gutenberg books | Public-domain prose for extra pretraining | ⚠️ The permission policy page returned HTTP 503 during verification. Read gutenberg.org's policy yourself before redistributing. Strip the Gutenberg header and footer. |

**DailyDialog note:** the Hugging Face card says the dataset uses a loading script and its viewer is disabled. Newer `datasets` versions may refuse script-based datasets. If so, download the raw files the card links to and parse them in `prepare_data.py`.

### 7.2 Cleaning and normalisation checklist
- Unicode NFC normalisation. Replace curly quotes and dashes consistently (or keep them, but consistently).
- Collapse runs of spaces. Normalise line endings to `\n`. Strip leading/trailing whitespace per message.
- DailyDialog: its utterances have spaces before punctuation ("Hello , how are you ?"). Fix them with a few regex substitutions, or the model will learn the odd spacing.
- Drop items that are empty, extremely long (> context length after tokenisation for chat), or non-English, if detected trivially.
- Deduplicate exact duplicates.
- Never let literal `<|...|>` strings from data become special tokens (encode content with `allow_special=False`).

### 7.3 Splits
- TinyStories: use its provided validation split.
- Conversations: split **by conversation** (90/10 or 95/5), with a fixed seed. Never split inside a conversation.
- Keep the split assignment stable (seeded shuffle, or a hash of the content) so re-running preparation doesn't leak validation data into training.

### 7.4 Formatting conversations for next-token prediction

```
<|bos|><|user|>Hi! What's your name?<|end|><|assistant|>I'm MiniGPT. Nice to meet you!<|end|><|user|>What do you like?<|end|><|assistant|>I like simple stories and friendly chats.<|end|>
```

- Each conversation becomes one token sequence. Concatenate all conversations into the `.bin` stream (the `<|bos|>` marks boundaries), just like stories.
- The model learns: after `<|assistant|>` comes a reply, after the reply comes `<|end|>`, after `<|end|>` comes `<|user|>` (which the chatbot never lets it generate, because it stops at `<|end|>`).
- **Sequence length:** check the token-length distribution. With `block_size` 128, drop or truncate conversations longer than ~128 tokens, or keep only their first turns. Windows that start mid-conversation are acceptable for a first version.
- **Category B improvement, loss masking:** produce a parallel mask so only assistant tokens (and their `<|end|>`) contribute to the loss (targets of user tokens set to −100, which `cross_entropy` ignores via `ignore_index`). This focuses capacity on *replying* instead of on imitating users.

### 7.5 Dataset size vs model capacity
- Rule of thumb from the "compute-optimal" scaling literature: on the order of **~20 training tokens per parameter**. A 1M model wants ~20M tokens, a 6M model ~120M tokens. On CPU you will often train on fewer; that's fine, just expect less fluency.
- **Too little data for the model** → train loss ≪ val loss (overfitting), verbatim memorised replies. **Too small a model for the data** → both losses plateau high together (underfitting): grow the model.
- 2,379 conversations are tiny. That is why pretraining on TinyStories first matters: grammar comes from pretraining, turn-taking from fine-tuning.

### 7.6 Expected limitations (be prepared)
- **Repetition** loops ("I like to play. I like to play. …"). Mitigate with temperature 0.7–0.9, top-k 40, or top-p 0.9.
- **Incoherence** across turns. The model has weak long-range consistency and no world knowledge.
- **Topic drift towards stories** (pretraining dominance). Mitigate with more chat data or more fine-tuning steps, while watching val loss.
- **Memorisation** of fine-tuning examples. Detect it by searching outputs in the training set.

---

## 8. Research Library

Legend: **E** = essential, **O** = optional. Difficulty: ★ easy · ★★ medium · ★★★ hard. All links fetched 2026-11-28 unless marked ⚠️.

### 8.1 Core course and code

| # | Resource | Type | Milestones | What exactly to study | Extract → implement | Diff. | E/O |
|---|---|---|---|---|---|---|---|
| 1 | **Neural Networks: Zero To Hero** (lecture index): https://karpathy.ai/zero-to-hero.html | Video series index | All | Use as the hub. Watch the lectures listed below in order. | – | ★–★★★ | E |
| 2 | **The spelled-out intro to neural networks and backpropagation: building micrograd**: https://youtu.be/VMj-3S1tku0 | Video | M6, §9 | Whole video. | Computational graphs, chain rule, what `.backward()` does, why gradients accumulate (→ `zero_grad`). | ★★ | E |
| 3 | **The spelled-out intro to language modeling: building makemore**: https://youtu.be/PaCmpygFfXo | Video | M5, M6 | Bigram counting model → neural bigram, negative log-likelihood, sampling. | The M6 baseline, the initial loss ≈ ln(V) check, `multinomial` sampling. | ★★ | E |
| 4 | **Building makemore Part 3: Activations & Gradients, BatchNorm**: https://youtu.be/P6sfmUTpUmc | Video | M11, M12 | The section on initial loss and initialisation scale. Activation statistics. | Why init std 0.02 and why an init loss far above ln(V) indicates a bug. | ★★★ | O |
| 5 | **Let's build GPT: from scratch, in code, spelled out.**: https://www.youtube.com/watch?v=kCc8FmEb1nY | Video | M5–M14 | **The most important resource.** Watch completely once without coding, then again milestone by milestone. | Batching, the lower-triangular averaging trick → masking, single head → multi-head, residuals + LayerNorm, the full model. | ★★ | E |
| 6 | **karpathy/ng-video-lecture**: https://github.com/karpathy/ng-video-lecture | Repo | M6–M12 | `bigram.py` (the M6 baseline), `gpt.py` (the whole model in one file). | Read *after* implementing each milestone to compare. **Don't read ahead.** Close the file before you write yours. | ★★ | E |
| 7 | **Let's build the GPT Tokenizer**: https://youtu.be/zduSFxRajkE | Video | M2, M3 | UTF-8 and bytes, BPE training and encoding, regex pre-splitting, special tokens, tokenizer pitfalls. | All of `bpe.py` and special-token handling. | ★★ | E |
| 8 | **karpathy/minbpe**: https://github.com/karpathy/minbpe | Repo | M2, M3 | **`exercise.md`** (a step-by-step BPE exercise: follow it as your M2 task list), then `minbpe/basic.py` (simplest BPE), `minbpe/regex.py` (pre-split + special tokens), `minbpe/base.py` (save/load), `tests/`. | Your BPE design and test ideas. Do the exercise yourself first, then compare. | ★★ | E |
| 9 | **karpathy/nanoGPT**: https://github.com/karpathy/nanoGPT | Repo | M11–M15 | `model.py` (weight tying, init, `configure_optimizers` param groups, `F.scaled_dot_product_attention` usage), `train.py` (LR schedule, eval loop, checkpoint dict, grad accumulation), `data/shakespeare_char/prepare.py` (uint16 `.bin` files), `config/train_shakespeare_char.py`. **Note:** the README (Nov 2025) says nanoGPT is "very old and deprecated" in favour of nanochat. It is still the clearest small reference for this project's scale. | Compare your design after each milestone. Its checkpoint and `.bin` conventions are good models. | ★★ | E |
| 10 | **karpathy/minGPT**: https://github.com/karpathy/minGPT | Repo | M9–M11 | `mingpt/model.py` (very readable attention/block), `mingpt/bpe.py` (GPT-2's byte encoder), `mingpt/trainer.py`. README: "semi-archived", see nanoGPT. | A second view of the same architecture, more object-oriented. Useful when nanoGPT's compactness confuses you. | ★★ | O |
| 11 | **karpathy/build-nanogpt** + **Let's reproduce GPT-2 (124M)**: https://github.com/karpathy/build-nanogpt · https://youtu.be/l8pRSuU81PU | Repo + video | M12, M18 | First ~hour: weight tying, init details (residual scaling), AdamW settings, LR schedule, grad clipping, grad accumulation. Skip GPU/DDP/mixed-precision sections. | Category-B training improvements. | ★★★ | O |
| 12 | **karpathy/nanochat**: https://github.com/karpathy/nanochat | Repo | M16, M17, §13 | Inspect only after M17: `nanochat/tokenizer.py` (special tokens + chat rendering), `nanochat/engine.py` (inference with KV cache), `scripts/chat_cli.py` (terminal chat), `tasks/smoltalk.py` (SFT data). | How a modern full pipeline organises pretrain → SFT → chat. It is GPU-oriented and far beyond this project's scale: study the structure, don't port it. | ★★★ | O |
| 13 | **rasbt/LLMs-from-scratch**: https://github.com/rasbt/LLMs-from-scratch | Repo (book code) | M4–M16 | `ch02` (Working with Text Data), `ch03` (Coding Attention Mechanisms: an excellent slow build-up from simplified to causal multi-head attention), `ch04` (Implementing a GPT Model), `ch05` (Pretraining), `ch07` (Finetuning to Follow Instructions: loss masking, prompt formatting). | A second explanation of each step, in notebooks with many intermediate prints. Great when stuck on shapes. | ★★ | E (ch03) / O |

### 8.2 Conceptual explanations

| # | Resource | Type | Milestones | What to read | Extract | Diff. | E/O |
|---|---|---|---|---|---|---|---|
| 14 | **The Illustrated Transformer** (Jay Alammar): https://jalammar.github.io/illustrated-transformer/ | Article | M8–M10 | Sections on self-attention (Q/K/V vectors and the matrix form), multi-head attention, positional encoding, residuals. Ignore encoder-decoder cross-attention. | Visual intuition for Q, K, V and heads. | ★ | E |
| 15 | **The Illustrated GPT-2**: https://jalammar.github.io/illustrated-gpt2/ | Article | M8, M11, M14 | Part 1 (decoder-only, autoregression), Part 2 (masked self-attention step by step). | How decoder-only differs from the original Transformer. Masking visualised. Generation loop. | ★ | E |
| 16 | **The Annotated Transformer** (Harvard NLP): https://nlp.seas.harvard.edu/annotated-transformer/ | Annotated code article | M8–M10 | Attention and multi-head sections only. (Page title verified; its full body could not be extracted by the fetch tool. Open it in a browser.) | The paper's equations next to code. | ★★★ | O |
| 17 | **Hugging Face LLM Course: Byte-Pair Encoding tokenization**: https://huggingface.co/learn/llm-course/chapter6/5 | Tutorial | M2 | Whole section: training algorithm with a worked example, then tokenisation algorithm. | A small worked example to hand-check your implementation against. | ★ | E |
| 18 | **CS231n: Backpropagation, Intuitions**: https://cs231n.github.io/optimization-2/ | Lecture notes | §9 | Chain rule, gates, "patterns in backward flow", vectorised gradients. | Understanding gradients through matmul, add (residuals) and max. | ★★ | O |
| 19 | **3Blue1Brown: Neural networks topic page**: https://www.3blue1brown.com/topics/neural-networks | Video series | §9 | Page loads, but the lesson list could not be extracted automatically. Browse it for the gradient descent / backpropagation lessons and the transformer and attention lessons. | Geometric intuition. | ★ | O |

### 8.3 Papers

| # | Paper | Milestones | Read exactly | Extract | Diff. | E/O |
|---|---|---|---|---|---|---|
| 20 | **Attention Is All You Need** (Vaswani et al., 2017): https://arxiv.org/abs/1706.03762 | M8–M10 | §3.1 (stack overview, residual + norm), **§3.2.1–3.2.2** (scaled dot-product and multi-head; Figure 2), §3.3 (FFN), §3.4–3.5 (embeddings, positions). Skip §4–6 on first read. | The exact attention formula and the √d_k justification (footnote 4). | ★★★ | E (§3.2) |
| 21 | **Language Models are Unsupervised Multitask Learners** (GPT-2, Radford et al., 2019): https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf | M2, M10, M11 | §2.2 (byte-level BPE input representation), §2.3 (model modifications: LayerNorm moved to sub-block input, final LayerNorm, residual init scaling). | Pre-LN design, byte-level BPE motivation. | ★★ | E (§2.2–2.3) |
| 22 | **Improving Language Understanding by Generative Pre-Training** (GPT-1, Radford et al., 2018): https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf | M15, M16 | §3.1 (unsupervised pretraining objective), §3.2 (fine-tuning). | The pretrain → fine-tune paradigm you use in M15–M16. | ★★ | O |
| 23 | **Neural Machine Translation of Rare Words with Subword Units** (Sennrich et al., 2016): https://arxiv.org/abs/1508.07909 | M2 | §3.2 (BPE algorithm, including the tiny code listing as pseudocode). | Original BPE merge algorithm and the "operate on word frequencies" trick. | ★★ | O |
| 24 | **TinyStories: How Small Can Language Models Be and Still Speak Coherent English?** (Eldan & Li, 2023): https://arxiv.org/abs/2305.07759 | M4, M15 | Abstract, §1, §2 (dataset), skim results on small models. | Why simple data lets tiny models be coherent. Realistic expectations. | ★ | E |
| 25 | **The Curious Case of Neural Text Degeneration** (Holtzman et al., 2019; introduces nucleus/top-p sampling): https://arxiv.org/abs/1904.09751 | M14 | §1, §3 (nucleus sampling definition), Figure 1. | Why greedy decoding repeats. Top-p definition. | ★★ | O |
| 26 | **Decoupled Weight Decay Regularization** (AdamW, Loshchilov & Hutter): https://arxiv.org/abs/1711.05101 | M12 | Abstract + Algorithm 2. | Weight decay applied separately from the adaptive gradient step. | ★★★ | O |
| 27 | **Layer Normalization** (Ba et al., 2016): https://arxiv.org/abs/1607.06450 | M10 | §3 (definition). | What LayerNorm computes per token. | ★★ | O |
| 28 | **Gaussian Error Linear Units (GELUs)**: https://arxiv.org/abs/1606.08415 | M10 | §2 (definition). | Why GELU and not ReLU (smooth; standard in GPT). | ★★ | O |

### 8.4 Official documentation (PyTorch docs `stable` URLs redirect to the current version, 2.15 at verification time)

| # | Page | Milestone | What to extract |
|---|---|---|---|
| 29 | **Learn the Basics**: https://docs.pytorch.org/tutorials/beginner/basics/intro.html | M0 | Tensors, autograd, building a model, optimisation loop. Do the whole tutorial before M6. **E** |
| 30 | **torch.nn.Module**: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html | M6+ | `register_buffer`, `parameters()`, `named_parameters()`, `train()`/`eval()`, `state_dict()`. |
| 31 | **torch.nn.Embedding**: https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html | M6, M7 | Input must be integer IDs. Output shape `(*, embedding_dim)`. |
| 32 | **torch.tril**: https://docs.pytorch.org/docs/stable/generated/torch.tril.html | M8 | Building the causal mask. |
| 33 | **torch.nn.functional.scaled_dot_product_attention**: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html | M9 | Signature `(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, ...)`. The doc page includes a reference implementation: read it *after* writing yours, to compare. |
| 34 | **torch.nn.LayerNorm**: https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html | M10 | `normalized_shape=C`. Which dimensions are normalised. |
| 35 | **torch.nn.functional.cross_entropy**: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html | M6, M11, M16 | Input shape `(N, C)` + target `(N)`. `ignore_index` (default −100) for loss masking. |
| 36 | **torch.optim.AdamW**: https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html | M12 | Parameter groups. Defaults (lr=1e-3, weight_decay=1e-2) differ from the recommended 0.1 and betas (0.9, 0.95). |
| 37 | **Saving and Loading Models**: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html | M13 | "Saving & loading a general checkpoint for inference and/or resuming training". `weights_only=True`. |
| 38 | **torch.load**: https://docs.pytorch.org/docs/stable/generated/torch.load.html | M13 | `weights_only` defaults to True, so only tensors and primitive containers can be loaded. "Never load data from an untrusted source." |
| 39 | **torch.multinomial**: https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html | M14 | Sampling from probabilities. The `generator` argument for reproducibility. |
| 40 | **Reproducibility**: https://docs.pytorch.org/docs/stable/notes/randomness.html | M0, M12 | Seeding all RNGs. What is and isn't deterministic. |
| 41 | **PyTorch Get Started Locally**: https://pytorch.org/get-started/locally/ | M0 | Install command and supported Python versions. |
| 42 | **pytest documentation**: https://docs.pytest.org/en/stable/ | M0 | "Get started", fixtures, `pytest.mark.parametrize`, `pytest.approx`, markers (for `slow`). |
| 43 | **Hugging Face Tokenizers docs**: https://huggingface.co/docs/tokenizers/index | M2 (O) | Only the conceptual "pipeline" pages (normalisation → pre-tokenisation → model → post-processing): a useful mental model for your own design. Not a dependency. |
| 44 | **openai/tiktoken**: https://github.com/openai/tiktoken | M2 (O) | Optional comparison: encode the same sentence with GPT-2's tokenizer and compare token boundaries with yours. |

### 8.5 Datasets

| Dataset | URL |
|---|---|
| Tiny Shakespeare | https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt |
| TinyStories | https://huggingface.co/datasets/roneneldan/TinyStories |
| everyday-conversations-llama3.1-2k | https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k |
| DailyDialog | https://huggingface.co/datasets/li2017dailydialog/daily_dialog |
| SmolTalk | https://huggingface.co/datasets/HuggingFaceTB/smoltalk |
| Cornell Movie-Dialogs Corpus | https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html |
| Project Gutenberg | https://www.gutenberg.org/ ⚠️ (policy page returned 503 during verification) |

**How to study a reference repo without copying:** (1) Implement the milestone yourself from the concept resources. (2) Write and pass your tests. (3) Only then open the reference file and list the differences in your journal. (4) For each difference, decide: is mine wrong, is theirs an optimisation, or is it a style choice? (5) Change your code only after you can explain why, and do it from memory, with the reference closed.

---

## 9. Mathematics Prerequisites

| Topic | Where it appears in GPT | Where in your code | Depth needed | When | Practical exercise |
|---|---|---|---|---|---|
| **Vectors** | Every token is a C-dim vector | embeddings, residual stream | Comfortable: addition, scaling, length | Before M6 | Create two embedding rows and compute their sum and norm in PyTorch. |
| **Matrices and matrix multiplication** | Every `nn.Linear`. QKᵀ. weights·V | attention, MLP, head | **Solid**: shape rule (m×n)·(n×p)=(m×p), batched matmul with leading dims | Before M8 | Predict the output shapes of 10 `@` operations with batch dims, then verify in Python. |
| **Dot product** | Attention score q·k = similarity | attention | Solid intuition: large when vectors point the same way | Before M8 | Compute similarities of 3 hand-made vectors. Observe how scaling the vectors scales the scores. |
| **Probability distributions** | Next-token distribution over V | softmax, sampling | Basic: non-negative, sums to 1, sampling | Before M6 | Sample 10,000 times from [0.7, 0.2, 0.1] with `torch.multinomial` and check the frequencies. |
| **Exponentials and logarithms** | Softmax, log-likelihood, perplexity | loss, eval | Basic rules: log(ab)=log a+log b, exp/log inverse | Before M6 | Show by hand that a uniform guess over V gives loss ln(V). |
| **Softmax** | Attention weights. Output probabilities | attention, sampling | **Solid**, including temperature and why −∞ → 0 probability | Before M8 | Compute softmax([2,1,0]) by hand and at temperatures 0.5 and 2. Also compute softmax([1000, 999]) naively in NumPy (overflow!) and then with max-subtraction. |
| **Derivatives** | Every gradient | implicit (autograd) | Conceptual: rate of change, slope | Before M6 | Differentiate x², eˣ, ln x. |
| **Gradients (partial derivatives)** | Gradient of loss w.r.t. each weight | `.grad` tensors | Conceptual: the direction of steepest increase. Gradient descent steps against it. | Before M6 | Minimise f(w)=(w−3)² with manual gradient descent in plain Python, trying lr 0.1, 1.0, 1.1. |
| **Chain rule** | Backprop through layers | autograd | Conceptual, with one worked example | During M6 (micrograd video) | Backprop by hand through y = (a·b + c)², then verify with PyTorch autograd. |
| **Backpropagation** | `loss.backward()` | trainer | Conceptual: gradients flow backwards. Residuals pass gradients through unchanged. | During M6 | Watch micrograd. Explain in the journal why `zero_grad` is needed. |
| **Cross-entropy** | The loss | `F.cross_entropy` | **Solid**: −log p(correct). Link to perplexity = exp(loss). | Before M6 | Compute the loss for p(correct) = 0.9, 0.5, 0.01. Explain why the loss is unbounded. |
| **Optimisation (SGD → Adam)** | AdamW updates | optim.py | Conceptual: momentum, per-parameter adaptive step, weight decay | M12 | Compare SGD vs AdamW on the bigram model and plot both curves. |
| **Mean and variance** | LayerNorm. Initialisation | LayerNorm, init | Basic | M10 | Normalise a vector to mean 0, variance 1 by hand. Compare with `nn.LayerNorm` without affine parameters. |
| **Numerical stability** | Softmax with −∞ masks. Log-softmax in CE. √d scaling | attention, loss | Know the three pitfalls: overflow in exp, log(0), a softmax saturated by large dot products | M8 | Show that the dot product variance of random d-dim vectors grows ∝ d, and that dividing by √d restores ~1. |

**Not needed:** eigenvalues, measure theory, convex optimisation proofs, matrix calculus beyond shapes.

---

## 10. Testing and Debugging Strategy

### 10.1 Test catalogue

| Test | Proves | Milestone |
|---|---|---|
| **Tokenizer round-trip** (ASCII, Unicode, emoji, empty, whitespace-only) | encode/decode are inverses; no information lost | M1–M2 |
| **Tokenizer determinism** | Training twice gives the same merges, so data and model stay compatible | M2 |
| **Vocabulary consistency** | `vocab_size` = 256 + merges + specials; special IDs unique and ≥ regular range; save/load equal | M3 |
| **Special-token safety** | User text can't produce control tokens | M3 |
| **Data range test** | `max(train.bin) < vocab_size` | M4 |
| **Batch shape/shift test** | x, y shapes (B,T), int64, `y[:, :-1] == x[:, 1:]` | M5 |
| **Initial loss test** | Model output is ~uniform at init (loss ≈ ln V): init and loss wiring are correct | M6, M11 |
| **Tensor dimension tests** | Every module's output shape; batch size 1 and T=1 edge cases | M7–M11 |
| **Attention weight tests** | Rows sum to 1; upper triangle exactly 0 | M8 |
| **Causality (future-perturbation) test** | Changing token t changes no output at positions < t: **no information leakage** | M8–M11 |
| **Equivalence tests** | Multi-head (h=1) = single-head; manual = `F.scaled_dot_product_attention` | M9 |
| **Residual identity test** | Wiring is pre-LN residual | M10 |
| **Parameter count test** | Architecture matches the specification; tying works | M11 |
| **Gradient flow test** | After backward, every parameter has a finite, non-None gradient (nothing disconnected) | M11 |
| **Overfit-one-batch test** | Model + loss + optimizer can learn at all. **The single most valuable test.** | M12 |
| **Loss-reduction test** | Loss on a tiny dataset decreases over N steps | M12 |
| **LR schedule / param groups tests** | Optimiser configured as intended | M12 |
| **Checkpoint round-trip** | Identical logits after save/load; resume continues smoothly | M13 |
| **Sampling unit tests** | Greedy = argmax, top-k count, top-p mass, temperature limits | M14 |
| **Generation tests** | Length bounds, stop tokens, determinism with seed, long prompts | M14 |
| **Chat format snapshot test** | Train and inference templates are identical | M16 |
| **End-to-end chatbot test** | Scripted multi-turn session on a tiny model runs without error and truncates correctly | M17 |

### 10.2 The classic bugs and how to catch them

| Bug | Symptom | Catching test / fix |
|---|---|---|
| **Wrong causal mask** (triu, missing, not sliced to T) | Train loss drops impossibly low (e.g., < 0.5 on Shakespeare char), but generation is garbage | Causality test. Check that `mask[:T,:T]` is used. |
| **Target not shifted / shifted twice** | Loss → ~0 (predicting the input itself) or never improves | Batch shift test. Decode x and y side by side. |
| **cross_entropy on (B,T,V) directly** | Shape error, or silently wrong if B==V by coincidence | Reshape to (B·T, V) and (B·T). |
| **Head reshape mix-up** (view without transpose) | Trains, but worse than expected; no error! | Equivalence test against single-head with h=1, and against SDPA. |
| **Softmax over wrong dim** | Attention rows don't sum to 1 | Weight test. |
| **Tokenizer/model vocab mismatch** | Index errors in embedding, or meaningless output after swapping tokenizers | Checkpoint stores tokenizer hash + vocab size; validate on load. |
| **Train/inference template mismatch** | Fine-tune val loss good, chatbot nonsense / never stops | Snapshot test; print the exact prompt token IDs in chat debug mode. |
| **Forgot `model.eval()` / `no_grad` during eval** | Noisy val loss, memory growth | Code review checklist; assert `not model.training` inside estimate_loss. |
| **Forgot `zero_grad`** | Loss explodes after a few steps | Overfit test fails. |
| **LR too high** | Loss NaN or oscillates | Lower LR ×3; check grad norm logging. |
| **dtype issues** (uint16 into Embedding) | Runtime error | Convert to int64 in `get_batch`. |
| **Position index on wrong device** | Runtime error when moving to GPU | Create `arange` with `device=idx.device`. |

**Debugging habits:** Always print shapes when something breaks. Reproduce with Config A and B=2, T=8. Log the gradient norm every step. Keep one "known good" checkpoint and a fixed eval prompt set to detect regressions.

---

## 11. Training, Evaluation and Inference in Depth

### 11.1 Terms

| Term | Meaning in this project |
|---|---|
| **Training from scratch** | Starting from randomly initialised weights. You do this in M12 and M15. |
| **Pretraining** | Training from scratch on a large general corpus with plain next-token prediction (TinyStories) to learn language itself. |
| **Fine-tuning** | Continuing training of a *pretrained* model on a smaller, specific dataset (conversations), usually with a lower LR and fewer steps, to teach a format or behaviour. |
| **Inference** | Using a trained model to produce outputs, with no gradients and no weight changes. |

### 11.2 One training step, precisely
1. **Batch:** `x, y` of shape (B,T).
2. **Forward pass:** `logits = model(x)`, shape (B,T,V). Each position's logits are the model's guess for the next token.
3. **Loss:** cross-entropy between `logits.view(B*T, V)` and `y.view(B*T)`, averaged over all B·T predictions. Internally: log-softmax, then pick −log p(correct).
4. **Backward pass:** `loss.backward()` computes ∂loss/∂θ for every parameter θ via the chain rule (autograd). The gradients are stored in `.grad`.
5. **Clip:** `clip_grad_norm_(params, 1.0)` rescales gradients if their global norm is too large, which prevents rare destabilising updates.
6. **Update:** `AdamW.step()`. Each parameter moves against its gradient, scaled by the learning rate. Adam keeps running averages of each gradient (momentum) and of its square (adaptive per-parameter step size). The "W" applies weight decay (shrinking weights slightly towards 0) separately from the gradient step.
7. **Reset:** `zero_grad(set_to_none=True)`.
8. **Learning rate:** the step size. Warmup avoids large, noisy updates while Adam's statistics are still poor. Cosine decay lets the model settle into a good minimum at the end.
9. **Validation:** periodically compute the average loss on held-out data (no gradients). This is the honest measure of generalisation.
10. **Checkpoint:** save when val loss improves (best) and periodically (latest, for resuming).

### 11.3 Is the model learning something useful?

| Signal | Healthy | Unhealthy |
|---|---|---|
| Initial loss | ≈ ln(V) | ≫ ln(V) → init/tying bug. ≪ ln(V) → leakage. |
| Train loss | Steady decrease, flattening | Flat from the start (LR too low / bug), NaN (LR too high) |
| Val vs train | Close for pretraining | Val rising while train falls → overfitting: stop, add data or dropout |
| Comparison to baseline | Clearly below the bigram model's loss | ≈ bigram → attention isn't contributing (mask/reshape bug?) |
| Perplexity exp(val loss) | Decreasing. Interpret as "choosing among ~N tokens" | – |
| Samples at fixed prompts | Progression over training: random chars → words → grammar → coherent sentences | Stuck at word salad |
| Chat metrics | Stop-token rate > 80%, distinct-2 not collapsing, replies relate to the prompt | Never stops, loops, copies training data |

### 11.4 Generation methods

| Method | How | Effect |
|---|---|---|
| **Greedy** | Always take argmax | Deterministic. Tends to loop and repeat. |
| **Temperature τ** | Divide logits by τ before softmax | τ < 1 sharpens (safer, more repetitive). τ > 1 flattens (more diverse, more errors). τ → 0 ≈ greedy. |
| **Top-k** | Keep the k highest logits, set the rest to −∞, then sample | Cuts off the long tail of unlikely tokens. k≈20–50 for V=2048. |
| **Top-p (nucleus)** | Sort probabilities, keep the smallest prefix whose cumulative probability ≥ p (always at least 1 token), then sample | Adapts the candidate set size to the model's confidence. p≈0.9. |
| **EOS / stop tokens** | Stop when the sampled ID ∈ {`<|end|>`} | Ends a reply cleanly. Your fine-tuning data must end every assistant turn with it. |
| **Max new tokens** | Hard limit (e.g., 64–100) | Guarantees termination. |
| **Context cropping** | Feed only the last `block_size` tokens | The position embedding table has only `block_size` rows. |

Recommended chat defaults: τ = 0.8, top-k = 40 (or top-p = 0.9), max 80 new tokens.

### 11.5 Conversation memory
The model is **stateless**: each forward pass sees only the token IDs you give it. "Memory" is simulated by re-sending the whole formatted history every turn:

```
turn 1 input : <|bos|><|user|>Hi<|end|><|assistant|>
turn 1 output:                                     Hello! How are you?<|end|>
turn 2 input : <|bos|><|user|>Hi<|end|><|assistant|>Hello! How are you?<|end|><|user|>Good, you?<|end|><|assistant|>
```

When `len(prompt) + max_new_tokens > block_size`, drop the **oldest complete turns** (keep `<|bos|>`). Anything dropped is forgotten. With `block_size` 128, expect roughly 2–4 short turns of memory. This is a hard architectural limit, not a bug.

---

## 12. Development Workflow

### 12.1 Git and branching
- `main` always passes `pytest`.
- One branch per milestone: `m02-bpe`, `m08-attention`, …. Merge to `main` (squash or regular) when the milestone's DoD is met.
- Never commit `data/`, `checkpoints/`, `.venv/`. Commit small tokenizer JSONs only if you want them versioned.
- Tag notable models: `git tag v0.1-tinystories-pretrain` together with a journal entry describing the checkpoint (store the checkpoint outside git).

### 12.2 When to commit
| Commit | Contents |
|---|---|
| "Project skeleton" | M0 files, smoke test |
| "Char tokenizer + tests" | M1 |
| "BPE training/encode/decode + tests" | M2 (maybe 2–3 commits: naive, fast, cache) |
| "Special tokens + tokenizer serialisation" | M3 |
| "Data preparation scripts" | M4, with documented commands in README |
| "Batching" | M5 |
| "Bigram baseline + training loop" | M6 |
| One commit per model component | M7, M8, M9, M10, each with its tests |
| "Full GPT model" | M11 |
| "Trainer, optimizer, configs, logging" | M12 |
| "Checkpointing + resume" | M13 |
| "Sampling + generation" | M14 |
| "TinyStories pretraining config + results" | M15 (config + journal, no weights) |
| "Chat format + SFT data + fine-tune" | M16 |
| "Terminal chatbot" | M17 |
Rule: commit whenever a new test passes. Never commit failing tests to `main`.

### 12.3 Configuration, logging, reproducibility
- All hyperparameters live in `configs/*.json`. Scripts accept `--config` plus a few overrides. Copy the resolved config into the checkpoint and into the run's log directory.
- Use the standard `logging` module (INFO to console, DEBUG to `artifacts/runs/<run>/train.log`) plus a CSV of metrics. `print` only in scripts.
- Seed Python, NumPy and torch at startup. Use a dedicated seeded `torch.Generator` for batch sampling and generation. Record the seed in the checkpoint. Bit-exact reproducibility across machines isn't guaranteed (see the PyTorch Reproducibility note); same-machine repeatability is the goal.
- Device: `device: "auto"` in config → `cuda` if available, else `cpu`. Move model and batches with `.to(device)`. Tune `torch.set_num_threads` once and store the value in the config.

### 12.4 Documentation
- `README.md`: what it is, setup, the exact command sequence (prepare → tokenizer → encode → train → chat), a sample transcript, licences of the data used.
- `docs/JOURNAL.md`: one entry per experiment (date, git commit, config, data, tokens seen, final train/val loss, samples, conclusion). This is where most of the learning happens.

### 12.5 Suggested GitHub milestones and issues
GitHub **Milestones**: `v0.1 Tokenizer` (M0–M3) · `v0.2 Data` (M4–M5) · `v0.3 Model` (M6–M11) · `v0.4 Training` (M12–M13) · `v0.5 Generation` (M14–M15) · `v1.0 Chatbot` (M16–M17) · `v1.x Improvements` (M18 + category B).

Issues (one per bullet, labelled `tokenizer`, `data`, `model`, `training`, `inference`, `test`, `docs`):
1. Set up venv, pyproject, pytest, .gitignore
2. Character tokenizer with round-trip tests
3. Naive byte-level BPE training + encode/decode
4. Fast BPE training via chunk frequencies + encode cache
5. Special tokens + tokenizer JSON format
6. Prepare Tiny Shakespeare + TinyStories subset
7. Encode datasets to uint16 .bin + meta.json
8. get_batch with shift tests
9. Bigram baseline + minimal training loop
10. Token + positional embeddings
11. Single-head causal attention + causality test
12. Multi-head attention + SDPA equivalence test
13. MLP + pre-LN Block
14. GPT model, tying, init, parameter count test
15. Trainer: AdamW groups, LR schedule, eval, logging, overfit test
16. Checkpoint save/load/resume
17. Sampling (temperature, top-k, top-p) + generate
18. TinyStories pretraining run (Config B) + journal entry
19. Chat format module + snapshot tests
20. Conversation dataset preparation + fine-tune run
21. Terminal chatbot with history truncation
22. Evaluation prompt set + metrics script
23. README with full reproduction instructions

---

## 13. Scope Control and Future Extensions

### A. Required for v1.0
Char tokenizer (as a stepping stone) · byte-level BPE with special tokens · data prep for TinyStories + one conversation set · batching · GPT model (Config B) with tied weights · AdamW + warmup/cosine + clipping · validation + CSV logging · checkpoints with resume · greedy/temperature/top-k sampling · chat format + fine-tune · terminal chat with history truncation · test suite in §10.

### B. Useful after v1.0 (roughly in recommended order)
| Improvement | Why it helps | Effort |
|---|---|---|
| **Loss masking** (assistant tokens only) | More capacity for replying | Small |
| **Top-p sampling** | Better diversity/quality trade-off | Small |
| **Better init** (residual projections scaled by 1/√(2·n_layer), as in GPT-2 §2.3) | More stable training for deeper models | Small |
| **Use `F.scaled_dot_product_attention`** in place of your manual path (keep the test!) | Speed and memory | Small |
| **Config C** + more pretraining data | Fluency | Compute time |
| **Regex pre-tokenisation like GPT-2's** (requires the `regex` package for Unicode classes) | Better token boundaries | Medium |
| **More/varied chat data**, synthetic templated conversations for identity ("What's your name?") | Consistent persona | Medium |
| **Evaluation script** (fixed prompts, distinct-n, stop-rate, perplexity per checkpoint) | Objective comparisons | Medium |
| **Sequence packing with document masks / starting windows at `<|bos|>`** for chat data | Cleaner training examples | Medium |
| **Larger context** (256–512) | Longer conversation memory. Cost ∝ T². | Config change + compute |

### C. Deliberately postponed
| Feature | Why not now |
|---|---|
| **KV caching** | Only speeds up generation. At 128–256 tokens and ~1M params, generation is already fast. It adds complexity to attention and generation and must be verified against the non-cached path. Do it as a dedicated learning exercise later (nanochat's `engine.py` is a reference). |
| **Mixed precision** (bf16/fp16 autocast) | Main benefit is on GPUs. On CPU, gains are uncertain and it adds numerical-stability concerns that confuse debugging. |
| **Quantisation** | The model is already tiny (4–25 MB). Nothing to gain. |
| **Web interface** | Not ML learning. The terminal suffices. |
| **Rotary embeddings (RoPE), RMSNorm, SwiGLU, GQA** | Modern refinements with small gains at this scale. Learn them after the GPT-2 baseline is solid and measured. |
| **Instruction fine-tuning beyond chat** (tasks, reasoning) | 1–6M-parameter models can't do it meaningfully. |
| **RLHF / DPO** | Requires preference data and far more capacity. |
| **`torch.compile`, distributed training, custom kernels** | Optimisation work, not understanding. Windows/CPU support for compile adds friction. |
| **Using pretrained weights (GPT-2)** | Defeats "from scratch". Possible later as a comparison exercise. |

---

## 14. Final Checklists

### 14.1 Mathematics checklist
- [ ] I can predict output shapes of batched matrix multiplications.
- [ ] I can compute softmax by hand and explain temperature and −∞ masking.
- [ ] I can explain why the dot product measures similarity and why we divide by √d.
- [ ] I can compute cross-entropy for a given probability and explain ln(V) at init.
- [ ] I can explain gradient descent with a 1-D example and the effect of the learning rate.
- [ ] I can backpropagate by hand through a 3-operation expression and verify with autograd.
- [ ] I can explain what LayerNorm normalises.
- [ ] I can explain momentum and weight decay in AdamW in two sentences each.
- [ ] I know the three numerical stability pitfalls (exp overflow, log 0, saturated softmax).

### 14.2 Testing checklist
- [ ] Tokenizer: round-trip, determinism, vocab size, save/load, special-token safety
- [ ] Data: id range, `.bin` size, decoded sample readable
- [ ] Batching: shapes, dtype, shift, bounds, determinism
- [ ] Model: shapes for all modules, init loss ≈ ln V, parameter count, tying, gradient flow
- [ ] Attention: weights rows sum 1, upper triangle 0, causality, h=1 equivalence, SDPA equivalence
- [ ] Training: overfit one batch, loss decreases, LR schedule, param groups
- [ ] Checkpoint: identical logits, resume, mismatch detection
- [ ] Inference: sampling unit tests, stop tokens, determinism, long prompts
- [ ] Chat: format snapshot, truncation keeps whole turns, end-to-end scripted session

### 14.3 Definition of Done for the whole project
1. A fresh clone can reproduce the pipeline with the README's command sequence (data → tokenizer → encode → pretrain → fine-tune → chat).
2. `pytest` passes, covering every item in 14.2. Slow end-to-end tests are marked and pass too.
3. The tokenizer is your own byte-level BPE (≈2,048 tokens) with special tokens, saved as JSON and validated against checkpoints.
4. The model is your own GPT implementation. Its parameter count matches the hand calculation, and the causality tests pass.
5. The pretrained checkpoint generates grammatical simple English from "Once upon a time" (journal shows samples + loss curves, with val loss clearly below the bigram baseline).
6. The fine-tuned checkpoint ends ≥ 80% of replies with `<|end|>` on the fixed prompt set and produces on-topic short replies to greetings and simple questions.
7. `scripts/chat.py` supports at least 10 turns without crashing, truncates history correctly, and supports `/reset` and temperature changes.
8. Checkpoints resume training without a loss spike.
9. The journal documents every major experiment, and the README states dataset licences.
10. You can explain, without notes, every arrow in the architecture diagram in §2.2.

### 14.4 The first five concrete tasks
1. **Set up the environment (M0):** create `.venv` (try Python 3.14; fall back to 3.12 if `pip install torch` fails), install the stack, create the folder skeleton, `pyproject.toml`, `.gitignore`, and one smoke test. Run `pytest`, then commit on a branch `m00-setup`.
2. **Do the PyTorch "Learn the Basics" tutorial** (§8 #29) and **watch the micrograd lecture** (§8 #2). In `docs/JOURNAL.md`, write in your own words what `requires_grad`, `.backward()`, `.grad` and `optimizer.step()` do.
3. **Do the math warm-ups:** softmax by hand (with temperature), the cross-entropy of a uniform guess = ln(V), and 1-D gradient descent on (w−3)² in plain Python with three learning rates.
4. **Download Tiny Shakespeare and build the character tokenizer (M1)** with round-trip, determinism and save/load tests. Confirm the vocabulary size is 65.
5. **Watch "Let's build GPT" once end-to-end without coding**, then watch "Let's build the GPT Tokenizer" up to the BPE implementation and open minbpe's `exercise.md`. Write the M2 task list in your own words as a GitHub issue before starting `bpe.py`.
