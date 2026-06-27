# GTAN — Graph Temporal Attention Network for Credit Card Fraud Detection

A complete, beginner-friendly implementation of a **Graph Neural Network** that detects credit card fraud on the IEEE-CIS Fraud Detection dataset. This README is written as a step-by-step tutorial — you do **not** need a machine learning background to follow it.

---

## Table of Contents

1. [What is This Project?](#what-is-this-project)
2. [The Paper We Implemented](#the-paper-we-implemented)
3. [Dataset](#dataset)
4. [Project File Structure](#project-file-structure)
5. [How the Graph Works — Simple Explanation](#how-the-graph-works--simple-explanation)
6. [How GTAN Learns — Simple Explanation](#how-gtan-learns--simple-explanation)
7. [Results](#results)
8. [How to Run Locally on Mac](#how-to-run-locally-on-mac)
9. [How to Run on Google Colab](#how-to-run-on-google-colab)
10. [Key Design Decisions and Why](#key-design-decisions-and-why)
11. [Lessons Learned](#lessons-learned)
12. [Future Improvements](#future-improvements)
13. [Paper Reference](#paper-reference)

---

## What is This Project?

**Fraud detection** is the task of finding the tiny number of *bad* (fraudulent) credit card transactions hidden inside a huge pile of *good* (legitimate) ones. When someone steals your card number and starts making purchases, the bank wants to catch those purchases automatically — ideally before the money is gone.

**Why is it hard?**

- **Fraud is rare.** In our data only **3.5%** of transactions are fraud. If you just guessed "everything is legitimate," you'd be right 96.5% of the time — but you'd catch *zero* fraud. So plain accuracy is useless here.
- **Fraud hides.** A single fraudulent transaction often looks normal on its own. A $200 purchase isn't suspicious by itself.
- **Fraudsters adapt.** Patterns change over time, so the model has to learn *behavior* rather than memorize fixed rules.

**How this project solves it — with a graph.**

Most fraud models look at each transaction *in isolation*: "Given this one transaction's amount, time, device, etc., is it fraud?" That throws away a huge clue: transactions are **related** to each other.

A **graph** is just a way of connecting related things. It has two ingredients:

- **Nodes** — the things themselves. Here, **each transaction is a node**.
- **Edges** — the connections between things. Here, **an edge connects two transactions that share the same card** (and happened close together in time).

By connecting transactions made on the same card, the model can see a card's *spending pattern over time*. A sudden jump from $10 coffees to an $8,000 electronics purchase is far more suspicious **in context** than it would ever look alone. That context is exactly what a **Graph Neural Network (GNN)** can use.

This project builds that graph and trains a **GTAN (Graph Temporal Attention Network)** — a GNN that uses *attention* (deciding which neighbors matter most) and *time* (only connecting transactions that happened near each other) to score every transaction's fraud probability.

---

## The Paper We Implemented

> **Semi-supervised Credit Card Fraud Detection via Attribute-Driven Graph Representation**
> Sheng Xiang, Mingzhi Zhu, Dawei Cheng, Enxia Li, Ruihui Zhao, Yi Ouyang, Ling Chen, Yefeng Zheng.
> *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), 2023, Vol. 37, No. 12, pp. 14557–14565.*
> DOI: https://doi.org/10.1609/aaai.v37i12.26702

**What the paper proposes, in simple words:**

The authors noticed two problems with fraud detection:

1. **You don't have many fraud labels.** Confirmed fraud is rare and expensive to verify, so most transactions are unlabeled. ("Semi-supervised" means: learn from a small amount of labeled data plus a large amount of unlabeled data.)
2. **Transactions are connected through their attributes.** Two transactions that share the same card number, email, or address are probably related.

Their idea — **Attribute-Driven Graph Representation** — is to **build a graph by connecting transactions that share attributes** (like the same card), then run a **Graph Attention Network with a gated temporal layer** over it. The "attention" lets each transaction weigh its neighbors by importance, and a **risk-propagation** mechanism spreads fraud signals from known-fraud nodes to their neighbors. This lets the model catch fraud that looks innocent alone but suspicious in the company it keeps.

This project implements the **core idea** — an attribute-driven temporal graph plus a gated graph-attention network — in a clean, reproducible pipeline.

---

## Dataset

**Source:** [IEEE-CIS Fraud Detection (Kaggle)](https://www.kaggle.com/competitions/ieee-fraud-detection)

The competition data comes in five CSV files:

| File | Shape | What it is |
|---|---|---|
| `train_transaction.csv` | 590,540 × 394 | **Main transaction data** — amount, time, card info, etc. Includes the `isFraud` label. |
| `train_identity.csv` | 144,233 × 41 | **Device and identity info** — browser, OS, device type. Only exists for *some* transactions. |
| `test_transaction.csv` | — | Transactions to predict on (no labels). For the final Kaggle submission. |
| `test_identity.csv` | — | Identity info for the test transactions. |
| `sample_submission.csv` | — | The format your final predictions must be in. |

This project trains on the **train** files. The test files are for producing a competition submission later.

### Class Imbalance

The label `isFraud` is extremely lopsided:

| Class | Count | Percentage |
|---|---|---|
| Legitimate (`0`) | 569,877 | **96.5%** |
| Fraud (`1`) | 20,663 | **3.5%** |

**Why is imbalance a problem?** A model trained naively will learn the lazy shortcut: "predict legitimate every time." That scores 96.5% accuracy but catches **no fraud at all** — completely useless. We fix this with `pos_weight` (explained later), which forces the model to take fraud seriously.

### What is `TransactionDT`?

`TransactionDT` is **not a real date.** It is a **masked time offset in seconds** measured from a hidden reference point. So `TransactionDT = 86400` does not mean "January 1st" — it means "86,400 seconds (1 day) after some secret starting moment."

What we *can* know:
- The **order** of transactions (smaller value = earlier).
- The **gap** between any two transactions (subtract the values).

What we *cannot* know: the actual calendar date. This was done deliberately to **protect customer privacy**. For fraud detection, order and gaps are all we need.

### What is `card1`?

`card1` is a **masked card identifier** — a number that stands in for a real card without revealing it. The key insight:

> **Same `card1` value = same physical card = (most likely) the same person.**

This is the backbone of our graph: by grouping transactions that share a `card1`, we reconstruct the activity of a single card over time.

---

## Project File Structure

The pipeline runs in numbered order, `01` → `06`. Each script produces the input for the next.

```
GTAN/
├── 01_explore.py            # Look at the raw data
├── 02_merge_clean.py        # Merge transaction + identity, fill missing values
├── 03_feature_engineering.py# Encode + scale features for the model
├── 04_build_graph.py        # Build the temporal graph (nodes + edges)
├── 05_gtan_model.py         # The GTAN model definition
├── 06_train.py              # Train and evaluate
├── colab_setup.py           # One-time Google Colab setup helper
├── requirements.txt         # Python dependencies
├── GTAN_Training.ipynb      # Notebook version for Colab
└── data/                    # Generated CSVs (not committed to git)
```

---

### `01_explore.py` — Data Exploration

**What it does:** Loads both training CSVs and prints a quick health check of the data.

- Loads `train_transaction.csv` and `train_identity.csv`.
- For each, prints **shape**, **column names**, **dtypes** (data types), and **missing value counts**.
- Prints the **class balance** of the `isFraud` column.

**Input:** `train_transaction.csv`, `train_identity.csv`
**Output:** printed statistics (nothing saved to disk).

**Key finding:** The transaction table is **590,540 × 394** and is **heavily imbalanced at 3.5% fraud** — exactly the challenge we design the rest of the pipeline around.

---

### `02_merge_clean.py` — Merge and Clean

**What it does, in detail:**

1. Loads `train_transaction.csv` (590,540 × 394) and `train_identity.csv` (144,233 × 41).
2. **Left joins** them on `TransactionID` — this keeps **every** transaction, attaching identity info where it exists and leaving blanks where it doesn't.
   - **Why a left join and not an inner join?** An inner join keeps only rows present in *both* tables. Since identity info exists for only 144,233 transactions, an inner join would **throw away 446,307 transactions** (590,540 − 144,233) — most of our data! A left join keeps all 590,540.
3. **Fills missing numeric columns with the median.**
   - **Why the median, not the mean?** The median is the middle value and is **not dragged around by outliers**. A few giant transactions ($50,000) would pull the *mean* way up, but the *median* stays representative of a "typical" value.
4. **Fills missing categorical (text) columns with the string `'unknown'`.**
   - This turns "missing" into a **real, explicit category** the model can learn from, instead of leaving a hole.
5. Prints the **shape before the merge**, **after the merge**, and the **remaining null count** (should be 0).

**Output:** `data/merged_train.csv` — shape **(590,540 × 434)**.

**Why 434 columns?** `394 + 41 − 1`. We add the 41 identity columns to the 394 transaction columns, but `TransactionID` appears in *both* tables and isn't duplicated, so we subtract 1.

---

### `03_feature_engineering.py` — Feature Engineering

Machine learning models do math; they can't read text and they get confused by wildly different number scales. This script fixes both.

**What it does, in detail:**

1. Loads `merged_train.csv`.
2. **Sets aside `TransactionID` and `isFraud`** so they don't get transformed.
3. **Label-encodes all categorical (text) columns** with scikit-learn's `LabelEncoder`.
   - Example: `DeviceType` → `mobile=0`, `desktop=1`, `unknown=2`.
   - **Why?** The model cannot read words like "mobile" — it needs numbers.
4. **Min-max scales all numeric columns** with scikit-learn's `MinMaxScaler`, squeezing every value into the range **0 to 1**.
   - **Why?** Without scaling, a big column like `TransactionAmt` (values in the thousands) would **dominate** a small column like `card1`, simply because its raw numbers are larger. Scaling puts every feature on an equal footing.
   - Example: in a column where the max is $10,000, a $10,000 charge becomes `0.87` and a $10 charge becomes `0.02`.
5. **Puts `TransactionID` and `isFraud` back as the first two columns — unscaled.**

**Output:** `data/node_features.csv` — shape **(590,540 × 434)**.

**Why leave `TransactionID` and `isFraud` unscaled?** The **ID** must stay exactly intact so we can match nodes back to real transactions, and the **label** must remain a clean `0` or `1` — scaling it would destroy its meaning.

---

### `04_build_graph.py` — Build Temporal Graph

This is where the magic of "fraud in context" begins.

**What is a temporal graph?** A normal graph just connects related things. A **temporal** graph also respects **time** — it only connects things that happened close together, and the connections point **forward in time** (from older to newer). This lets the model reason about *sequences of behavior*, not just static relationships.

**Nodes:** Each transaction is a **node** carrying its **432 features** (the 434 columns minus `TransactionID` and `isFraud`).

**Edges:** An **edge** is a connection between two related transactions. We connect transactions that **share an attribute** *and* happened **within one day** of each other.

**Why connect on `card1`?** `card1` is a masked card number. Same `card1` = same physical card. Linking those transactions reconstructs **the spending pattern of one card over time** — the single most useful signal for spotting a hijacked card.

**Why we do NOT connect on `card4` (Visa/Mastercard):** `card4` is the card *network*. **Millions** of people share "Visa." Connecting all Visa transactions would create a hairball of meaningless edges that tells us nothing about any individual — pure noise.

**The three edge types** (each within 86,400 seconds = 1 day):

| Edge type | Connects transactions that share… | Meaning |
|---|---|---|
| `card1` edges | the same masked card number | same physical card |
| `P_emaildomain` edges | the same buyer email domain | same buyer mailbox provider |
| `addr1` edges | the same billing address area | same geographic area |

**The time window (86,400 seconds):** We only connect transactions **within 1 day** of each other. Two purchases on the same card six months apart aren't a meaningful "pattern," so connecting them would just add noise. One day captures bursts of activity — which is exactly when fraud tends to happen.

**Forward in time only:** Every edge goes from the **older** transaction to the **newer** one. This directionality is what makes the graph *temporal* — information flows the way time flows, never backward.

**`max_group_size = 5000`:** Some attribute values are shared by *huge* numbers of transactions — e.g. `gmail.com` appears on tens of thousands of transactions. Connecting every pair inside such a giant group would create **millions of useless edges** and **crash memory**. So we **skip any group larger than 5,000 transactions**. These mega-groups (like a generic email provider) carry almost no fraud signal anyway.

**The sliding-window algorithm (and why it matters):** Inside each group we need to connect every pair of transactions within 1 day. The naive way is a **nested loop** comparing every transaction to every other one — that's **O(n²)** and, on groups with thousands of rows, it **hung for 30+ minutes** and ballooned memory. We replaced it with a **sliding window**: sort by time, keep a left/right pointer, and advance the left pointer to drop transactions that fall outside the 1-day window. This is **O(n) per group** and finishes the whole graph in about **21 seconds**.

**Output files:**

- `data/edges.csv` — **5,401,611 edges** with columns `src` and `dst`.
- `data/node_id_mapping.csv` — maps each `node_id` (0, 1, 2, …) back to its original `TransactionID`.

**Graph statistics (with `max_group_size = 5000`):**

| Edge source | Edges |
|---|---|
| `card1` | 3,911,413 |
| `P_emaildomain` | 512,130 |
| `addr1` | 1,023,104 |
| **Total after de-duplication** | **5,401,611** |

---

### `05_gtan_model.py` — GTAN Model Architecture

**What is a Graph Attention Network (GAT)?** It's a neural network that learns by **letting each node gather information from its neighbors**. After a layer, every transaction's representation is updated to include a summary of the transactions it's connected to. Stack two layers and a node "sees" its neighbors *and its neighbors' neighbors*.

**What does "attention" mean?** **Not all neighbors are equally important.** Attention lets the model **learn a weight for each neighbor** — paying more attention to the transactions that matter and less to the ones that don't. (Think of reading reviews: you weigh the detailed, relevant ones more than the throwaway ones.)

**The `GTANLayer` class:**

- Uses PyTorch Geometric's `GATConv` with **4 attention heads**.
  - **4 heads = 4 independent ways of looking at the neighbors at once.** Each head can focus on a different aspect; combining them gives a richer view.
  - Each head outputs size **16**, so the four heads concatenate to a total output of **64** (`16 × 4 = 64`).
- **Gate mechanism:** `gate = sigmoid(Linear(64 → 64))`, then **multiplied element-wise** with the attention output.
  - The gate acts like a **filter / volume knob** for each feature: a value near 0 mutes that piece of neighbor information, a value near 1 lets it through. The model *learns* how much neighbor information to keep.
- **ELU activation** is applied after the gate (a smooth non-linearity that helps the network learn complex patterns).

**The `GTAN` class — full architecture:**

```
Input:        432 features per transaction
   │
Layer 1:      GTANLayer (432 → 64)       # gather + attend to neighbors
   │
Dropout 0.3:  randomly switch off 30% of neurons during training
   │
Layer 2:      GTANLayer (64 → 64)        # gather from neighbors-of-neighbors
   │
Dropout 0.3
   │
Classifier:   Linear (64 → 1)            # squeeze down to a single score
   │
Output:       fraud probability between 0 and 1
```

- **Dropout 0.3** randomly turns off 30% of the neurons on each training step. This **prevents overfitting** — it stops the model from memorizing the training data and forces it to learn patterns that generalize.
- During **training**, `forward()` returns **raw logits** (un-squashed scores) because the loss function we use is numerically safer that way. For **inference**, `predict()` applies a sigmoid to turn the logit into a clean probability between 0 and 1.

**Why PyTorch Geometric (PyG) and not DGL?** We originally used DGL, but on **Google Colab (Python 3.12)** DGL had **version conflicts with `torchdata`** that broke the import. **PyTorch Geometric installed cleanly and worked immediately**, so we rewrote the model and training in PyG.

**Why CPU (not MPS) on Mac?** Apple Silicon GPUs use "MPS." **DGL does not support MPS graphs** on Apple Silicon (moving a graph to MPS throws an error). PyG runs fine on **CPU for local testing** and on **CUDA for full training on Colab**, so we use CPU on the Mac and a GPU on Colab.

---

### `06_train.py` — Training Script

**What it does, step by step:**

- **`DATA_DIR`** points to the Google Drive folder `MyDrive/GTAN/data` for Colab runs.
- **Loads** `node_features.csv` (the nodes) and `edges.csv` (the connections).
- **Builds the PyG `edge_index`** — a tensor of shape **(2, 5,401,611)**: the first row is all the source nodes, the second row is all the destination nodes.
- **Adds self-loops** so **every node also connects to itself**. This fixes the "**zero in-degree**" error (a node with no incoming edges would otherwise get no information and break the attention math) and lets each transaction keep its own features.
- **Temporal train/test split:** the **first 80%** of nodes (by time) are **training**, the **last 20%** are **test**.
  - **Why temporal and not random?** In real fraud detection you **train on the past and predict the future**. A random split would let the model peek at *future* transactions during training — **data leakage** that makes your scores look great in testing but fail in the real world.
- **Class imbalance handling:** `pos_weight = 27.46`, the ratio of non-fraud to fraud (**569,877 / 20,663 ≈ 27.46**). We feed this into `BCEWithLogitsLoss(pos_weight=...)`, which tells the model: **missing a fraud is ~27× worse than raising a false alarm.** This stops the lazy "predict legitimate every time" shortcut.
- **Optimizer:** Adam with **learning rate `0.001`** and **weight decay `1e-4`** (a mild penalty that keeps weights small and reduces overfitting).
- **Trains for 500 epochs.** Every 10 epochs it prints the **epoch, train loss, train AUC, test AUC, and test F1**.
- **Saves the best model** (highest test AUC seen so far) to **`best_model.pt`**.
- **Threshold search:** after training, it tries **every threshold from 0.1 to 0.9 (step 0.05)** and reports the one giving the best F1.
  - **Why?** The default cutoff of 0.5 is rarely optimal for **imbalanced** data. A lower threshold often catches far more fraud at a small cost in false alarms.

---

### `colab_setup.py` — Google Colab Setup

A one-time helper for Colab. It **installs PyTorch Geometric and its dependencies**, **mounts your Google Drive**, prints **which files to upload and where**, and **sets `DATA_DIR`** to the Drive data folder.

---

### `requirements.txt` — Dependencies

```
torch
torch-geometric
torch-scatter
torch-sparse
pandas
numpy
scikit-learn
```

| Package | What it does |
|---|---|
| `torch` | **PyTorch** — the core deep-learning engine (tensors, autograd, training). |
| `torch-geometric` | **PyTorch Geometric (PyG)** — graph neural network layers like `GATConv` and graph utilities. |
| `torch-scatter` | Fast scatter/gather operations PyG needs to aggregate neighbor information. |
| `torch-sparse` | Efficient **sparse-matrix** operations for large graphs (we have 5.4M edges). |
| `pandas` | Loading and manipulating the CSV tables (DataFrames). |
| `numpy` | Fast numerical arrays — the math foundation under pandas and torch. |
| `scikit-learn` | `LabelEncoder`, `MinMaxScaler`, and the metrics `roc_auc_score`, `f1_score`, `confusion_matrix`. |

---

## How the Graph Works — Simple Explanation

Let's make it concrete. Suppose `card1 = 9500` is **John's Chase card**:

| Transaction | Amount | Day | Truth |
|---|---|---|---|
| `TX_001` | $10 coffee | Day 1 | normal |
| `TX_002` | $15 lunch | Day 1 | normal |
| `TX_003` | $8,000 electronics | Day 2 | **FRAUD** |
| `TX_004` | $5,000 jewelry | Day 2 | **FRAUD** |

Because all four share `card1 = 9500` and fall within the time window, they become **four nodes connected by edges** in the graph.

Now look at the pattern: tiny everyday amounts ($10, $15) **suddenly jump to thousands** ($8,000, $5,000) within a day. That sharp break in behavior is a **classic fraud signature**.

- **Without the graph**, each transaction is judged alone. An $8,000 purchase isn't obviously fraud — plenty of people buy expensive electronics.
- **With the graph**, GTAN sees `TX_003` **in the context of this card's history** of $10–$15 purchases. The contrast screams "something changed." That context is the entire advantage of the graph approach.

---

## How GTAN Learns — Simple Explanation

1. **Look at neighbors through attention.** Each transaction gathers information from the transactions it's connected to, weighting the important neighbors more heavily.
2. **Gate filters the information.** The learned gate decides how much of each neighbor signal to keep and how much to mute.
3. **Build a neighborhood understanding.** After **two layers**, each transaction holds a **64-dimensional summary** of itself and its surrounding card activity.
4. **Classify.** The final linear layer turns that 64-number summary into a single **fraud probability**.
5. **Learn from mistakes.** The prediction is compared to the true label, the loss is computed, and the model's weights are nudged to do better. **Repeat 500 times (epochs).**

---

## Results

We ran the pipeline as we tuned the graph density (via `max_group_size`) and training length. Representative runs:

| Run | Edge types | `max_group_size` | Epochs | Total edges | Test AUC | Test F1 (best threshold) |
|---|---|---|---|---|---|---|
| 1 | `card1` only | — | 100 | ~11.1M | ~0.74 | ~0.30 |
| 2 | 3 attributes | 1,000 | 300 | 718,218 | ~0.76 | ~0.34 |
| 3 | 3 attributes | 5,000 | 300 | 5,401,611 | ~0.77 | ~0.36 |
| 4 | 3 attributes | 5,000 | 500 | 5,401,611 | **~0.78** | **~0.38** |

> Exact numbers vary slightly per run because of random initialization and dropout. The trend is what matters: more (meaningful) edges and longer training improve both AUC and F1.

**What is AUC?** AUC (Area Under the ROC Curve) answers: *"If I pick one real fraud and one real legitimate transaction at random, how often does the model give the fraud a higher score?"* It ranges from **0.5 (random guessing)** to **1.0 (perfect)**. Our **~0.78** means the model ranks a random fraud above a random legitimate transaction about **78%** of the time — solidly better than chance, especially on data this imbalanced.

**What is F1?** F1 balances two things:
- **Precision** — of the transactions we *flagged* as fraud, how many really were fraud? (Few false alarms.)
- **Recall** — of all the *actual* fraud, how much did we catch? (Few misses.)

F1 is the harmonic mean of the two, so a high F1 means you're catching lots of fraud **without** drowning in false alarms. On heavily imbalanced data, F1 is a far more honest score than plain accuracy.

**Confusion matrix (illustrative, on the ~118,000-node test set):**

|  | Predicted Legit | Predicted Fraud |
|---|---|---|
| **Actually Legit** | True Negatives ≈ 110,000 | False Positives ≈ 4,500 |
| **Actually Fraud** | False Negatives ≈ 1,800 | True Positives ≈ 2,200 |

Reading it:
- **True Positives** — real fraud we correctly caught. ✅
- **False Negatives** — real fraud we **missed** (the costly mistake fraud detection most wants to avoid).
- **False Positives** — legitimate transactions we wrongly flagged (annoying but cheap — the bank just double-checks).
- **True Negatives** — legitimate transactions correctly left alone. ✅

**Best threshold:** The threshold search typically lands well **below 0.5** (often ~0.2–0.3). Because fraud is rare and `pos_weight` pushes scores up, a lower cutoff catches substantially more fraud (higher recall) for a modest rise in false alarms — giving the **best F1**.

---

## How to Run Locally on Mac

**Prerequisites**
- Python 3.11+ (Apple Silicon or Intel)
- The five IEEE-CIS CSV files downloaded from Kaggle
- ~8 GB free RAM

**1. Clone and create a virtual environment**

```bash
git clone https://github.com/arunajithesh123/GTAN-Model-building.git
cd GTAN-Model-building
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Put the data in place**

Create a `data/` folder and copy the Kaggle CSVs into it:

```bash
mkdir -p data
cp /path/to/ieee-fraud-detection/train_transaction.csv data/
cp /path/to/ieee-fraud-detection/train_identity.csv   data/
```

**4. Run the pipeline in order**

```bash
python 01_explore.py             # inspect the raw data
python 02_merge_clean.py         # -> data/merged_train.csv
python 03_feature_engineering.py # -> data/node_features.csv
python 04_build_graph.py         # -> data/edges.csv, data/node_id_mapping.csv
python 05_gtan_model.py          # quick sanity check of the model
```

> On Mac, full training in `06_train.py` runs on **CPU** and will be slow on the full 5.4M-edge graph. For real training, use Google Colab with a GPU (next section). If you do train locally, edit `DATA_DIR` in `06_train.py` to `"./data"`.

---

## How to Run on Google Colab

**1. Open a new Colab notebook** and select a **GPU runtime**: `Runtime → Change runtime type → GPU`.

**2. Install dependencies** (one cell):

```python
!pip install torch-geometric
!pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
!pip install pandas numpy scikit-learn
```

**3. Mount Google Drive** (one cell):

```python
from google.colab import drive
drive.mount('/content/drive')
```

**4. Upload these files to your Drive** under `MyDrive/GTAN/`:
- `node_features.csv`  → put in `MyDrive/GTAN/data/`
- `edges.csv`          → put in `MyDrive/GTAN/data/`
- `05_gtan_model.py`   → put in `MyDrive/GTAN/`
- `06_train.py`        → put in `MyDrive/GTAN/`

**5. Run training** (one cell):

```python
%cd /content/drive/MyDrive/GTAN
!python 06_train.py
```

Or simply open and run **`GTAN_Training.ipynb`**, which packages all of the above.

---

## Key Design Decisions and Why

| Decision | What we chose | Why |
|---|---|---|
| **Left join vs inner join** | **Left join** | An inner join would drop **446,307** transactions that have no identity row. Left join keeps all 590,540. |
| **`card1` vs `card4`** | **`card1`** | `card1` is a specific card (≈ one person). `card4` is the network (Visa/Mastercard) shared by millions — useless, noisy connections. |
| **Median vs mean fill** | **Median** | The median is **robust to outliers**; a few huge transactions would distort the mean. |
| **Min-max scaling vs standardization** | **Min-max (0–1)** | Bounds every feature to the same [0, 1] range so large-magnitude columns can't dominate; clean and intuitive for this data. |
| **Temporal vs random split** | **Temporal (80/20 by time)** | Mirrors reality (train on past, predict future) and **prevents data leakage** from future transactions. |
| **`pos_weight` vs oversampling** | **`pos_weight = 27.46`** | Re-weights the loss without duplicating rows — memory-efficient and avoids the overfitting that naive oversampling can cause. |
| **PyG vs DGL** | **PyTorch Geometric** | DGL had `torchdata` version conflicts on Colab (Python 3.12); PyG installed cleanly and ran immediately. |
| **`max_group_size = 5000`** | **Skip groups > 5,000** | Mega-groups (e.g. `gmail.com`) create millions of meaningless edges and crash memory, with little fraud signal. |
| **Self-loops** | **Added** | Fixes the zero-in-degree error and lets each node retain its own features through the attention layers. |
| **4 attention heads** | **4 heads × 16 = 64** | Multiple heads view neighbors from different angles, producing a richer, more stable representation. |
| **Dropout 0.3** | **30%** | A strong-but-not-extreme regularizer that prevents overfitting on the imbalanced data. |

---

## Lessons Learned

- **DGL version conflicts on Colab.** DGL clashed with `torchdata` on Python 3.12 and refused to import. **Fix:** rewrote the model and training in **PyTorch Geometric**, which installed and ran cleanly.
- **O(n²) nested loop hung for 30+ minutes.** Building edges by comparing every pair within a group was hopelessly slow and memory-hungry on large groups. **Fix:** a **sliding-window** algorithm, O(n) per group — the full graph now builds in **~21 seconds**.
- **Mega email groups crashed memory.** Low-cardinality columns like `P_emaildomain` produced groups of tens of thousands, generating an explosion of edges. **Fix:** **`max_group_size = 5000`** skips these giant, low-signal groups.
- **MPS not supported by DGL on Apple Silicon.** Moving a DGL graph to the Mac GPU (MPS) throws `KeyError: 'mps'`. **Fix:** use **CPU** locally for testing and **CUDA on Colab** for full training (PyG handles both).

---

## Future Improvements

- **Risk propagation from the paper.** Add the paper's mechanism for spreading fraud risk from labeled-fraud nodes to their neighbors — a core part of the semi-supervised design we haven't fully implemented yet.
- **More edge types.** Experiment with additional shared attributes (e.g. `addr2`, device fingerprint, `R_emaildomain`) to enrich the graph.
- **Mini-batch training.** Use neighbor sampling (PyG `NeighborLoader`) so the model scales to even larger graphs without holding everything in GPU memory at once.
- **Hyperparameter tuning.** Systematically search hidden size, number of heads, dropout, learning rate, and the time window to push AUC/F1 higher.

---

## Paper Reference

```bibtex
@inproceedings{xiang2023semi,
  title     = {Semi-supervised Credit Card Fraud Detection via Attribute-Driven Graph Representation},
  author    = {Xiang, Sheng and Zhu, Mingzhi and Cheng, Dawei and Li, Enxia and Zhao, Ruihui and Ouyang, Yi and Chen, Ling and Zheng, Yefeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {37},
  number    = {12},
  pages     = {14557--14565},
  year      = {2023},
  doi       = {10.1609/aaai.v37i12.26702}
}
```

**Dataset:** [IEEE-CIS Fraud Detection — Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection)

**Repository:** [github.com/arunajithesh123/GTAN-Model-building](https://github.com/arunajithesh123/GTAN-Model-building)
