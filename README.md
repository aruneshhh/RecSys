This script is a nice, self-contained two-tower recommender system pipeline. Below is a README-style explanation that walks through what it does and how the pieces fit together.

***

### Recommender System with Two-Tower Model on Amazon All_Beauty

This project trains and evaluates a two-tower recommendation model on the **Amazon Reviews 2023 – All_Beauty** subset. It uses implicit feedback (binary like/dislike derived from ratings), negative sampling, and optionally item text features from product metadata.

The code:

- Splits raw JSONL reviews into train/validation/test per user  
- Builds user/item ID mappings and sparsity statistics  
- Constructs a PyTorch dataset with negative sampling  
- Defines ID-only and text-enhanced two-tower models  
- Optionally builds **TF‑IDF + SVD** item text embeddings from metadata  
- Trains with binary cross-entropy over positive and sampled negatives  
- Evaluates with **Recall@K, NDCG@K, HitRate@K**, including:
  - A global popularity baseline  
  - Bucketed evaluation by user cold/medium/hot segments  

***

### Data and File Structure

The script expects:

- Raw review data (JSONL):
  - `RAW_PATH = ".../All_Beauty.jsonl"`
- Metadata (JSONL) for item text:
  - `META_PATH = ".../meta_All_Beauty.jsonl"`

It will produce:

- Train/validation/test CSVs:
  - `train.csv`, `val.csv`, `test.csv`
- ID mapping pickles:
  - `user2id.pkl`, `item2id.pkl`
- Item text features:
  - `item_text_features.npy`
- Best model checkpoint:
  - `best_model.pt`

***

### Requirements

Python packages used:

- `pandas`, `numpy`
- `torch`, `torchvision` (implicitly only `torch` here)
- `tqdm`
- `scikit-learn` (for TF-IDF + SVD)
- `pickle`, `math`, `collections`, etc. (standard library)

Install essentials:

```bash
pip install pandas numpy torch tqdm scikit-learn
```

***

### High-Level Pipeline

1. **Load or build train/val/test splits** from raw JSONL (per-user chronological split).
2. **Convert ratings to implicit labels**: rating ≥ 4 → positive (label = 1).
3. **Filter to users with at least `MIN_USER_INTERACTIONS`** positive interactions.
4. **Restrict val/test to seen users and items from train**.
5. **Build user and item ID maps** (`user2id`, `item2id`) from train only.
6. **Compute sparsity stats and user/item buckets** (cold/medium/hot, head/mid/tail).
7. **Create a PyTorch Dataset** with *only positives* and sampled negatives.
8. **Optionally compute item text embeddings** from metadata using TF‑IDF + SVD.
9. **Define a two-tower model**:
   - User tower: user ID embedding
   - Item tower: item ID embedding (+ optional text projection)
10. **Train** with binary cross-entropy on positive and negative pairs.
11. **Evaluate** on validation:
    - Full ranking over all items
    - Metrics: Recall@10, NDCG@10, HitRate@10
12. **Track best epoch by validation Recall@10**, save `best_model.pt`.
13. **Evaluate best model on test** overall and by user buckets.
14. **Compare to popularity baseline** (global most-popular items ranking).

***

### Configuration Parameters

At the top of the script:

- Paths:
  - `TRAIN_PATH`, `VAL_PATH`, `TEST_PATH` – CSV paths
  - `RAW_PATH`, `META_PATH` – raw review and metadata JSONL paths
- Model and training:
  - `EMBED_DIM = 64` – final user/item embedding dimension
  - `BATCH_SIZE = 256`
  - `NUM_EPOCHS = 22`
  - `NUM_NEGATIVES = 3` – negatives per positive
  - `LR = 1e-3`
  - `WEIGHT_DECAY = 1e-5`
- Device:
  - `DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- Text features:
  - `USE_ITEM_TEXT = True` – toggle text-enhanced item tower
  - `ITEM_TEXT_DIM = 128` – dimension of SVD-reduced TF-IDF vectors
- User filtering:
  - `MIN_USER_INTERACTIONS = 5` – minimum unique items per user in train

***

### Data Preparation and Splitting

#### Loading Raw Data and Creating Splits

If `train.csv`, `val.csv`, and `test.csv` do not exist, the script:

1. Loads the raw JSONL:
   ```python
   raw_df = pd.read_json(RAW_PATH, lines=True)
   df = raw_df[["user_id", "parent_asin", "rating", "timestamp"]].dropna()
   ```
2. Sorts interactions by user and timestamp to respect time:
   ```python
   df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
   ```
3. For each user, splits chronologically into **train/val/test**:
   - Default fraction: 80% train, 10% val, 10% test
   - Ensures at least:
     - 1 train interaction
     - 1 validation
     - 1 test (if the user has enough data)
   - Very short histories (`n < 3`) go fully to train.

Splits are stored in a `split` column, which is then used to create `train_df`, `val_df`, `test_df`, saved as CSV.

If CSVs already exist, splitting is skipped, and they are loaded directly.

***

### Implicit Feedback Labels

The script treats this as **implicit feedback**:

```python
train_df["label"] = (train_df["rating"] >= 4).astype(int)
```

- Ratings ≥ 4 → positive (`label = 1`)
- Ratings < 4 → negative (`label = 0`)

Same is done for val and test.

***

### Filtering Sparse Users and Aligning Splits

To avoid extremely sparse users:

1. Compute per-user unique item count in train:
   ```python
   user_inter_counts = train_df.groupby("user_id")["parent_asin"].nunique()
   ```
2. Keep only users with at least `MIN_USER_INTERACTIONS` interactions:
   ```python
   keep_users = set(user_inter_counts[user_inter_counts >= MIN_USER_INTERACTIONS].index)
   ```

All splits (train/val/test) are **filtered** to these `keep_users`. Then, `val_df` and `test_df` are further filtered to:

- Users in `train_users`
- Items in `train_items`

This ensures that validation and test only contain users and items **seen in train**, simplifying modeling and evaluation.

***

### User/Item ID Mappings

User and item indices are built from **train only**:

```python
unique_train_users = train_df["user_id"].unique()
unique_train_items = train_df["parent_asin"].unique()

user2id = {u: i for i, u in enumerate(unique_train_users)}
item2id = {it: i for i, it in enumerate(unique_train_items)}
```

Then:

- `num_users = len(user2id)`
- `num_items = len(item2id)`

Mappings are saved as pickles (`user2id.pkl`, `item2id.pkl`). Inverse maps `id2user`, `id2item` are created for evaluation and bucketing.

***

### Sparsity Statistics and Buckets

The script computes:

- User interaction counts:
  ```python
  user_inter_count = train_df.groupby("user_id")["parent_asin"].nunique()
  ```
- Item interaction counts:
  ```python
  item_inter_count = train_df.groupby("parent_asin")["user_id"].nunique()
  ```

Then defines:

- **User buckets**:
  - `cold`: ≤ 2 interactions
  - `medium`: 3–10 interactions
  - `hot`: > 10 interactions
- **Item buckets**:
  - `tail`: ≤ 2 users
  - `mid`: 3–20 users
  - `head`: > 20 users

These buckets are later used to break down performance by user segment.

***

### Dataset and Negative Sampling

`RecSysDataset` is a custom PyTorch `Dataset` for training:

Key points:

- Uses **only positive interactions** (`label == 1`) from the given dataframe.
- For each positive (user, item), it samples `num_negatives` random **negative items**.

Implementation sketch:

```python
class RecSysDataset(Dataset):
    def __init__(self, df, user2id, item2id, num_negatives=3):
        self.df = df[df["label"] == 1].reset_index(drop=True)
        self.user2id = user2id
        self.item2id = item2id
        self.num_negatives = num_negatives
        self.all_items = list(item2id.values())

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        u = self.user2id[row["user_id"]]
        i_pos = self.item2id[row["parent_asin"]]

        neg_items = []
        while len(neg_items) < self.num_negatives:
            j = random.choice(self.all_items)
            if j != i_pos:
                neg_items.append(j)

        return {
            "user": torch.tensor(u),
            "pos_item": torch.tensor(i_pos),
            "neg_items": torch.tensor(neg_items),
        }
```

The `DataLoader` then batches these for training.

***

### Models: Two-Tower Architectures

The model predicts a user–item relevance score via a **dot product** of user and item embeddings, followed by a sigmoid to map to $$[0,1]$$.

#### 1. `TwoTowerIDOnly`

- User tower: `nn.Embedding(num_users, emb_dim)`
- Item tower: `nn.Embedding(num_items, emb_dim)`
- Forward pass:
  1. Look up embeddings for user IDs and item IDs.
  2. Elementwise multiply and sum over embedding dimension.
  3. Apply `torch.sigmoid` to get a probability-like score.

Used when `USE_ITEM_TEXT = False`.

#### 2. `TwoTowerWithItemText`

Enhances the item tower with text features:

- User tower: `nn.Embedding(num_users, out_dim)` (final dimension)
- Item tower:
  - `item_id_emb`: `nn.Embedding(num_items, item_id_emb_dim)`
  - `item_text_proj`: `nn.Linear(item_text_dim, out_dim - item_id_emb_dim)`
  - Concatenate projected text and ID embedding:
    - $$[item\_id\_emb, projected\_text]$$ → dimension `out_dim`

If text features are missing, it uses zeros for `text_vec`.

This is used when `USE_ITEM_TEXT = True`.

***

### Building Item Text Features from Metadata

The function `build_item_text_features_from_meta`:

1. Loads `meta_All_Beauty.jsonl` into `meta_df`.
2. Constructs a combined text field `text_all` from available columns:
   - `title`, `features`, `description`, `categories`, `details`, `store`
3. Ensures `parent_asin` exists for joining with `item2id`.
4. Builds a **TF‑IDF** representation of `text_all`:
   ```python
   vectorizer = TfidfVectorizer(
       max_features=50000,
       ngram_range=(1, 2),
       stop_words="english"
   )
   tfidf = vectorizer.fit_transform(corpus)
   ```
5. Applies **Truncated SVD** to reduce dimension to `text_dim`:
   ```python
   svd = TruncatedSVD(n_components=text_dim, random_state=42)
   item_vecs = svd.fit_transform(tfidf)
   ```
6. Allocates an array `item_features` of shape `(num_items, text_dim)`.
7. Fills each row according to `item2id` using `parent_asin` → row index mapping.
8. Saves to `item_text_features.npy`.

In the main script, if `USE_ITEM_TEXT` is `True`, it:

- Loads existing `item_text_features.npy` if shape matches `(num_items, ITEM_TEXT_DIM)`; otherwise rebuilds.
- Converts it to a `torch.tensor` on the chosen `DEVICE`.

***

### Training Setup

- Dataset: `RecSysDataset(train_df, user2id, item2id, num_negatives=NUM_NEGATIVES)`
- DataLoader: batches with `BATCH_SIZE`, shuffle enabled.
- Model: `TwoTowerWithItemText` if `USE_ITEM_TEXT` else `TwoTowerIDOnly`.
- Optimizer: `Adam` with given `LR` and `WEIGHT_DECAY`.
- Loss function: `nn.BCELoss` (binary cross-entropy).

***

### Training Loop with Negative Sampling

`train_one_epoch`:

For each batch:

1. Move `user`, `pos_item`, `neg_items` to `device`.
2. Prepare text features:
   - `pos_text = item_text_tensor[pos_item]` if available.
   - Flatten negatives `(B, K)` → `neg_flat` `(B*K,)` and select `neg_text`.
3. **Positive scores**:
   - `pos_scores = model(user, pos_item, pos_text)`
   - Labels are ones: `pos_labels = torch.ones_like(pos_scores)`
   - `pos_loss = BCE(pos_scores, pos_labels)`
4. **Negative scores**:
   - Expand user indices to match each negative item:
     ```python
     user_rep = user.unsqueeze(1).expand(-1, K).reshape(-1)
     ```
   - `neg_scores = model(user_rep, neg_flat, neg_text)`
   - Labels are zeros: `neg_labels = torch.zeros_like(neg_scores)`
   - `neg_loss = BCE(neg_scores, neg_labels)`
5. Combine:
   - `loss = (pos_loss + neg_loss) / 2.0`
   - Backprop, gradient clipping (`max_norm=5.0`), optimizer step.

Returns averaged `train_loss`, `pos_loss`, `neg_loss` over all batches.

***

### Ranking Evaluation

#### Helper mappings

`build_user_item_mappings(df, user2id, item2id)`:

- For each positive interaction in `df`:
  - Map `user_id` to `u_idx`, `parent_asin` to `i_idx`.
  - Build `user_items[u_idx] = set(i_idx)` of positive items per user.

#### Metrics

Defined as:

- `Recall@K`: fraction of the user’s true items present in top‑K.
- `HitRate@K`: 1 if at least one true item is in top‑K, else 0.
- `NDCG@K`: normalized discounted cumulative gain:
  - Rewards correct items at higher ranks with `1/log2(rank+1)`.

#### `evaluate_ranking`

For each user in test:

1. Precompute all item embeddings once:
   ```python
   all_item_ids = torch.arange(len(item2id), device=device)
   all_item_text = ...
   all_item_embs = model.get_item_embedding(all_item_ids, all_item_text)
   ```
2. For user $$u$$:
   - Get user embedding `u_emb`.
   - Compute scores against all items: `(u_emb @ all_item_embs.T)`.
   - Extract top‑K item indices: `topk_items`.
3. Compute Recall@K, NDCG@K, HitRate@K for that user.
4. Average metrics across users.

#### `evaluate_by_user_bucket`

Same as `evaluate_ranking`, but:

- Maps `u_idx` → original `user_id` via `id2user`.
- Assigns each user to `cold`, `medium`, or `hot` via `user_bucket`.
- Accumulates metrics per bucket and returns bucket-wise averages.

***

### Popularity Baseline

A simple **global popularity** recommender:

1. `build_popularity_ranking(train_df)`:
   - Count how many times each item appears as positive in train.
   - Sort items by this count (descending).
2. `evaluate_popularity_baseline(train_df, test_df, k=10)`:
   - For each test user, use the same `global_pop_rank` list as the ranking.
   - Compute Recall@K, NDCG@K, HitRate@K.

This serves as a baseline to compare the learned model against.

***

### Main Training and Model Selection Loop

1. **Evaluate popularity baseline on validation**:
   ```python
   pop_rec, pop_ndcg, pop_hr = evaluate_popularity_baseline(train_df, val_df, k=10)
   ```
2. Initialize `best_val_recall = -1.0`, `best_epoch = -1`.
3. For each epoch:
   - Train one epoch: `train_one_epoch(...)`.
   - Evaluate on validation:
     ```python
     rec, ndcg, hr = evaluate_ranking(model, val_df, user2id, item2id, k=10, ...)
     ```
   - If `rec > best_val_recall`, save:
     - `best_model_path = "best_model.pt"`
     - Update `best_val_recall` and `best_epoch`.

4. After training:
   - Reconstruct a fresh model of the same type.
   - Load `best_model.pt` into it.

***

### Final Test Evaluation

Using the best model:

1. Evaluate full test set:
   ```python
   rec_test, ndcg_test, hr_test = evaluate_ranking(...)
   print("[Best Model] Test@10 | Recall: ...")
   ```
2. Evaluate by user bucket:
   ```python
   bucket_res = evaluate_by_user_bucket(...)
   print("User-bucket test metrics (cold/medium/hot):", bucket_res)
   ```

This gives overall test performance and how well the model serves cold vs medium vs heavy users.

***

### How to Run

1. Set correct paths for:
   - `RAW_PATH` (All_Beauty reviews JSONL)
   - `META_PATH` (All_Beauty metadata JSONL)
2. Adjust configuration if desired (e.g., `MIN_USER_INTERACTIONS`, `USE_ITEM_TEXT`, `NUM_EPOCHS`).
3. Run the script:
   ```bash
   python train_recsys.py
   ```
4. On first run, it will:
   - Build `train.csv`, `val.csv`, `test.csv`
   - Build `item_text_features.npy` (if `USE_ITEM_TEXT = True`)
   - Train the model, print validation metrics, save `best_model.pt`
   - Print final test and bucket metrics

***

Is there a specific part you want to expand into more mathematical detail (e.g., the loss with negative sampling, the metric definitions, or the TF‑IDF + SVD pipeline)?

Sources
