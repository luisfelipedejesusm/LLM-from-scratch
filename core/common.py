# %%
import numpy as np
import os

from tokenizer.tokenizer import Tokenizer

# %%
ROOT_DIR = os.getcwd()
DATA_DIR = os.path.join(ROOT_DIR, "data")

# %%
ROOT_DIR

# %%
DATASET = os.environ.get("DATASET", "roman")

_DATASETS = {
    "roman": dict(merges = "merges.json", train = "train.npy", val = "val.npy", sufix = "", prompt = "The Roman"),
    "bible": dict(merges = "bible_merges.json", train = "bible_train.npy", val = "bible_val.npy", 
        sufix = "_bible", prompt = "In the beginning"),
}

if DATASET not in _DATASETS:
    raise ValueError(f"Invalid dataset: {DATASET}. Valid datasets are: {list(_DATASETS.keys())}")

_cfg = _DATASETS[DATASET]
SUFFIX = _cfg["sufix"]
PROMPT = _cfg["prompt"]

tok = Tokenizer.from_file(os.path.join(ROOT_DIR, "tokenizer", _cfg["merges"]))
VOCAB_SIZE = len(tok.token_to_id)

# %%
# uint16 is good for storage, but for indexing and math we want normal int type
train_data = np.load(os.path.join(DATA_DIR, _cfg["train"])).astype(np.int64)
val_data = np.load(os.path.join(DATA_DIR, _cfg["val"])).astype(np.int64)

# %%
def get_batch(split, batch_size, block_size, rng):
    """
    return (x, y) for of shape (batch_size, block_size)
    x = input tokens
    y = the token that comes right after each one
    """
    data = train_data if split == 'train' else val_data
    starts = rng.integers(0, len(data) - block_size, size=batch_size)
    x = np.stack([data[start:start+block_size] for start in starts])
    y = np.stack([data[start+1:start+block_size+1] for start in starts])
    return x, y

# %%
def softmax(logits):
    """
    Rawscores -> probabilities along the last axis. Rows sum to 1
    """
    z = logits - logits.max(axis=-1, keepdims=True) # for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

# %%
def cross_entropy(logits, targets):
    """
    logits are shape (B, T, V), where 
      B = batch size
      T = sequence length 
      V = vocab size
    targets are shape (B, T) with the index of the correct token
    returns the average cross entropy loss over the batch (mean of -log(probability of correct token))
    """
    B, T, V = logits.shape
    z = logits - logits.max(axis=-1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]
    return -log_probs[b_idx, t_idx, targets].mean()

# %%
def eval_loss(forward, data, block_size, batch_size=64):
    """
    Average cross-entropy of 'forward' over every token -> next token pair in data
    witn no random sampling, so result is exact and repeatable.

    The data is cut into consecutive windows og [block_size] tokens. Every prediction belongs to exactly one window. 
    A model with context sees at most block_size - 1 previous tokens, as it would in training.
    A trailing window shorter than block_size is evaluated too, so nothing is dropped.
    """

    xs, ys = data[:-1], data[1:]
    n = len(xs)
    n_full = n // block_size
    total = 0.0

    # full windows in groups of batch_size
    if n_full:
        X = xs[:n_full * block_size].reshape(n_full, block_size)
        Y = ys[:n_full * block_size].reshape(n_full, block_size)
        for s in range(0, n_full, batch_size):
            xb, yb = X[s:s+batch_size], Y[s:s+batch_size]
            total += cross_entropy(forward(xb), yb) * xb.size #mean * count = sum

    # shorter leftover window
    rest = n - n_full * block_size
    if rest:
        xb = xs[n_full * block_size:][None, :]
        yb = ys[n_full * block_size:][None, :]
        total += cross_entropy(forward(xb), yb) * rest
    
    return total / n


# %%
def counted_table(data, alpha):
    """
    Bigram "model" built by counting, no training.
    Retured as logits log(counts + alpha), so softmax gives
        P(b | a) = (count(a, b) + alpha) / (count(a) + alpha * V)
    alpha > 0 is smoothing so unseen pairs get a small nonzero probability.
    """
    counts = np.zeros((VOCAB_SIZE, VOCAB_SIZE), dtype=np.float64)
    np.add.at(counts, (data[:-1], data[1:]), 1)
    return np.log(counts + alpha)

# %%
def sample_next(logits, gen_rng, temperature=1.0):
    """
    Choose ONE next token from a VOCAB_SIZE vector of scores.
        temperature == 0: greedy, take the highest score
        otherwise: divide by temperature, softmax, draw randomly.
    """
    logits = logits.astype(np.float64)
    if temperature == 0:
        return int(np.argmax(logits))
    probs = softmax(logits / temperature)
    probs /= probs.sum() # renormalize to avoid numerical issues
    return int(gen_rng.choice(VOCAB_SIZE, p=probs))

# %%
def generate(forward, prompt, n_new, block_size, temperature=1.0, seed=None):
    """
    Build text one token at a time.

    Each step feeds the last block_size tokens to the model and samples from the scores at the final position.
    A bigram model only uses the last token, but a model with context will use the whole window,
    so this loop stays the same for every later model.
    """
    if not prompt:
        raise ValueError("Prompt cannot be empty")
    gen_rng = np.random.default_rng(seed)
    ids = tok.encode(prompt)
    for _ in range(n_new):
        window = np.array(ids[-block_size:], dtype=np.int64)[None, :] # shape (1, T)
        logits = forward(window)[0, -1] # shape (V,)
        ids.append(sample_next(logits, gen_rng, temperature))
    return tok.decode(ids) 

# %%
def clean(s):
    """
    Remove non-printable characters and extra whitespace from a string.
    """
    return ''.join(c if c.isprintable() and c.isascii() else "?" for c in s)


