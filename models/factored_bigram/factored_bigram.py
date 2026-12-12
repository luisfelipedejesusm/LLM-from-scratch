# %%
import os
import numpy as np

from core.common import VOCAB_SIZE, SUFFIX, get_batch, softmax, cross_entropy
from core.layers import Embedding, Linear

# %%
# Settings
BATCH_SIZE = 4
BLOCK_SIZE = 8
D = 64 # embedding size
SEED = 42
BASE_DIR = os.getcwd()

# %%
# Model

emb = Embedding(VOCAB_SIZE, D, seed=SEED)
lin = Linear(D, VOCAB_SIZE, seed=SEED + 1)

def init_weights(seed=SEED):
    global emb, lin
    emb = Embedding(VOCAB_SIZE, D, seed=SEED)
    lin = Linear(D, VOCAB_SIZE, seed=SEED + 1)

def n_params():
    return emb.table.size + lin.W.size + lin.b.size

def forward(x):
    # X: (B, T) -> (B, T, D) -> logits (B, T, VOCAB_SIZE)
    X = emb.forward(x)      # (B, T, D)
    return lin.forward(X)   # (B, T, V)

# %%
# Gradients

def loss_grad_logits(logits, targets):
    B, T, V = logits.shape
    dlogits = softmax(logits)
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]
    dlogits[b_idx, t_idx, targets] -= 1.0
    dlogits /= (B * T)
    return dlogits

def backward(dlogits):
    dX = lin.backward(dlogits)
    emb.backward(dX)

def sgd_step(lr):
    emb.table -= lr * emb.dtable
    lin.W -= lr * lin.dW
    lin.b -= lr * lin.db

# %%
# Train

def train(steps, lr, log_every=200, seed=SEED):
    rng = np.random.default_rng(seed)
    block_losses = []
    running = 0.0

    for step in range(1, steps + 1):
        x, y = get_batch("train", BATCH_SIZE, BLOCK_SIZE, rng)
        logits = forward(x)
        running += cross_entropy(logits, y)
        backward(loss_grad_logits(logits, y))
        sgd_step(lr)
        if step % log_every == 0:
            block_losses.append(running / log_every)
            running = 0.0
    
    return block_losses

# %%
# Save / Load

WEIGHTS_FILE = os.path.join(BASE_DIR, "models", "factored_bigram", f"factored_bigram_weights{SUFFIX}.npz")

def save_weights():
    np.savez(WEIGHTS_FILE, table=emb.table, W=lin.W, b=lin.b)

def load_weights():
    w = np.load(WEIGHTS_FILE)
    emb.table, lin.W, lin.b = w["table"], w["W"], w["b"]


