# %%
import sys, os

import numpy as np

# %%
from core.common import VOCAB_SIZE, SUFFIX, get_batch, softmax, cross_entropy

# %%
# Settings
BATCH_SIZE = 4
BLOCK_SIZE = 8
SEED = 42
BASE_DIR = os.getcwd()

# %%
def init_weights(seed=SEED):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((VOCAB_SIZE, VOCAB_SIZE)) * 0.01).astype(np.float32)

# %%
W = init_weights()

# %%
def forward(x):
    # X shape is (B, T)
    # W[x] gives (B, T, VOCAB_SIZE). Is like W[B][T]
    return W[x];

# %%
def loss_grad_logits(logits, targets):
    # dlogits = (probs - onehot(targets)) / (B*T)
    B, T, V = logits.shape
    dlogits = softmax(logits)
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]
    dlogits[b_idx, t_idx, targets] -= 1
    dlogits /= (B * T)
    return dlogits

# %%
def loss_grad_W(x, dlogits):
    # Each position's gradient goes back to row x[b, t] of W.
    # A token that appears several times get several gradients.
    # For that we use np.add.at
    dW = np.zeros_like(W)
    np.add.at(dW, x, dlogits)
    return dW

# %%
def sgd_step(dW, lr):
    # W = W - lr * dW
    W[...] -= lr * dW

# %%
# Training
def train(steps, lr, log_every=200, seed=SEED):
    rng = np.random.default_rng(seed)
    block_losses = []
    running = 0.0
    for step in range(1, steps + 1):
        x, y = get_batch("train", BATCH_SIZE, BLOCK_SIZE, rng)
        logits = forward(x)
        running += cross_entropy(logits, y)
        dlogits = loss_grad_logits(logits, y)
        dW = loss_grad_W(x, dlogits)
        sgd_step(dW, lr)

        if step % log_every == 0:
            block_losses.append(running / log_every)
            running = 0.0
    return block_losses

# %%
# Save / Load Utils
WEIGHTS_FILE = os.path.join(BASE_DIR, "models", "bigram", f"bigram_W{SUFFIX}.npy")

def save_weights():
    np.save(WEIGHTS_FILE, W)

def load_weights():
    W[...] - np.load(WEIGHTS_FILE)


