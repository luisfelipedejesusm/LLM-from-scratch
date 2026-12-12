# %%
import json, os, time, numpy as np

from models.bigram import bigram
from core.common import VOCAB_SIZE, SUFFIX, PROMPT, train_data, val_data, eval_loss, counted_table, generate, clean

# %%
STEPS = 20000
LOG_EVERY = 2000
LR = 10
N_NEW = 40
BASE_DIR = os.getcwd()
STATS_FILE = os.path.join(BASE_DIR, "stats", f"bigram_stats{SUFFIX}.json")

# %%
EVAL_BLOCK = bigram.BLOCK_SIZE # Same for every model so we can compare

# %%
def ev(forward, data):
    return float(eval_loss(forward, data, EVAL_BLOCK))

# %%
# should add to main method eventually

t0 = time.time()
W_init = bigram.W.copy()

# reference points
uniform = float(np.log(VOCAB_SIZE))
untrained = {"train": ev(bigram.forward, train_data), "val": ev(bigram.forward, val_data)}

counted = {}
for alpha in [1e-9, 0.01, 0.1, 1]:
    T_ = counted_table(train_data, alpha)
    fwd = lambda x, T_ = T_: T_[x]
    counted[str(alpha)] = {"train": ev(fwd, train_data), "val": ev(fwd, val_data)}
best_alpha = min(counted, key=lambda a: counted[a]["val"])

# %%
# train

bigram.W[...] = W_init
block_losses = bigram.train(STEPS, LR, LOG_EVERY)
bigram.save_weights()
trained = {"train": ev(bigram.forward, train_data), "val": ev(bigram.forward, val_data)}

# %%
# Samples (Fixed prompt and seed for comparison)

samples = {}
for temp in [1, .5, 0]:
    samples[f"temperature_{temp}"] = clean(
        generate(bigram.forward, PROMPT, N_NEW, bigram.BLOCK_SIZE, temperature=temp, seed=0)
    )

# %%
def with_ppl(d):
    return {**d, "val_perplexity": float(np.exp(d["val"]))}

# %%
stats = {
    "model": "bigram",
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "seconds": round(time.time() - t0, 1),
    "setup": {
        "vocab_size": VOCAB_SIZE,
        "parameters": int(bigram.W.size),
        "train_tokens": int(len(train_data)),
        "val_tokens": int(len(val_data)),
        "context_used": 1,
        "batch_size": bigram.BATCH_SIZE,
        "block_size": bigram.BLOCK_SIZE,
        "steps": STEPS,
        "lr": LR,
        "seed": bigram.SEED,
        "eval_block": EVAL_BLOCK
    },
    "loss_nats_per_token": {
        "uniform_guess_ln_V": uniform,
        "untrained": with_ppl(untrained),
        "counted_table_by_alpha": counted,
        "coutned_table_best_alpha": best_alpha,
        "trained_sgd": with_ppl(trained)
    },
    "training_curve_avg_loss_per_block": {
        "every_step": LOG_EVERY,
        "losses": [float(l) for l in block_losses]
    },
    "samples": {
        "prompt": PROMPT,
        "n_new_tokens": N_NEW,
        "seed": 0,
        "text": samples
    }
}

# %%
stats

# %%
with open(STATS_FILE, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)


