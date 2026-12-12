# %%
import json, os, time, numpy as np

from models.factored_bigram import factored_bigram
from core.common import VOCAB_SIZE, SUFFIX, PROMPT, train_data, val_data, eval_loss, generate, clean

# %%
STEPS = 20000
LOG_EVERY = 2000
LR = 1.0
N_NEW = 40
BASE_DIR = os.getcwd()
STATS_FILE = os.path.join(BASE_DIR, "stats", f"factored_bigram_stats{SUFFIX}.json")
BIGRAM_STATS = os.path.join(BASE_DIR, "stats", f"bigram_stats{SUFFIX}.json")

EVAL_BLOCK = 8 # same as bigram

# %%
def ev(forward, data):
    return float(eval_loss(forward, data, EVAL_BLOCK))

# %%
t0 = time.time()
factored_bigram.init_weights()

# reference points
uniform = float(np.log(VOCAB_SIZE))
untrained = {"train": ev(factored_bigram.forward, train_data), "val": ev(factored_bigram.forward, val_data)}

# train
block_losses = factored_bigram.train(STEPS, LR, LOG_EVERY)
factored_bigram.save_weights()
trained = {"train": ev(factored_bigram.forward, train_data), "val": ev(factored_bigram.forward, val_data)}

# %%
# Samples (Fixed prompt and seed for comparison)

samples = {}
for temp in [1, .5, 0]:
    samples[f"temperature_{temp}"] = clean(
        generate(factored_bigram.forward, PROMPT, N_NEW, factored_bigram.BLOCK_SIZE, temperature=temp, seed=0)
    )

# %%
def with_ppl(d):
    return {**d, "val_perplexity": float(np.exp(d["val"]))}

# %%
stats = {
    "model": "factored bigram",
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "seconds": round(time.time() - t0, 1),
    "setup": {
        "vocab_size": VOCAB_SIZE,
        "embedding_dim": factored_bigram.D,
        "parameters": int(factored_bigram.n_params()),
        "train_tokens": int(len(train_data)),
        "val_tokens": int(len(val_data)),
        "context_used": 1,
        "batch_size": factored_bigram.BATCH_SIZE,
        "block_size": factored_bigram.BLOCK_SIZE,
        "steps": STEPS,
        "lr": LR,
        "seed": factored_bigram.SEED,
        "eval_block": EVAL_BLOCK
    },
    "loss_nats_per_token": {
        "uniform_guess_ln_V": uniform,
        "untrained": with_ppl(untrained),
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
stats

# %%
with open(STATS_FILE, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

# %%



