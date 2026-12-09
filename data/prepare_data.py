# %%
import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

# %%
import numpy as np

from tokenizer.tokenizer import Tokenizer

# %%
BASE_DIR = os.path.dirname(os.getcwd() + "/data")
CORPUS_FILE = os.path.join(BASE_DIR, "corpus.txt")
TRAIN_FILE = os.path.join(BASE_DIR, "train.npy")
VAL_FILE = os.path.join(BASE_DIR, "val.npy")

VAL_FRACTION = 0.1 # 10% of the data will be used for validation

# %%
def main():
    with open(CORPUS_FILE, encoding="utf-8") as f:
        # read text from the file
        text = f.read()

        # load tokenizer and encode the whole text into a list of integer IDs
        tok = Tokenizer.from_file()
        ids = tok.encode(text)
        vocab_size = len(tok.token_to_id)

        # convert to np array of unsigned 16-bit ints
        data = np.array(ids, dtype=np.uint16)

        # split into train and validation sets
        split = int(len(data) * (1 - VAL_FRACTION))
        train, val = data[:split], data[split:]

        # save the arrays to disk
        np.save(TRAIN_FILE, train)
        np.save(VAL_FILE, val)

# %%
main()

# %%



