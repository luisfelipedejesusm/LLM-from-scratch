# %% [markdown]
# BPE Tokenizer using bytes

# %%
# imports
import os
import json
from collections import Counter
import urllib.parse
import urllib.request

# %%
# constants

END = "</w>"
BASE_DIR = os.getcwd()
MERGE_FILE = os.path.join(BASE_DIR, "tokenizer", "merges.json")
CORPUS_FILE = os.path.join(BASE_DIR, "data", "corpus.txt")

# %%
class Tokenizer:
  def __init__(self, merges):
    self.merges = merges
    self.merge_ranks = {pair: i for i, pair in enumerate(merges)}

    # IDs 0..255 = raw bytes
    # 256 = END
    # 257+ = merged tokens in learned order
    vocab = [bytes([b]).decode("latin-1") for b in range(256)]
    vocab.append(END)
    for pair in merges:
      vocab.append(pair[0] + pair[1])

    self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
    self.id_to_token = {i: tok for i, tok in enumerate(vocab)}

  @classmethod
  def from_file(cls, path=MERGE_FILE):
    return cls(load_merges(path))

  def _apply_merges(self, word):
    while True:
      pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
      candidates = [p for p in pairs if p in self.merge_ranks]
      if not candidates:
        break

      best = min(candidates, key=lambda p: self.merge_ranks[p])
      word = merge_pair(word, best)

    return word

  def encode(self, text):
    ids = []
    for raw in text.split():
      word = word_to_tokens(raw)
      tokens = self._apply_merges(word)
      ids.extend(self.token_to_id[tok] for tok in tokens)

    return ids

  def decode(self, ids):
    return tokens_to_text(self.id_to_token[i] for i in ids)

# %%
def get_tokenizer(corpus, num_merges, path=MERGE_FILE):
  if os.path.exists(path):
    return Tokenizer.from_file(path)

  merges = train_bpe(corpus, num_merges)
  save_merges(merges, path)
  return Tokenizer(merges)


def word_to_tokens(raw):
  return tuple(bytes([b]).decode("latin-1") for b in raw.encode("utf-8")) + (END,)

def tokens_to_text(tokens):
  s = "".join(tokens).replace(END, " ")
  return s.encode("latin-1").decode("utf-8", errors="replace").strip()

def merge_pair(word, pair):
  merged = pair[0] + pair[1]
  out = []
  i = 0
  while i < len(word):
    if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
      out.append(merged)
      i += 2
    else:
      out.append(word[i])
      i += 1

  return tuple(out)

def get_pair_counts(word_freqs):
  pairs = Counter()
  for word, freq in word_freqs.items():
    for i in range(len(word) - 1):
      pairs[(word[i], word[i + 1])] += freq

  return pairs

def train_bpe(text, num_merges):
  word_freqs = Counter(word_to_tokens(w) for w in text.split())
  merges = []

  for step in range(num_merges):
    pair_counts = get_pair_counts(word_freqs)
    if not pair_counts:
      break

    best = max(pair_counts, key=pair_counts.get)
    word_freqs = Counter({merge_pair(w, best): f for w, f in word_freqs.items()})
    merges.append(best)

  return merges

def load_merges(path=MERGE_FILE):
  with open(path, encoding="utf-8") as f:
    return [tuple(p) for p in json.load(f)]

def save_merges(merges, path=MERGE_FILE):
  with open(path, "w", encoding="utf-8") as f:
    json.dump([list(p) for p in merges], f, ensure_ascii=False)

# %%
# will change to fetch for a larger dataset

def fetch_wikipedia_text(title, path=CORPUS_FILE):
  if os.path.exists(path):
    with open(path, encoding="utf-8") as f:
      return f.read()

  query = urllib.parse.urlencode({
      "action": "query", "prop": "extracts", "explaintext": 1, "titles": title, "format": "json", "redirects": 1
  })
  req = urllib.request.Request(
      f"https://en.wikipedia.org/w/api.php?{query}",
      headers={"User-Agent": "educational tokenizer project"}
  )
  with urllib.request.urlopen(req, timeout=30) as resp:
    data = json.load(resp)

  page = next(iter(data["query"]["pages"].values()))
  text = page["extract"]
  with open(path, "w", encoding="utf-8") as f:
    f.write(text)

  return text

# %%
tok = get_tokenizer(fetch_wikipedia_text("Roman_Empire"), num_merges=200)


