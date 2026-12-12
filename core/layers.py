# %%
import numpy as np

# %%
class Linear:
    def __init__(self, d_in, d_out, seed=0, init="small"):
        # init: "small" = N(0, 0.01), "xavier" = N(0, 1/d_in), "he" = N(0, 2/d_in)
        rng = np.random.default_rng(seed)
        std = {"small": 0.01, "xavier": np.sqrt(1.0 / d_in), "he": np.sqrt(2.0 / d_in)}[init]
        self.W = rng.standard_normal((d_in, d_out)) * std
        self.b = np.zeros(d_out)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        # Need to flat (B, T, D) to (B*T, D): W and b are shared by every row
        # so their gradients add up over all rows
        x2 = self.x.reshape(-1, self.x.shape[-1])
        d2 = dout.reshape(-1, dout.shape[-1])
        self.dW = x2.T @ d2
        self.db = d2.sum(axis=0)
        dx = d2 @ self.W.T
        return dx.reshape(self.x.shape)

# %%
class Embedding: 
    def __init__(self, vocab, d, seed=0, scale=0.01):
        rng = np.random.default_rng(seed)
        self.table = rng.standard_normal((vocab, d)) * scale

    def forward(self, x):
        self.x = x
        return self.table[x]

    def backward(self, dout):
        self.dtable = np.zeros_like(self.table)
        np.add.at(self.dtable, self.x, dout)
        return None

# %%
class Window:
    """
    Glue each position's vector to the vectors of the n-1 tokens before it.
    x: (B, T, D) -> (B, T, n*D) where n is the windows size
    Order inside n*D matters: oldest token first, current token last.
    Positions before the start of the snippet are zeros.
    """

    def __init__(self, n):
        self.n = n

    def forward(self, x):
        B, T, D = x.shape
        self.D = D
        parts = []
        for slot in range(self.n):
            back = self.n - 1 - slot    # how many tokens back this slot looks
            shifted = np.zeros_like(x)
            if back < T:
                shifted[:, back:] = x[:, :T - back]
            parts.append(shifted)
        return np.concatenate(parts, axis=-1)   # (B, T, n*D)

    def backward(self, dout):
        # Split dout into n pieces of D numbers, shift each piece back to the
        # position its vector came from, and ADD (each vector was used n times)
        B, T, _ = dout.shape
        D = self.D
        dx = np.zeros((B, T, D))
        for slot in range(self.n):
            back = self.n - 1 - slot
            piece = dout[:, :, slot * D : (slot + 1) * D]
            if back < T:
                dx[:, :T - back] += piece[:, back:]
        return dx

# %%



