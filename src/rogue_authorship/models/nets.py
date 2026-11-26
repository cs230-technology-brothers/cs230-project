"""Small byte-level networks assembled from a spec: the architecture of the `char_cnn` kind.

A spec is a dict (the config's `[char_cnn]` table, saved beside the weights as `config.json`):

- `embed_dim`: the size of each byte's embedding; `max_bytes`: the UTF-8 bytes of a text that are read
- `layers`: a list of layer tables, each with a `type` (LAYERS) and that layer's options, applied in order
- `pool`: how the sequence becomes one vector, any of POOLS (concatenated)
- `hidden`: the sizes of the head's hidden layers before the 2 logits (human, AI); `dropout`: the head's dropout

So CNN variants (widths, depth, dilation, residuals, downsampling) and hybrids (a GRU or attention layer on top) are
config changes, not code. Text is read as bytes (id = byte + 1, 0 is padding): there is no tokenizer to train or ship.
Each layer zeroes the padded positions it returns, so a text scores the same alone as in a padded batch.
"""

import inspect
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD = 0
VOCAB = 257  # 256 byte values + padding
SPEC_KEYS = ("embed_dim", "max_bytes", "layers", "pool", "hidden", "dropout")
POOLS = ("max", "mean", "attention")
ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU}


def encode(texts: Sequence[str], max_bytes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, mask), both [len(texts), length]: each text's first max_bytes UTF-8 bytes as ids, right-padded to the
    longest (at least 1 position, so an empty text is one padded position)."""
    rows = [text.encode("utf-8")[:max_bytes] for text in texts]
    ids = np.zeros((len(rows), max([1, *map(len, rows)])), dtype=np.int64)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = np.frombuffer(row, dtype=np.uint8).astype(np.int64) + 1
    out = torch.from_numpy(ids)
    return out, out != PAD


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class Layer(nn.Module):
    """What every entry of LAYERS is: built as cls(in_channels, **options), it maps (x [batch, channels, length],
    mask [batch, 1, length]) to (x, mask) with `out_channels` channels and zeros at the masked positions."""

    out_channels: int

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class Conv(Layer):
    """Parallel 1-D convolutions of odd `widths` (`channels` each, concatenated) with `dilation`, then the activation,
    an optional layer norm over channels, dropout and an optional residual connection (a 1x1 projection when the
    channel count changes)."""

    def __init__(
        self,
        in_channels: int,
        widths: list[int],
        channels: int,
        dilation: int = 1,
        residual: bool = False,
        norm: bool = False,
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _check(bool(widths) and all(w > 0 and w % 2 for w in widths), f"widths must be odd and positive, not {widths}")
        _check(channels > 0 and dilation > 0, "channels and dilation must be above 0")
        _check(activation in ACTIVATIONS, f"activation must be one of {', '.join(ACTIVATIONS)}, not {activation!r}")
        _check(0 <= dropout < 1, f"dropout must be in [0, 1), not {dropout}")
        self.branches = nn.ModuleList(
            nn.Conv1d(in_channels, channels, w, padding=dilation * (w - 1) // 2, dilation=dilation) for w in widths
        )
        self.out_channels = channels * len(widths)
        self.activation = ACTIVATIONS[activation]()
        self.norm = nn.LayerNorm(self.out_channels) if norm else None
        self.dropout = nn.Dropout(dropout)
        self.project = None
        if residual:
            same = in_channels == self.out_channels
            self.project = nn.Identity() if same else nn.Conv1d(in_channels, self.out_channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.activation(torch.cat([branch(x) for branch in self.branches], dim=1))
        if self.norm is not None:
            y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = self.dropout(y)
        if self.project is not None:
            y = y + self.project(x)
        return y * mask, mask


class Downsample(Layer):
    """Max over windows of `size` positions (stride `size`): shortens the sequence, so later layers see further."""

    def __init__(self, in_channels: int, size: int = 2) -> None:
        super().__init__()
        _check(size >= 2, f"size must be at least 2, not {size}")
        self.pool = nn.MaxPool1d(size, size, ceil_mode=True)
        self.out_channels = in_channels

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.pool(x.masked_fill(mask == 0, torch.finfo(x.dtype).min))
        kept = self.pool(mask)
        return y.masked_fill(kept == 0, 0.0), kept


class GRU(Layer):
    """A (by default bidirectional) GRU over the unpadded positions."""

    def __init__(self, in_channels: int, hidden: int, bidirectional: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        _check(hidden > 0, f"hidden must be above 0, not {hidden}")
        _check(0 <= dropout < 1, f"dropout must be in [0, 1), not {dropout}")
        self.rnn = nn.GRU(in_channels, hidden, batch_first=True, bidirectional=bidirectional)
        self.out_channels = hidden * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = mask[:, 0].sum(dim=1).long().clamp(min=1).cpu()
        packed = pack_padded_sequence(x.transpose(1, 2), lengths, batch_first=True, enforce_sorted=False)
        y, _ = pad_packed_sequence(self.rnn(packed)[0], batch_first=True, total_length=x.shape[2])
        return self.dropout(y.transpose(1, 2)) * mask, mask


class Attention(Layer):
    """One pre-norm transformer encoder layer over the unpadded positions. It adds no positions of its own: put
    convolutions before it to give it local order."""

    def __init__(self, in_channels: int, heads: int = 4, ff: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        _check(heads > 0 and in_channels % heads == 0, f"heads ({heads}) must divide the {in_channels} input channels")
        _check(ff >= 0 and 0 <= dropout < 1, "ff must be at least 0 (0: twice the channels), dropout in [0, 1)")
        self.layer = nn.TransformerEncoderLayer(
            in_channels, heads, ff or 2 * in_channels, dropout, batch_first=True, norm_first=True
        )
        self.out_channels = in_channels

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padded = mask[:, 0] == 0
        padded[:, 0] = False  # an empty text keeps one (zero) key, so its softmax is defined
        y = self.layer(x.transpose(1, 2), src_key_padding_mask=padded)
        return y.transpose(1, 2) * mask, mask


LAYERS: dict[str, type[Layer]] = {"conv": Conv, "downsample": Downsample, "gru": GRU, "attention": Attention}


class Pool(nn.Module):
    """The sequence as one vector: the masked max, mean and/or attention-weighted sum of positions, concatenated."""

    def __init__(self, channels: int, kinds: list[str]) -> None:
        super().__init__()
        self.kinds = list(kinds)
        self.score = nn.Conv1d(channels, 1, 1) if "attention" in self.kinds else None
        self.out_channels = channels * len(self.kinds)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        parts = []
        for kind in self.kinds:
            if kind == "max":
                parts.append(torch.nan_to_num(x.masked_fill(mask == 0, -torch.inf).amax(dim=2), neginf=0.0))
            elif kind == "mean":
                parts.append((x * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1))
            else:
                assert self.score is not None
                weights = torch.softmax(self.score(x).masked_fill(mask == 0, -torch.inf), dim=2)
                parts.append((x * torch.nan_to_num(weights)).sum(dim=2))
        return torch.cat(parts, dim=1)


class ByteClassifier(nn.Module):
    """Byte embedding -> the spec's layers -> pooling -> MLP head -> logits (human, AI)."""

    def __init__(self, spec: dict) -> None:
        super().__init__()
        check_spec_keys(spec)
        self.spec = spec
        self.embed = nn.Embedding(VOCAB, spec["embed_dim"], padding_idx=PAD)
        channels, self.layers = spec["embed_dim"], nn.ModuleList()
        for i, layer in enumerate(spec["layers"]):
            module = _layer(i, layer, channels)
            self.layers.append(module)
            channels = module.out_channels
        self.pool = Pool(channels, spec["pool"])
        head: list[nn.Module] = []
        width = self.pool.out_channels
        for size in spec["hidden"]:
            head += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(spec["dropout"])]
            width = size
        self.head = nn.Sequential(*head, nn.Linear(width, 2))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(1).to(self.embed.weight.dtype)
        x = self.embed(ids).transpose(1, 2) * m
        for layer in self.layers:
            x, m = layer(x, m)
        return self.head(self.pool(x, m))


def _layer(i: int, layer: dict, channels: int) -> Layer:
    _check(isinstance(layer, dict) and layer.get("type") in LAYERS, f"layers[{i}] needs a type, one of {list(LAYERS)}")
    cls, options = LAYERS[layer["type"]], {k: v for k, v in layer.items() if k != "type"}
    accepted = [p for p in inspect.signature(cls).parameters if p != "in_channels"]
    unknown = sorted(set(options) - set(accepted))
    _check(not unknown, f"layers[{i}] ({layer['type']}): unknown options {unknown}; it takes {accepted}")
    try:
        return cls(channels, **options)
    except (TypeError, ValueError) as error:
        raise ValueError(f"layers[{i}] ({layer['type']}): {error}") from None


def check_spec_keys(spec: dict) -> None:
    _check(set(spec) == set(SPEC_KEYS), f"the architecture takes exactly {', '.join(SPEC_KEYS)}; got {sorted(spec)}")
    _check(spec["embed_dim"] > 0 and spec["max_bytes"] > 0, "embed_dim and max_bytes must be above 0")
    _check(isinstance(spec["layers"], list), "layers must be a list of layer tables")
    pools = spec["pool"]
    _check(
        bool(pools) and set(pools) <= set(POOLS) and len(set(pools)) == len(pools), f"pool must list some of {POOLS}"
    )
    _check(all(size > 0 for size in spec["hidden"]), "hidden sizes must be above 0")
    _check(0 <= spec["dropout"] < 1, f"dropout must be in [0, 1), not {spec['dropout']}")


def check_spec(spec: dict) -> int:
    """ValueError naming what is wrong with an architecture spec; else its parameter count (the net is built)."""
    return sum(p.numel() for p in ByteClassifier(spec).parameters())
