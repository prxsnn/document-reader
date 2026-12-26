"""A small reader for a normal CPU: a 6-layer text encoder that also sees where words are.

This is the LayoutLM idea at a tenth of the size. Each word piece gets the sum of
its text embedding and learned embeddings of its box. Two outputs per word: which
field it belongs to, and whether a new line item starts there.
"""

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .fields import HEADER, ITEM

BASE = "nreimers/MiniLM-L6-H384-uncased"
FIELDS = [*HEADER, *ITEM]
TAGS = ["O"] + [f"{part}-{name}" for name in FIELDS for part in "BI"]
PIECES, OVERLAP, BINS = 512, 128, 128


class LayoutEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        size = self.encoder.config.hidden_size
        # x0, y0, x1, y1, width, height, and the row's place inside the window
        self.places = nn.ModuleList(nn.Embedding(BINS, size) for _ in range(7))
        for table in self.places:
            nn.init.normal_(table.weight, std=0.01)
        self.drop = nn.Dropout(0.1)
        self.tag = nn.Linear(size, len(TAGS))
        self.start = nn.Linear(size, 1)

    def forward(self, ids, mask, places):
        x = self.encoder.embeddings.word_embeddings(ids)
        for i, table in enumerate(self.places):
            x = x + table(places[..., i])
        x = self.encoder(inputs_embeds=x, attention_mask=mask).last_hidden_state
        x = self.drop(x)
        return self.tag(x), self.start(x)[..., 0]


def new_model():
    """The published text encoder with fresh embeddings for places."""
    # Dropout inside attention makes training on a CPU three times slower.
    return LayoutEncoder(
        AutoModel.from_pretrained(BASE, add_pooling_layer=False, attention_probs_dropout_prob=0.0)
    )


def save(model, tokenizer, folder):
    """Half precision, 45 MB instead of 91."""
    model.encoder.config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    torch.save({k: v.half() for k, v in model.state_dict().items()}, f"{folder}/reader.pt")


def places_of(page):
    """The seven numbers per word that the model sees next to the text."""
    x0, y0, x1, y1 = np.clip(page.boxes, 0, 1).T
    numbers = np.stack([x0, y0, x1, y1, x1 - x0, np.minimum((y1 - y0) * 10, 1)], 1)
    places = np.minimum((numbers * BINS).astype(np.int64), BINS - 1)
    return np.concatenate([places, (page.rows % BINS)[:, None]], 1)


def windows(page, tokenizer):
    """Cut a page into overlapping windows of word pieces.

    Returns (ids, places, words): `words` is the word index at its first piece and -1 elsewhere.
    """
    if not page.words:
        return []
    pieces = tokenizer(page.words, add_special_tokens=False)["input_ids"]
    ids = [i for word in pieces for i in word[:16]]
    owner = [n for n, word in enumerate(pieces) for _ in word[:16]]
    first = [k == 0 or owner[k] != owner[k - 1] for k in range(len(owner))]
    places, room, cut = places_of(page), PIECES - 2, []
    for start in range(0, max(len(ids) - OVERLAP, 1), room - OVERLAP):
        part = slice(start, start + room)
        words = [o if f else -1 for o, f in zip(owner[part], first[part], strict=True)]
        seen = places[owner[part]]
        edge = np.zeros((1, 7), dtype=np.int64)
        cut.append(
            (
                [tokenizer.cls_token_id, *ids[part], tokenizer.sep_token_id],
                np.concatenate([edge, seen, edge]),
                [-1, *words, -1],
            )
        )
    return cut


def batch_of(cuts):
    longest = max(len(ids) for ids, *_ in cuts)
    ids = torch.zeros(len(cuts), longest, dtype=torch.long)
    mask, places = (
        torch.zeros_like(ids),
        torch.zeros(len(cuts), longest, 7, dtype=torch.long),
    )
    for i, (row, seen, _) in enumerate(cuts):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
        places[i, : len(row)] = torch.from_numpy(seen)
    return ids, mask, places


def word_labels(document, page):
    """The right tag for every word, and whether a line item starts there."""
    tags, starts = np.zeros(len(page.words), dtype=np.int64), np.zeros(len(page.words))
    item_of, before = np.full(len(page.words), -1), None
    for name, item, spans in document.marks:
        inside = [
            i for i, (a, b) in enumerate(page.spans) if any(a < end and b > at for at, end in spans)
        ]
        for n, i in enumerate(inside):  # B on the first word of a mention, I on the others
            tags[i] = 1 + 2 * FIELDS.index(name) + (n > 0)
            item_of[i] = -1 if item is None else item
    for i, item in enumerate(item_of):
        if item >= 0:
            starts[i] = item != before
            before = item
    return tags, starts


class SmallReader:
    """Gives, for every word on a page, the chance of each tag and of a new line item."""

    def __init__(self, folder, device="cpu"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        config = AutoConfig.from_pretrained(folder)
        self.model = LayoutEncoder(AutoModel.from_config(config, add_pooling_layer=False))
        weights = torch.load(f"{folder}/reader.pt", weights_only=True)
        self.model.load_state_dict({k: v.float() for k, v in weights.items()})
        self.model.to(device).eval()

    @torch.inference_mode()
    def scores(self, pages, batch=8):
        cuts = [(n, cut) for n, page in enumerate(pages) for cut in windows(page, self.tokenizer)]
        cuts.sort(key=lambda c: len(c[1][0]))
        tags = [np.zeros((len(p.words), len(TAGS))) for p in pages]
        starts = [np.zeros(len(p.words)) for p in pages]
        seen = [np.zeros(len(p.words)) for p in pages]
        for at in range(0, len(cuts), batch):
            part = cuts[at : at + batch]
            inputs = [t.to(self.device) for t in batch_of([cut for _, cut in part])]
            tag, start = self.model(*inputs)
            tag, start = tag.softmax(-1).cpu().numpy(), start.sigmoid().cpu().numpy()
            for row, (n, (_, _, words)) in enumerate(part):
                where = np.array([k for k, w in enumerate(words) if w >= 0])
                which = np.array(words)[where]
                tags[n][which] += tag[row, where]
                starts[n][which] += start[row, where]
                seen[n][which] += 1
        return [
            (t / np.maximum(s, 1)[:, None], b / np.maximum(s, 1))
            for t, b, s in zip(tags, starts, seen, strict=True)
        ]
