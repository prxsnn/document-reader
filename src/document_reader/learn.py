"""Training examples and one training step for the small reader."""

import numpy as np
import torch
from torch.nn import functional as F

from .fields import HEADER
from .small import BINS, batch_of, windows, word_labels


def examples(documents, tokenizer):
    """(ids, places, words, right tags, right starts) for every window of every page."""
    cuts = []
    for document in documents:
        for page in document.pages:
            tags, starts = word_labels(document, page)
            for i, (a, _) in enumerate(page.spans):
                if a < 0:  # nobody could label a word that the scanner did not see
                    tags[i] = -100
            for ids, places, words in windows(page, tokenizer):
                target = np.array([tags[w] if w >= 0 else -100 for w in words])
                in_line = [w >= 0 and tags[w] > 2 * len(HEADER) for w in words]
                begins = np.array(
                    [starts[w] if i else -1.0 for w, i in zip(words, in_line, strict=True)]
                )
                cuts.append((ids, places, words, target, begins))
    return cuts


def moved(places, rng):
    """The same page, shifted by up to a sixth and stretched by up to a fifth."""
    places, most = places.copy(), BINS - 1
    real = places.any(1)
    for near, far, wide in ((0, 2, 4), (1, 3, 5)):
        stretch, shift = rng.uniform(0.8, 1.2), rng.uniform(-BINS / 6, BINS / 6)
        for column in (near, far):
            places[real, column] = np.clip(places[real, column] * stretch + shift, 0, most)
        places[real, wide] = np.clip(places[real, wide] * stretch, 0, most)
    places[real, 6] = (places[real, 6] + rng.integers(BINS)) % BINS
    return places


def loss_of(model, part, mask_id, hide=0.05):
    """The loss of one batch. A few words are hidden, so that neighbours and places count too."""
    ids, mask, places = batch_of([cut[:3] for cut in part])
    target = torch.full(ids.shape, -100)
    begins = torch.full(ids.shape, -1.0)
    for i, (_, _, _, tag, start) in enumerate(part):
        target[i, : len(tag)] = torch.from_numpy(tag)
        begins[i, : len(start)] = torch.from_numpy(start).float()
    ids = ids.masked_fill((torch.rand(ids.shape) < hide) & (mask == 1), mask_id)
    with torch.autocast("cpu", torch.bfloat16):
        tag, start = model(ids, mask, places)
    loss = F.cross_entropy(tag.float().flatten(0, 1), target.flatten(), ignore_index=-100)
    known = begins >= 0
    if known.any():
        loss = loss + 0.3 * F.binary_cross_entropy_with_logits(start.float()[known], begins[known])
    return loss
