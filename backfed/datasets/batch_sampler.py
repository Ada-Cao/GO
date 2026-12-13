"""Keep all local samples without taking a full SGD step on a tiny tail."""

from torch.utils.data import Sampler


class MergeSmallTailBatchSampler(Sampler):
    """Merge a short final batch into its predecessor, preserving sample order.

    A dataset smaller than one batch is yielded as a single batch: merging
    cannot make additional samples available. No samples are dropped/repeated.
    """

    def __init__(self, sampler, batch_size, min_batch_size):
        if not 2 <= min_batch_size <= batch_size:
            raise ValueError("min_train_batch_size must be between 2 and batch_size")
        self.sampler = sampler
        self.batch_size = batch_size
        self.min_batch_size = min_batch_size

    def __iter__(self):
        indices = list(self.sampler)
        batches = [indices[start:start + self.batch_size]
                   for start in range(0, len(indices), self.batch_size)]
        if len(batches) > 1 and len(batches[-1]) < self.min_batch_size:
            batches[-2].extend(batches.pop())
        yield from batches

    def __len__(self):
        full, tail = divmod(len(self.sampler), self.batch_size)
        return full + int(tail > 0) - int(full > 0 and 0 < tail < self.min_batch_size)
