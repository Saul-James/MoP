# data/dataset.py (Final Correct Version for Strategy A)

import torch

class CacheDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.alphas = []
        self.Xs = []
        self.Zs = []
        self.prepared = False

    def __len__(self):
        return len(self.Xs)

    def __getitem__(self, index):
        if not self.prepared:
            # This is only relevant if using a DataLoader, which we are not for enumerate
            self.prepare_for_loader()
        return self.alphas[index], self.Xs[index], self.Zs[index]

    def append(self, alpha=None, X=None, Z=None):
        if alpha is not None:
            self.alphas.append(alpha.detach().to('cpu', non_blocking=True))
        if X is not None:
            self.Xs.append(X.detach().to('cpu', non_blocking=True))
        if Z is not None:
            self.Zs.append(Z.detach().to('cpu', non_blocking=True))
        self.prepared = False

    def prepare_for_loader(self):
        if self.prepared:
            return
        
        # This will raise an error if any list is empty.
        # It's the responsibility of the calling code to ensure lists are populated.
        if self.alphas: self.alphas = torch.cat(self.alphas)
        if self.Xs: self.Xs = torch.cat(self.Xs)
        if self.Zs: self.Zs = torch.cat(self.Zs)

        self.prepared = True
        # Basic assertion
        if isinstance(self.Xs, torch.Tensor) and isinstance(self.Zs, torch.Tensor):
             assert len(self.Xs) == len(self.Zs)