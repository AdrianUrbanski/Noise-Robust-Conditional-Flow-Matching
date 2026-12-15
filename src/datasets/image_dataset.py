import io
import zipfile
from pathlib import Path
from typing import Callable

import lightning as L
import torch
import torchvision.transforms.functional as TF
import torchvision.tv_tensors as tv_tensors
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.datasets.corruption_modes import CorruptionMode


class ZipImageDataset(Dataset):
    def __init__(
        self,
        zip_path: str | Path,
        transform: Callable[[Image.Image], Image.Image] | None = None,
        corruption: CorruptionMode | None = None,
        size: int | None = None,
    ):
        super().__init__()
        self.zip_path = Path(zip_path)
        self.transform = transform
        self.corruption = corruption
        self.size = size

        self._zip = None

        with zipfile.ZipFile(zip_path, 'r') as zf:
            self.file_list = [
                name for name in zf.namelist()
                if name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))
            ]

    def _get_zip(self) -> zipfile.ZipFile:
        # Opens once per worker process (lazily)
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path, "r")
        return self._zip

    def __len__(self) -> int:
        return len(self.file_list)

    def _load_pil(self, idx: int) -> Image.Image:
        zip_file = self._get_zip()
        data = zip_file.read(self.file_list[idx])
        return Image.open(io.BytesIO(data)).convert("RGB")

    def _to_tensor(self, img: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(img, Image.Image):
            image = TF.to_tensor(img) * 2 - 1
        else:
            # uint8 tv_tensors.Image, values 0-255
            image = img.float() / 127.5 - 1.0
        return image

    def __getitem__(self, idx: int) -> dict:
        pil_image = self._load_pil(idx)
        img = tv_tensors.Image(TF.pil_to_tensor(pil_image))
        if self.size is not None:
            img = TF.resize(img, [self.size, self.size], antialias=True)
        if self.transform is not None:
            img = self.transform(img)
        clean = self._to_tensor(img)
        if self.corruption is not None:
            noisy, corruption_params = self.corruption.corrupt_with_params(clean, idx)
        else:
            noisy, corruption_params = clean, {}
        return {'clean': clean, 'noisy': noisy, 'corruption_params': corruption_params}


class ZipImageDataModule(L.LightningDataModule):
    def __init__(
        self,
        zip_file: str | Path,
        batch_size: int = 128,
        transform: Callable[[Image.Image], Image.Image] | None = None,
        corruption: CorruptionMode | None = None,
        size: int | None = None,
    ):
        super().__init__()

        self.dataset = ZipImageDataset(zip_file, transform=transform, corruption=corruption, size=size)
        self.batch_size = batch_size

    def train_dataloader(self):
        return DataLoader(self.dataset, self.batch_size, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)
