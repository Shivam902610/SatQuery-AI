
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class LEVIRPatchDataset(Dataset):

    def __init__(
        self,
        root,
        split="train",
        patch_size=512,
        augment=False
    ):

        self.root = Path(root) / split
        self.patch_size = patch_size
        self.augment = augment

        self.image_a_dir = self.root / "A"
        self.image_b_dir = self.root / "B"
        self.label_dir = self.root / "label"

        self.files = sorted(
            p for p in self.image_a_dir.iterdir()
            if p.is_file()
        )

        if not self.files:
            raise RuntimeError(
                f"No images found in {self.image_a_dir}"
            )

        self.samples = []

        # Generate patch coordinates for every image pair
        for file_path in self.files:

            filename = file_path.name

            image_a = Image.open(
                self.image_a_dir / filename
            )

            width, height = image_a.size

            if width % patch_size != 0 or height % patch_size != 0:
                raise ValueError(
                    f"{filename} dimensions {width}x{height} "
                    f"are not divisible by patch size {patch_size}"
                )

            for top in range(0, height, patch_size):

                for left in range(0, width, patch_size):

                    self.samples.append(
                        (filename, left, top)
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        filename, left, top = self.samples[index]

        image_a = Image.open(
            self.image_a_dir / filename
        ).convert("RGB")

        image_b = Image.open(
            self.image_b_dir / filename
        ).convert("RGB")

        mask = Image.open(
            self.label_dir / filename
        ).convert("L")

        right = left + self.patch_size
        bottom = top + self.patch_size

        # Extract matching patches
        crop_box = (left, top, right, bottom)

        image_a = image_a.crop(crop_box)
        image_b = image_b.crop(crop_box)
        mask = mask.crop(crop_box)

        # Apply identical spatial augmentation
        if self.augment:

            import random

            if random.random() > 0.5:

                image_a = image_a.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )

                image_b = image_b.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )

                mask = mask.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )

            if random.random() > 0.5:

                image_a = image_a.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )

                image_b = image_b.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )

                mask = mask.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )

            if random.random() > 0.5:

                image_a = image_a.transpose(
                    Image.Transpose.ROTATE_90
                )

                image_b = image_b.transpose(
                    Image.Transpose.ROTATE_90
                )

                mask = mask.transpose(
                    Image.Transpose.ROTATE_90
                )

        # Convert images to tensors
        image_a = np.array(
            image_a,
            dtype=np.float32
        ) / 255.0

        image_b = np.array(
            image_b,
            dtype=np.float32
        ) / 255.0

        mask = np.array(
            mask,
            dtype=np.uint8
        )

        mask = (mask > 0).astype(np.float32)

        image_a = torch.from_numpy(
            image_a
        ).permute(2, 0, 1)

        image_b = torch.from_numpy(
            image_b
        ).permute(2, 0, 1)

        mask = torch.from_numpy(
            mask
        ).unsqueeze(0)

        return image_a, image_b, mask
