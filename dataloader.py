import glob
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.io import read_image
from torchvision.io.image import ImageReadMode
import torch.nn.functional as F

np_normalize = lambda x: (x - x.min()) / (x.max() - x.min())


class MUSTDataset(Dataset):
    def __init__(self,
                 mode,
                 data_dir=None,
                 one_hot=True,
                 image_size=224,
                 **kwargs):

        self.data_dir = data_dir
        self.one_hot = one_hot
        self.image_size = image_size
        self.mode = mode

        # load prepared npy files
        data_preparer = Prepare(
            data_dir=self.data_dir, image_size=self.image_size
        )
        data = data_preparer.get_data()
        X, Y = data["x"], data["y"]

        X = torch.tensor(X)
        Y = torch.tensor(Y)

        tr_length, vl_length = 945, 135
        if mode == "tr":
            self.imgs = X[:tr_length]
            self.msks = Y[:tr_length]
        elif mode == "vl":
            self.imgs = X[945:945 + vl_length]
            self.msks = Y[945:945 + vl_length]
        elif mode == "te":
            self.imgs = X[945 + vl_length:]
            self.msks = Y[945 + vl_length:]
        else:
            raise ValueError()

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        msk = self.msks[idx]

        if self.one_hot:
            msk = (msk - msk.min()) / (msk.max() - msk.min())
            msk = F.one_hot(torch.squeeze(msk).to(torch.int64))
            msk = torch.moveaxis(msk, -1, 0).to(torch.float)

        img = img.nan_to_num(0.5)
        msk = msk.nan_to_num(-1)

        return {"image": img, "mask": msk, "id": idx}


class Prepare:
    def __init__(self, data_dir, image_size):
        self.data_dir = data_dir
        self.image_size = image_size

        self.input_fex = "jpg"
        self.target_fex = "png"
        self.npy_dir = os.path.join(self.data_dir, "np")

    def __get_data_path(self):
        x_path = f"{self.npy_dir}/X_tr_{self.image_size}x{self.image_size}.npy"
        y_path = f"{self.npy_dir}/Y_tr_{self.image_size}x{self.image_size}.npy"
        return {"x": x_path, "y": y_path}

    def __get_img_by_id(self, id):
        img_dir = os.path.join(self.imgs_dir, f"{id}.{self.input_fex}")
        return read_image(img_dir, ImageReadMode.RGB)

    def __get_msk_by_id(self, id):
        msk_dir = os.path.join(self.msks_dir, f"{id}.{self.target_fex}")
        return read_image(msk_dir, ImageReadMode.GRAY)

    def __get_transforms(self):
        img_transform = transforms.Compose([
            transforms.Resize(
                size=[self.image_size, self.image_size],
                interpolation=transforms.functional.InterpolationMode.BILINEAR,
            ),
        ])
        msk_transform = transforms.Compose([
            transforms.Resize(
                size=[self.image_size, self.image_size],
                interpolation=transforms.functional.InterpolationMode.NEAREST,
            ),
        ])
        return {"img": img_transform, "msk": msk_transform}

    def is_data_existed(self):
        for _, v in self.__get_data_path().items():
            if not os.path.isfile(v):
                return False
        return True

    def prepare_data(self):
        data_path = self.__get_data_path()
        self.transforms = self.__get_transforms()

        self.imgs_dir = os.path.join(self.data_dir, "image")
        self.msks_dir = os.path.join(self.data_dir, "mask")

        self.img_dirs = glob.glob(f"{self.imgs_dir}/*.{self.input_fex}")
        self.data_ids = [Path(d).stem for d in self.img_dirs]
        self.sorted_ids = sorted(self.data_ids, key=lambda x: int(x))

        imgs = []
        msks = []

        for data_id in tqdm(self.sorted_ids):
            img = self.__get_img_by_id(data_id)
            msk = self.__get_msk_by_id(data_id)

            img = self.transforms["img"](img)
            img = (img - img.min()) / (img.max() - img.min())

            msk = self.transforms["msk"](msk)
            msk = (msk - msk.min()) / (msk.max() - msk.min())

            imgs.append(img.numpy())
            msks.append(msk.numpy())

        Path(self.npy_dir).mkdir(exist_ok=True)

        np.save(data_path["x"], np.array(imgs))
        np.save(data_path["y"], np.array(msks))

    def get_data(self):
        data_path = self.__get_data_path()

        if not self.is_data_existed():
            self.prepare_data()

        X = np.load(data_path["x"])
        Y = np.load(data_path["y"])
        return {"x": X, "y": Y}


def get_dataloaders(config, mode_or_modes):
    ds_name = config['dataset']['name']
    get_ds_loader = globals()[f"get_{ds_name.lower()}"]

    _data = get_ds_loader(config)

    if isinstance(mode_or_modes, list):
        return [_data[m]["loader"] for m in mode_or_modes]
    else:
        return _data[mode_or_modes]["loader"]


def get_must(config):
    tr_dataset = MUSTDataset(
        mode="tr",
        data_dir=config["dataset"]["data_dir"],
        one_hot=False,
        image_size=config["dataset"]["input_size"],
    )
    vl_dataset = MUSTDataset(
        mode="vl",
        data_dir=config["dataset"]["data_dir"],
        one_hot=False,
        image_size=config["dataset"]["input_size"],
    )
    te_dataset = MUSTDataset(
        mode="te",
        data_dir=config["dataset"]["data_dir"],
        one_hot=False,
        image_size=config["dataset"]["input_size"],
    )

    tr_dataloader = DataLoader(tr_dataset, **config["data_loader"]["train"])
    vl_dataloader = DataLoader(vl_dataset, **config["data_loader"]["validation"])
    te_dataloader = DataLoader(te_dataset, **config["data_loader"]["test"])

    return {
        "tr": {"dataset": tr_dataset, "loader": tr_dataloader},
        "vl": {"dataset": vl_dataset, "loader": vl_dataloader},
        "te": {"dataset": te_dataset, "loader": te_dataloader},
    }
