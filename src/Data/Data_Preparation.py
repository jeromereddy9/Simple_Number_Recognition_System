import numpy as np
import torch
from pathlib import Path
from torchvision import datasets
from torch.utils.data import Dataset
from src.Model.equaliser import ClACHEEqualisation

def transform_operations(img):
    img_arr = np.array(img)
    img_arr = 255 - img_arr
    eq_img = ClACHEEqualisation().equalise_img(img_matrix=img_arr)
    img_tensor = torch.from_numpy(eq_img).unsqueeze(0)
    return img_tensor.float()

class ImageSet(Dataset):
    def __init__(self,image,labels,augment=None):
        self.image = image
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):
        x = self.image[idx]
        y = self.labels[idx]
        if self.augment is not None:
            x = self.augment(x)
        return x,y


def create_cache(cache_name,dataset_path,transform_ops,path='./dataset_cache',train=True):
    cache_path = Path(path)
    dataset = datasets.MNIST(dataset_path, train=train, download=False)
    cache_path.mkdir(parents=True, exist_ok=True)
    path = cache_path / cache_name
    images = torch.stack([transform_ops(img)/255.0 for img,_ in dataset])
    labels = torch.tensor([label for _,label in dataset])
    cache = ImageSet(images,labels)
    print(images.shape, images.dtype, images.min(), images.max())
    torch.save(cache, path)
    print(f"{cache_name} saved to {path}.")


def run():
    datasets.MNIST('./dataset_raw', train=True, download=True)
    datasets.MNIST('./dataset_raw', train=False, download=True)

    create_cache('mnist_train_clache.pth', './dataset_raw/', transform_operations)
    create_cache('mnist_test_clache.pth', './dataset_raw/', transform_operations, train=False)





