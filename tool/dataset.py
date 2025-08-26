import os
from time import sleep
from PIL import Image
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np

class ValDataset(Dataset):
    def __init__(self, val_data_dir,class2idx, transform=None):
        self.rootpath = val_data_dir
        self.data = pd.read_csv(os.path.join(val_data_dir, 'val_annotations.txt'), sep=r"\s+", header=None,
                    names=["image_id", "label", "x1", "y1", "x2", "y2"])
        # r"\s+"（正则表达式）
        # \s 表示 任意空白字符（包括空格、Tab、换行等），+ 表示 一个或多个，因此 r"\s+" 表示 任意长度的空白分隔符。
        # names为每一列确定一个名字，与header = None搭配
        self.data["label"] = self.data["label"].map(class2idx)
        self.data = self.data[["image_id", "label"]].values.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.rootpath,"images",self.data[idx][0])).convert('RGB')
        # 使用Image来读取图像数据
        label = self.data[idx][1]
        if self.transform:
            img = self.transform(img)
        return img, label

def tiny_imagenet_loader(rootpath:str,batch_size):
    train_dataset_path = os.path.join(rootpath, 'train')
    val_dataset_path = os.path.join(rootpath, 'val')

    data_transform = transforms.Compose([
        transforms.ToTensor()
    ])
    train_dataset = datasets.ImageFolder(root=train_dataset_path, transform=data_transform)
    # 读取目录下所有的文件夹名字，每个文件夹名字为一个类，然后递归地扫描整个类下面所有的符合图像要求的图像
    # 返回一个dataset类型，dataset并不会读取所有的数据，而只是提供信息的接口，ImageFolder的定义为(
    #     root,数据集路径
    #     transform=None,对图像进行的处理
    #     target_transform=None,对标签进行变化的函数
    #     loader=default_loader,默认为PIL）
    val_dataset = ValDataset(val_dataset_path, train_dataset.class_to_idx, transform=data_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    # shuffle是否在每个epooch开始前打乱数据，batch_size，每个batch大小，默认为1
    # num_workers, 多少个子进程来加载,默认为0,只有主进程, drop_last,如果最后一个batch不足batch_size,就丢弃
    # pin_memory_device,定将数据固定在哪个设备的内存上（比如 "cuda:0"）
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    return train_loader,val_loader



if __name__ == '__main__':
    rootpath =r"I:\tiny-imagenet-200"
    batch_size = 500
    train_loader, val_loader = tiny_imagenet_loader(rootpath,batch_size)
    print(len(train_loader))
    print(len(val_loader))