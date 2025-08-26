import torch
import tqdm
import dataset
from model import ResNet
import torch.nn as nn
import torch.optim as optim
def train(model,train_loader,criterion, optimizer,device):
    model.train()
    # 将模型和其内部的层设定为训练模式，对应model.eval()代表的是推理/验证阶段
    train_loss = 0
    progress_bar = tqdm.tqdm(enumerate(train_loader),total=len(train_loader))
    # tqdm接受一个iterable作为输入，total代表总步数，当iterable没有len()的时候需要手动传入
    # desc：进度条的描述文本，当传入一个iterable的时候，会返回一个可迭代的iterable，和输入一样
    total = 0
    correct = 0
    for batch_idx,(inputs,labels) in progress_bar:
        inputs, labels = inputs.to(device), labels.to(device)
        # 传入显卡
        optimizer.zero_grad(set_to_none=True)
        # zero_grad()函数清除优化参数中的梯度，zero_grad会遍历optimizer.param_groups里的参数
        # optimizer.zero_grad(set_to_none=False)：
        # 把现有的 param.grad 张量就地清零（param.grad.zero_()），即保留张量对象但将其数值设为 0。
        # 如果 optimizer.zero_grad(set_to_none=True)：把 param.grad 设为 None（释放对原 grad 张量的引用），
        # 下一次 backward() 时会重新分配新的 grad 张量。
        # loss.backward()会把计算得到的梯度都累加到parameter.grad上，如果不清空，下一次会累加上次的梯度
        # print(labels)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        # backward()会让pytorch的自动微分从loss开始遍历前向计算图，计算每个可训练张量的梯度,并把梯度累加到这些张量的.grad上
        optimizer.step()
        # step()函数会遍历优化器管理的参数，根据他们的.grad信息，优化更新这些参数的值
        train_loss =loss.item()
        _,predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        progress_bar.set_description(f"Train|Loss {train_loss:.3f} | Acc: {100.*correct/total:.3f}% ({correct}/{total})")


def test(model,valid_loader,criterion,device):
    model.eval()
    # 主要可以对一些网络进行操作，如dropout，batchnorm
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
    # 关闭自动求导，节省现存，不会计算和储存中间结果
        progress_bar = tqdm.tqdm(enumerate(valid_loader),total=len(valid_loader))
        for batch_idx,(inputs,labels) in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            test_loss = loss.item()
            _,predicted = outputs.max(1)
            total+= labels.size(0)
            correct += predicted.eq(labels).sum().item()
            progress_bar.set_description(
                f"Validataion|Loss {test_loss:.3f} | Acc: {100. * correct / total:.3f}% ({correct}/{total})")

if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print("Using GPU to Train")
    else:
        print("Using CPU to Train")
    num_epochs = 10
    model = ResNet.ResNet(num_classes=200)
    model = model.to(device)
    train_loader,val_loader = dataset.tiny_imagenet_loader("I:\\tiny-imagenet-200",1000)
    # for images,labels in train_loader:
    #     print(images.size(),labels.size())
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.15, momentum=0.9,weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    for epoch in range(num_epochs):
        train(model,train_loader,criterion,optimizer,device)
        test(model,val_loader,criterion,device)
        scheduler.step()
    torch.save({  # 当前训练到的epoch
        'model_state_dict': model.state_dict(),  # 模型参数
        'optimizer_state_dict': optimizer.state_dict(),  # 优化器参数
    }, "checkpoint.pth")


