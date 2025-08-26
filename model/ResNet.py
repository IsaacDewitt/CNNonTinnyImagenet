import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels,kernel_size = 3,stride = 1,is_same = True):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = kernel_size,
                               stride = stride, padding = (kernel_size-1)//2, bias = False)
        # padding表示在图像周围额外补的层数，padding = 'same'则会使输出和输入默认相同
        # input (B,C,H,W), output(B,C,H,W)
        self.bn1 = nn.BatchNorm2d(out_channels, eps = 1e-5)
        self.relu = nn.ReLU()
        # inplace是否需要原地计算
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = kernel_size,
                            padding = "same", bias = False)
        self.bn2 = nn.BatchNorm2d(out_channels, eps = 1e-5)

        if is_same:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Conv2d(in_channels, out_channels,kernel_size = 1,stride=2, bias=False)
        self.model = nn.Sequential(self.conv1, self.bn1, self.relu, self.conv2, self.bn2)

    def forward(self, x):
        out = self.model(x)
        out+= self.shortcut(x)
        out = self.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, num_classes=10):
        super(ResNet, self).__init__()
        # b,3,64,64
        self.conv1 = nn.Conv2d(3,64,5,1,padding = "same",
                               bias = False)
        # b,64,64,64
        self.pool = nn.MaxPool2d(3,2,padding=1)
        # Hout = [Hin+2*padding - dilation x (kernal_size-1)-1]/stride +1
        # b,64,32,32
        self.layer1 = self._make_layer(64,64,ResidualBlock,3,1)
        # b,64,32,32
        self.layer2 = self._make_layer(64,128,ResidualBlock,4,2)
        # b,128,16,16
        self.layer3 = self._make_layer(128,256,ResidualBlock,6,2)
        # b,256,8,8
        self.layer4 = self._make_layer(256, 512, ResidualBlock, 3, 2)
        # b,512,4,4
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        # b,512,1,1
        self.fc = nn.Linear(512, num_classes)
    def _make_layer(self,inchannel,outchannel,block,num_blocks,stride):
        layers = []
        if stride != 1 or inchannel != outchannel:
            layers.append(block(inchannel,outchannel,3,stride,False))
        for i in range(num_blocks):
            layers.append(block(outchannel,outchannel,kernel_size = 3,stride = 1))

        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x= torch.flatten(x, 1)
        x = self.fc(x)
        return x


    # 假设上面 ResNet 定义好了
if __name__ == "__main__":
    model = ResNet(num_classes=10)
    model.to(torch.device('cuda:0'))
    model.eval()  # 设为推理模式

    # 随机生成一个输入 (batch=4, 3通道, 64x64)
    x = torch.randn(4, 3, 64, 64,device='cuda')
    # x.to(torch.device('cuda:0'))
    y = model(x)
    y_max = y.max(1)
    print("输入形状:", x.shape)
    print("输出形状:", y.shape)  # 期望是 [4, 10]
    print("输出结果：",y_max[1])
