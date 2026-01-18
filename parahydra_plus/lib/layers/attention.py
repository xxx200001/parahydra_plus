import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_
from torch.nn import functional as F


class MLP(nn.Module):
    """_summary_
    MLP类实现了一个多层感知机模块，用于对输入进行非线性变换，进一步提取特征。
    """
    def __init__(self, in_dim, hidden_dim=None, out_dim=None, act_layer=nn.GELU, drop=0.):
        """_summary_
         1. __init__ 方法的整体功能
        __init__ 方法是MLP的构造函数。它的主要功能是初始化MLP模块的层结构和参数，包括：
        self.fc1：第一个线性层
        self.act：激活函数
        self.fc2：第二个线性层
        self.drop：Dropout层，用于防止过拟合
        out_dim：输出维度，如果未指定，则默认为输入维度
        hidden_dim：隐藏层维度，如果未指定，则默认为输入维度

       2. __init__ 方法的参数
        in_dim：输入通道数
        hidden_dim：隐藏层通道数
        out_dim：输出通道数
        act_layer：激活函数，默认为GELU
        drop：Dropout删除神经元的概率，默认为0
        """
        super().__init__()
        out_dim = out_dim or in_dim
        hidden_dim = hidden_dim or in_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        """_summary_
        forward 方法实现了MLP模块的前向传播过程，共包含两层线性变换和一个激活函数。
        输入x的维度为(B,in_dim,)，输出的维度为(B,out_dim,)。
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def build_position_index(window_size):
        """_summary_
        build_position_index方法用于构建局部窗口内任意两个位置之间的相对位置索引。实际上相当于Swin Transformer的W-MSA中的B
        详细可见文档中的Swin Transformer部分。

        参数：
        window_size：一个二元组(Wh,Ww)，表示局部窗口的大小。

        返回值：
        relative_position_index：一个形状为(Wh*Ww, Wh*Ww)的张量，relative_coords[i*Ww + j][m*Ww + n] = (i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1)；
        进一步，通俗地理解: relative_coords[i][j] 的值为 
        """
        coords_h = torch.arange(window_size[0]) #生成行方向的坐标，0~Wh-1
        coords_w = torch.arange(window_size[1]) #生成列方向的坐标，0~Ww-1
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww 
        # torch.meshgrid 用于生成两个坐标序列的网格。输入是两个张量 coords_h 和 coords_w，输出是两个网格：
        # 第一个网格表示行坐标。第二个网格表示列坐标; 然后再用torch.stack将这两个网格堆叠起来
        #coords维度为(2,Wh,Ww)
        #coords[0]表示窗口内每个元素的行坐标
        #coords[1]表示窗口内每个元素的列坐标
        #* coords[0][i][j] 表示 窗口中行坐标为i，列坐标为j 的元素的行坐标，也就是i
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        #print(coords_flatten)
        #将coords展平，维度变为(2,Wh*Ww)
        #* coords[0][i*Ww + j] 表示 窗口中行坐标为i，列坐标为j 的元素的行坐标，也就是i
        #* coords[1][i*Ww + j] 表示 窗口中行坐标为i，列坐标为j 的元素的列坐标，也就是j
        #print(coords_flatten[:, :, None])
        #print(coords_flatten[:, None, :])
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        #print(relative_coords)
        # coords_flatten[:, :, None] 的维度为 (2,Wh*Ww, 1)
        # coords_flatten[:, None, :] 的维度为 (2, 1, Wh*Ww)
        # 两者相减后的经过广播机制维度为 (2, Wh*Ww, Wh*Ww)
        # e.g.广播机制
        # 大小为 1 的维度会被扩展为与另一个张量对应维度相同的大小。
        #* coords_flatten[:, :, None] 的维度为 (2,Wh*Ww, 1),  经过广播后，得到f1 : (2,Wh*Ww, Wh*Ww) , 其中f1[0][i*Ww + j][k] 的值为 i; f1[1][i*Ww + j][k] 的值为 j
        #* coords_flatten[:, None, :] 的维度为 (2, 1, Wh*Ww)  经过广播后，得到f2 : (2,Wh*Ww, Wh*Ww) , 其中f2[0][k][i*Ww + j] 的值为 i; f2[1][k][i*Ww + j] 的值为 j
        #* relative_coords = f1 - f2; relative_coords[0][i*Ww + j][m*Ww + n] = i - m 表示：窗口中(i,j) 位置的元素的行坐标i 和  窗口中(m,n) 位置的元素的行坐标m 的差值
        #* relative_coords[1][i*Ww + j][m*Ww + n] = j - n 表示：窗口中(i,j) 位置的元素的列坐标j 和  窗口中(m,n) 位置的元素的列坐标n 的差值
        """
        eg. window_size = (2,2)
            window = [1,2]
                     [3,4]
        coords_flatten = tensor([[0, 0, 1, 1],
                                [0, 1, 0, 1]])
        coords_flatten[:, :, None] = tensor([[[0],
                                              [0],
                                              [1],
                                              [1]],
                                             [[0],
                                              [1],
                                              [0],
                                              [1]]])
        coords_flatten[:, None, :] = tensor([[[0, 0, 1, 1]],
                                             [[0, 1, 0, 1]]])
        relative_coords = tensor([[[ 0,  0, -1, -1],
                                   [ 0,  0, -1, -1],
                                   [ 1,  1,  0,  0],
                                   [ 1,  1,  0,  0]],

                                  [[ 0, -1,  0, -1],
                                   [ 1,  0,  1,  0],
                                   [ 0, -1,  0, -1],
                                   [ 1,  0,  1,  0]]])
        我们将window展平为[1,2,3,4]，位置下标为[1，2，3，4]
        relative_coords[0][i*Ww + j][m*Ww + n] = i - m 表示：窗口中(i,j) 位置的元素的行坐标i 和  窗口中(m,n) 位置的元素的行坐标m 的差值
        relative_coords[1][i*Ww + j][m*Ww + n] = j - n 表示：窗口中(i,j) 位置的元素的列坐标j 和  窗口中(m,n) 位置的元素的列坐标n 的差值
        """

        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        #print(relative_coords)
        # 将relative_coords的维度变换为(Wh*Ww,Wh*Ww,2)
        #* relative_coords[i*Ww + j][m*Ww + n][0] = i - m 表示：窗口中(i,j) 位置的元素的行坐标i 和  窗口中(m,n) 位置的元素的行坐标m 的差值
        #* relative_coords[i*Ww + j][m*Ww + n][1] = j - n 表示：窗口中(i,j) 位置的元素的列坐标j 和  窗口中(m,n) 位置的元素的列坐标n 的差值
        relative_coords[:, :, 0] += window_size[0] - 1  # shift to start from 0
        # 将行方向的坐标都加上Wh-1，使得相对位置索引从0开始
        relative_coords[:, :, 1] += window_size[1] - 1
        # 将列方向的坐标都加上Ww-1，使得相对位置索引从0开始
        #print(relative_coords)
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        # 将行坐标乘以2*Ww-1
        #* relative_coords[i*Ww + j][m*Ww + n][0] = (i-m + Wh-1) * 2*Ww-1
        #* relative_coords[i*Ww + j][m*Ww + n][1] = (j-n + Ww-1)
        #print(relative_coords)
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        #* relative_coords[i*Ww + j][m*Ww + n] = (i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1)
        #* 思考：为什么是乘以 (2*Ww-1), 而不是 Ww-1?
        #* 原因: 因为(j-n + Ww-1)的最大值就是 (2*Ww-1)； 通过给“横坐标”乘以  (2*Ww-1)， 就可以实现“唯一映射”
        #print(relative_position_index)
        # 将行列坐标相加，得到相对位置索引，维度为(Wh*Ww,Wh*Ww)
        """
                                       进行维度变换                将索引从0开始       将行坐标乘以2*Ww-1     最后一维相加（relative_position_index）
        接上面的例子，relative_coords = tensor([[[ 0,  0],   ->  tensor([[[1, 1],  -> tensor([[[3, 1],    ->  tensor([[4, 3, 1, 0],
                                                [ 0, -1],                [1, 0],              [3, 0],                [5, 4, 2, 1],
                                                [-1,  0],                [0, 1],              [0, 1],                [7, 6, 4, 3],
                                                [-1, -1]],               [0, 0]],             [0, 0]],               [8, 7, 5, 4]])

                                               [[ 0,  1],                [[1, 2],            [[3, 2],
                                                [ 0,  0],                 [1, 1],             [3, 1],
                                                [-1,  1],                 [0, 2],             [0, 2],
                                                [-1,  0]],                [0, 1]],            [0, 1]],

                                               [[ 1,  0],                [[2, 1],            [[6, 1],
                                                [ 1, -1],                 [2, 0],             [6, 0],                 
                                                [ 0,  0],                 [1, 1],             [3, 1],
                                                [ 0, -1]],                [1, 0]],            [3, 0]],

                                               [[ 1,  1],                [[2, 2],            [[6, 2],
                                                [ 1,  0],                 [2, 1],             [6, 1],
                                                [ 0,  1],                 [1, 2],             [3, 2],
                                                [ 0,  0]]])               [1, 1]])            [3, 1]])
        对于最终的relative_position_index， relative_coords[i*Ww + j][m*Ww + n] = (i-m + Wh-1) * 2*Ww-1 + (j-n + Ww-1)
        """
        return relative_position_index
if __name__ == '__main__':
    window_size = (2,2)
    relative_position_index = build_position_index(window_size)