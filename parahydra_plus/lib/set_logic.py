import os
from parahydra_plus.lib.utils import  parse_tuple_list,seed_worker,load_args_from_json,str2bool
from parahydra_plus.lib.loss_func import Multi_MS_SSIM_Loss, Multi_MSE_Loss
from parahydra_plus.lib.mydatapro import StereoImageDataset, MultiCameraImageDataset
from parahydra_plus.models.LDMIC import LDMIC,LDMIC_checkboard
from parahydra_plus.models.parahydra_plus import ParaHydra_plus
import platform
from torch.utils.data import Dataset, DataLoader
import torch


import torch.optim as optim
import argparse
from typing import List
import gc
from torch.utils.data import RandomSampler
import yaml

def set_datasets(args):

    os_name = platform.system()
    
    train_dataset = None
    test_dataset = None
    train_dataloader = None
    test_dataloader = None
    

    if(args.data_name == 'Instereo2K' or args.data_name == 'cityscape' or args.is_stereo ==True):
        if(args.train_test_ratio >0):
            train_dataset = StereoImageDataset(ds_type='train', root=args.data_path, ds_name =args.data_name, crop_size=args.patch_size, train_test_ratio = args.train_test_ratio,
                                        dataaug= args.dataaug,dataaug_alpha= args.dataaug_alpha, force_crop = args.force_crop)  
        test_dataset = StereoImageDataset(ds_type='test', root=args.data_path, ds_name =args.data_name, crop_size=args.patch_size, train_test_ratio = args.train_test_ratio,
                                        dataaug= args.dataaug,dataaug_alpha= args.dataaug_alpha, force_crop = args.force_crop) 
    else:
        if(args.train_test_ratio >0):
            train_dataset = MultiCameraImageDataset(ds_type='train', root=args.data_path, ds_name =args.data_name, crop_size=args.patch_size, num_camera=args.num_camera,  
                                            dir_num= args.dir_num, train_test_ratio = args.train_test_ratio, dataaug= args.dataaug, dataaug_alpha= args.dataaug_alpha, force_crop = args.force_crop)
    
        test_dataset = MultiCameraImageDataset(ds_type='test', root=args.data_path, ds_name =args.data_name, crop_size=args.patch_size, num_camera=args.num_camera, 
                                        dir_num= args.dir_num, train_test_ratio = args.train_test_ratio, dataaug= args.dataaug, dataaug_alpha= args.dataaug_alpha, force_crop = args.force_crop)

    #* train_dataset是多视点数据集的训练数据集; 
    #* AdaptiveMultiCameraImageDataset 的__getitem__ 会返回一个长度为 self.num_camera 的 list: my_list; my_list[i] 是一个维度为(C,H,W)的张量，表示第i个视点的图像
    #! 由于小批量处理，一个批量的东西会在维度C之前添加一个batch_size 维度; 也就是说，对于一个小批量 batch, 他是一个长度为 self.num_camera 的 list; batch[i] 是一个维度为(batch_size, C,H,W)的张量，表示第i个视点的这个小批量图像

    #
    num_gpu = 8
    cpu_cores = os.cpu_count()
    workers_per_gpu = max(1, cpu_cores // num_gpu//2)  # 通常每卡 2～4 比较稳
    print(f"[Info] CPU cores: {cpu_cores}, workers per GPU: {workers_per_gpu}")
    
    if(train_dataset is not None):
        sampler = RandomSampler(train_dataset, generator=args.generator)
        train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler=sampler,
        pin_memory=(os_name == 'Linux' and args.cuda and torch.cuda.is_available()),
        # worker_init_fn=get_seed_worker(args.seed),
        worker_init_fn=seed_worker,
        persistent_workers=True if args.num_workers > 0 else False
        )
    # test_dataloader 没有 shuffle，不需要 generator
    if(test_dataset is not None):
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=args.test_batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=(os_name == 'Linux' and args.cuda and torch.cuda.is_available()),
            # worker_init_fn=get_seed_worker(args.seed),
            worker_init_fn=seed_worker,
            persistent_workers=True if args.num_workers > 0 else False
        )
 
    return train_dataset, test_dataset, train_dataloader, test_dataloader







def my_set_device(args):
    device = f"cuda:{args.GPU_ID}" if args.cuda and torch.cuda.is_available(
    ) else "cpu"
    print(f"Using device: {device}")
    if (torch.cuda.is_available() and args.cuda):
        torch.cuda.set_device(args.GPU_ID)

    return device



def set_loss(device, args):
    if args.metric == "mse":
        # if (args.our_loss):
        #     # criterion = MSE_V_Loss(device, args.V_lambda, args.PM_lambda)
        #     print('Use MSE_V_Loss as loss function')
        # else:
        criterion = Multi_MSE_Loss(device)  # MSE_Loss(lmbda=args.lmbda)
        print('Use Multi_MSE_Loss as loss function')

    else:
        criterion = Multi_MS_SSIM_Loss(device)  # (device, lmbda=args.lmbda)
    return criterion


def set_model(args):
    net = None
    slice_sizes = getattr(args, 'slice_sizes', None)
    if args.model_name == "ParaHydra_plus":
        net = ParaHydra_plus(N=args.N, M=args.M, num_camera=args.num_camera, entropy_model=args.entropy_model, skff_type=args.skff_type, slice_sizes=slice_sizes,
                             channel_context = args.channel_context, local_context = args.local_context,
                             enable_channel_branch=args.enable_channel_branch, channel_branch_num_heads=args.channel_branch_num_heads,
                             sc_concat_mode=args.sc_concat_mode, ch_embed_ratio=args.ch_embed_ratio, ch_embed_type=args.ch_embed_type)
    elif args.model_name == "LDMIC":
        net = LDMIC(N=args.N, M=args.M, num_camera=args.num_camera, entropy_model=args.entropy_model, slice_sizes=slice_sizes)
    elif args.model_name == "LDMIC_checkboard":
        net = LDMIC_checkboard(N=args.N, M=args.M, num_camera=args.num_camera)
    return net


def to_byte_tensor(state, name):
    print(f"[DEBUG] Loading RNG state for {name}: type = {type(state)}")

    if isinstance(state, torch.ByteTensor):
        return state
    elif isinstance(state, torch.Tensor):
        print(f"[DEBUG] Tensor dtype: {state.dtype}")
        return torch.ByteTensor(state.tolist())  # ✅ 强制转换为 ByteTensor
    elif isinstance(state, (list, tuple)):
        print(f"[DEBUG] RNG state {name} is a list/tuple. Converting...")
        return torch.ByteTensor(state)
    elif isinstance(state, bytes):
        print(f"[DEBUG] RNG state {name} is bytes. Decoding...")
        return torch.ByteTensor(list(state))
    else:
        raise TypeError(f"{name} must be a torch.ByteTensor or convertible to one. Got {type(state)}.")



def load_my_model(args, device, net, optimizer, aux_optimizer, lr_scheduler=None, lr_scheduler_aux=None):
    print("Loading model: ", args.i_model_path)
    checkpoint = torch.load(args.i_model_path, map_location=device)  # ✅ 不再使用 weights_only=True

    # ✅ 加载模型参数
    if args.load_distributed:
        net.module.load_state_dict(checkpoint["state_dict"])
    else:
        net.load_state_dict(checkpoint["state_dict"])

    last_epoch = checkpoint["epoch"] + 1
    optimizer.load_state_dict(checkpoint["optimizer"])
    if aux_optimizer is not None and checkpoint.get("aux_optimizer") is not None:
        aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
    if lr_scheduler is not None and checkpoint.get("lr_scheduler"):
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
    if lr_scheduler_aux is not None and checkpoint.get("lr_scheduler_aux"):
        lr_scheduler_aux.load_state_dict(checkpoint["lr_scheduler_aux"])

    # ✅ 加载最佳模型损失
    best_b_model_path = os.path.join(os.path.split(args.i_model_path)[0], 'ckpt.best.pth.tar')
    if os.path.exists(best_b_model_path):
        best_loss = torch.load(best_b_model_path, map_location=device)["loss"]
    else:
        best_loss = float("inf")
        print(f'Warning: Best model checkpoint not found at {best_b_model_path}, setting best_loss = inf')


    print(f'Loaded model from epoch: {last_epoch}')
    return checkpoint, net, last_epoch, optimizer, aux_optimizer, best_loss, lr_scheduler, lr_scheduler_aux




def set_metric(args):
    if args.metric == "mse":
        metric_dB_name = 'psnr'
        metric_name = "mse_loss"
    else:
        metric_dB_name = "ms_db"
        metric_name = "ms_ssim_loss"

    return metric_dB_name, metric_name


def configure_optimizers(net, args):
    """Separate parameters for the main optimizer and the auxiliary optimizer.
    Return two optimizers"""

    parameters = {
        n
        for n, p in net.named_parameters()
        if not n.endswith(".quantiles") and p.requires_grad
    }
    aux_parameters = {
        n
        for n, p in net.named_parameters()
        if n.endswith(".quantiles") and p.requires_grad
    }
    # Make sure we don't have an intersection of parameters
    params_dict = dict(p for p in net.named_parameters() if p[1].requires_grad)
    inter_params = parameters & aux_parameters
    union_params = parameters | aux_parameters

    assert len(inter_params) == 0
    assert len(union_params) - len(params_dict.keys()) == 0

    if (args.optimizer_name == 'Adam'):
        optimizer = optim.Adam(
            (params_dict[n] for n in sorted(parameters)),
            lr=args.learning_rate,
        )

        aux_optimizer = optim.Adam(
            (params_dict[n] for n in sorted(aux_parameters)),
            lr=args.learning_rate,
        )
        print('Using Adam Optimizer')
    elif (args.optimizer_name == 'AdamW'):
        optimizer = optim.AdamW(
            (params_dict[n] for n in sorted(parameters)),
            lr=args.learning_rate,
        )

        aux_optimizer = optim.AdamW(
            (params_dict[n] for n in sorted(aux_parameters)),
            lr=args.learning_rate,
        )
        print('Using AdamW Optimizer')
    elif (args.optimizer_name == 'SGD'):
        optimizer = optim.SGD(
            (params_dict[n] for n in sorted(parameters)),
            lr=args.learning_rate,
        )

        aux_optimizer = optim.SGD(
            (params_dict[n] for n in sorted(aux_parameters)),
            lr=args.learning_rate,
        )
        print('Using SGD Optimizer')
    return optimizer, aux_optimizer


def parse_args(argv):
    
    init_parser = argparse.ArgumentParser(add_help=False)
    init_parser.add_argument('--configfile_path', type=str, default=None, help="Path to config file (.json)")
    config_args, remaining_argv = init_parser.parse_known_args(argv)

    # STEP 2: 加载默认配置
    defaults = {}
    if config_args.configfile_path:
        defaults = load_args_from_json(config_args.configfile_path)

    # STEP 3: 完整 parser
    parser = argparse.ArgumentParser(
        description="Your unified parser for train & test",
        parents=[init_parser]  # 继承 configfile_path 参数
    )
    
    parser.add_argument(
        "-d", "--data_path", type=str,
        default='D:/researchdata',
        # default='../researchdata',
        # default = '/raid/szn/researchdata',
        help="The root path of dataset"
    )
    parser.add_argument(
        "--data_name", type=str,
        # default='Mip-NeRF360',
        default='wildtrack',
        # default='Instereo2K',
        help="The name of dataset"
    )
    parser.add_argument("--output_directory", type=str,
                        default='./output',
                        help="output directory")
    parser.add_argument("--output_filename", type=str,
                        default='outputfile',
                        help="output filename")
    parser.add_argument("--output_reordername", type=str,
                        default='reorderfile',
                        help="output reorderfile name")
    parser.add_argument(
        "--model_name", type=str,
        default='ParaHydra',
        # default='Bisic',
        # default='Bisic_Fast',
        # default='ParaHydra',
        # default='LDMIC',
        # default='LDMIC_multi',
        help="The name of model"
    )
    parser.add_argument(
        "--entropy_model", type=str,
        #default='Para_MLIC',
        #default='MLIC_new',
        # default='AR',
        default='MLIC',
        #
        help="The name of entropy model"
    )
    parser.add_argument(
        "--slice_sizes", type=int, nargs='+', default=None,
        help="非均匀通道切片大小，例如 --slice_sizes 64 64 32 32，默认均匀切分"
    )
    parser.add_argument(
        "--encoder", type=str,
        default='Analysis',
        help="The name of encoder"
    )
    parser.add_argument(
        "--parallax_module", type=str,
        default='Multi',
        # default='Ver_only',
        # default='Hor_only',
        help="The type of parallax module in feature fusion"
    )
    
    parser.add_argument(
        "--channel_context", type=str,
         default='channel_context',
        #default='Parallax_ChannelContext_new',
        #
        help="The name of channel_context_name in entropy model"
    )
    parser.add_argument(
        "--local_context", type=str,
         default='channel_context',
        #default='Parallax_ChannelContext_new',
        #
        help="The name of channel_context_name in entropy model"
    )
    parser.add_argument(
        "--user_name", type=str,
        # default='zht',
        default='LEE',
        # default='lfy',
        # default='mx'
        help="The user of this program"
    )
    parser.add_argument(
        "--num_camera", type=int, default=3, help="The number of cameras"
    )  # * 视点数
    parser.add_argument(
        "--dir_num", type=int, default=2, help="The number of dir in the data_path"
    )  # * 读取数据集的文件夹数目
    parser.add_argument(
        "--train_test_ratio", type=int, default=40, help="The ratio of the number of traindata to testdata"
    )  # * 训练集和测试集的比例
    parser.add_argument(
        "--test_only_one", type=str2bool, default=False, help="If test one sample in the test stage."
    )  # * 训练集和测试集的比例
    parser.add_argument(
        "-n",
        "--num_workers",
        type=int,
        default=4,
        help="Dataloaders threads (default: %(default)s)",
    )  # * CPU读取数据的进程数
    parser.add_argument(
        "--N",
        type=int,
        default=192,
        help="The number of channel of z (default: %(default)s)",
    )  # * 超先验z的通道数
    parser.add_argument(
        "--M",
        type=int,
        default=192,
        help="The number of channel of y (default: %(default)s)",
    )  # * 隐变量y的通道数
    parser.add_argument(
        "--lambda",
        dest="lmbda",
        type=float,
        default=2048,
        help="Bit-rate distortion parameter (default: %(default)s)",
    )  # * 率失真损失函数中的lambda值
    parser.add_argument(
        "--V_lambda",
        type=float,
        default=100,  # * 需要一个较大的V_loss才能优化的动视差注意力模块
        help="weight of V_loss (default: %(default)s)",
    )  # * V_loss 的权重
    parser.add_argument(
        "--PM_lambda",
        type=float,
        default=0,  # * 需要一个较大的PM_loss才能优化的动视差注意力模块
        help="weight of PM_loss (default: %(default)s)",
    )  # * PM_loss 的权重
    parser.add_argument(
        # * 训练批量大小
        "--batch_size", type=int, default=8, help="Training Batch size (default: %(default)s)"
    )
    parser.add_argument(
        # * 训练轮数
        "--epochs", type=int, default=400, help="number of training epochs (default: %(default)s)"
    )
    parser.add_argument(
        "--test_batch_size",
        type=int,
        default=1,
        help="Test batch size (default: %(default)s)",
    )  # * 测试批量大小
    parser.add_argument(
        "--patch_size",
        type=int,
        nargs=2,
        default=(256, 256),
        # default=(512, 512),
        help="Size of the patches to be cropped (default: %(default)s)",
    )  # * 训练时将图片裁剪为patch大小
    parser.add_argument("--cuda", action="store_true",
                        help="Use cuda")  # * 是否使用cuda
    parser.add_argument("--save_img", type=str2bool, default=False, help="Whether to save img")
    parser.add_argument("--force_crop", type=str2bool, default=False, help="Whether to force_crop in data processing")
    parser.add_argument("--use_swanlab", type=str2bool, default=False, help="Use swanlab logging (True/False)")
    parser.add_argument("--mem_stat", type=str2bool, default=False, help="Use memory stat (True/False)")
    parser.add_argument("--wandb_name", type=str,
                        default=None,
                        help="detailed suffix name of wandb")
    parser.add_argument("--wandb_displayname", type=str,
                        default=None,
                        help="displayname of wandb")    
    parser.add_argument("--wandb_project", type=str,
                        default='AAAIexp_',
                        help="project name of wandb")
    parser.add_argument("--wandb_offline", action="store_true",
                        help="Use wandb in offline mode")  # * 是否需要使用离线的wandb
    parser.add_argument(
        "--use_prewandb", type=str,
        default=None,
        help="Previous wandb run id"
    )  # * 是否要在之前绘制的wandb曲线上继续绘制
    parser.add_argument("--use_reorder", action="store_true",
                        help="If need to reorder the output of console")  # * 将输出从控制台重定向到文本文件txt中
    parser.add_argument("--GPU_ID", type=int, default=0,
                        help="GPU id")  # * 选择GPU的编号
    parser.add_argument("--load_distributed", type=str2bool, default=False,
                        help="whether load model in distributed")  
    parser.add_argument("--is_stereo", type=str2bool, default=False,
                        help="whether read the dataset as a stereo dataset")                      
    parser.add_argument("--subspace_id", type=int, default=0,
                        help="subspace_id")  # * 选择子搜索空间的编号    
    parser.add_argument(
        "--save", action="store_true", help="Save model to disk"  # * 是否保存模型参数
    )
    parser.add_argument(
        "--ckpt_save_dir", type=str, default=None,
        help="Root directory for saving checkpoints. If not set, defaults to './checkpoints/{data_name}/{metric}/{model_name}/lamda{lmbda}/'"
    )
    parser.add_argument(
        "--resize", action="store_true", help="training use resize or randomcrop"  # * 暂时没用
    )
    parser.add_argument(
        "--seed", type=float, default=42, help="Set random seed for reproducibility"
    )
    parser.add_argument(
        "--our_loss", action="store_true", help="if use our loss"
    )
    parser.add_argument(  
        "--para_factor", type=float, default=11, help="para_factor used in parallax"    #* 目前得到的最优视差因子
    )
    parser.add_argument(
        "--para_scale_factor", type=float, default=22, help="scale_factor used in parallax" #* 目前得到的最优视差因子
    )
    parser.add_argument(
        "--skff_type", type=str, default="identity",
        choices=['identity', 'sknet_old'],
        help="SKFF module type: identity (baseline), sknet_old (SKNet with GELU activation)"
    )
    parser.add_argument("--enable_channel_branch", type=str2bool, default=False,
                        help="Enable inter-channel local context branch in LocalContext")
    parser.add_argument("--channel_branch_num_heads", type=int, default=2,
                        help="Number of heads in channel branch of LocalContext")
    parser.add_argument("--ch_embed_ratio", type=int, default=4,
                        help="Channel embedding ratio in SpatialChannelLocalContext, e.g. 4=4x upscale (d_embed=w²*ratio)")
    parser.add_argument("--ch_embed_type", type=str, default="linear",
                        choices=["linear", "conv"],
                        help="Channel embedding type: 'linear'=Linear projection, 'conv'=Conv2d multi-feature-map")
    parser.add_argument("--sc_concat_mode", type=str2bool, default=False,
                        help="Enable dual-path output in SpatialChannelLocalContext: "
                             "spatial(2C) + SC(C) concatenated instead of internal fusion")
    parser.add_argument("--i_model_path", type=str, help="Path to a checkpoint")
    parser.add_argument("--reset_lr", type=str2bool, default=False, help="Use reset lr after checkpoints")
    parser.add_argument("--reset_bestloss", type=str2bool, default=False, help="Use reset best_loss after checkpoints")
    parser.add_argument("--use_tqdm", type=str2bool, default=False, help="Use tqdm while running")
    parser.add_argument("--metric", type=str, default="mse", help="metric: mse, ms-ssim")
    
    parser.add_argument("--dataaug", action="store_true", help="use dataaug")
    parser.add_argument(
        "--dataaug_alpha", type=float, default=0.16, help="dataaug_alpha used in dataaug"    #* 目前搜索到的最优超参数为0.16
    )
    parser.add_argument("--transform", type=str,
                        default="crop",
                        # default="resize",
                        # default="resize_crop",
                        # default="crop_resize",
                        help="how to transform the image")
    parser.add_argument("--re_size", type=int, default=256,
                        help="the short side of the image after resize")
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,  # * 目前测出来的最佳学习率为2e-4
        help="Learning rate (default: %(default)s)",
    )
    parser.add_argument("--lr_warmup_strategy", type=str,
                        default='Constant',
                        # default='Linear',
                        # default='Exponential',
                        # default = 'Interval',
                        help="how to adjust the learning rate")
    parser.add_argument(
        "--lr_scale_factor",
        default=1,  # * 默认值设置为1 ， 表示不进行梯度预热
        type=float,
        help="learning rate scale factor (default: %(default)s",
    )
    parser.add_argument(
        "--lr_decay_factor",
        default=0.5,  # * 默认值设置为1 ， 表示不发生学习率衰减
        type=float,
        help="learning rate decay factor (default: %(default)s",
    )
    parser.add_argument(
        "--con_decay_epoch",
        default=100,  # * 默认值设置为100 ， 表示当连续100轮没有发生学习率衰减的时候，强制触发一次学习率衰减
        type=int,
        help=" (default: %(default)s",
    )
    parser.add_argument(
        "--decay_strategy",
        default="step",  # * 默认值设置为step ， 表示使用分段衰减
        # default="ABEL",
        type=str,
        help="decay strategy (default: %(default)s",
    )
    parser.add_argument(
        "--lr_interval_size",
        default=10,  # * 默认值设置为10 ， 表示区间梯度调度器的区间长度为10
        type=int,
        help="interval size in Interval lrscheduler (default: %(default)s",
    )
    parser.add_argument(
        "--warmup_steps",
        default=0,  # * 默认值设置为1 ， 表示梯度预热为1轮
        type=int,
        help="warmup steps (default: %(default)s",
    )
    parser.add_argument("--gradient_type", type=str,
                        default="maxnorm",
                        # default="scale",
                        # default="maxnorm",
                        choices=['scale', 'maxnorm', 'twophase', 'adaptive'],
                        help="how to clip the gradient. 'adaptive' uses milestone-based decay.")
    parser.add_argument(
        "--clip_max_norm",
        default=50.0,  # * 默认值设置为50.0，表示使用梯度截断，截断到50
        type=float,
        help="gradient clipping max norm (default: %(default)s",
    )
    parser.add_argument(
        "--adaptive_milestones",
        type=str,
        default=None,
        help="Milestones for adaptive gradient clipping, format: 'epoch1:norm1,epoch2:norm2,...'. "
             "Example: '0:50,100:20,200:5,300:1' means use norm=50 for epoch 0~99, norm=20 for 100~199, etc."
    )
    parser.add_argument(
        "--adaptive_interpolation",
        type=str,
        default='step',
        choices=['step', 'linear', 'cosine'],
        help="Interpolation between adaptive milestones: 'step' (discrete), 'linear' (smooth), 'cosine' (cosine annealing)"
    )

    parser.add_argument(
        "--eval_epoch", #* 从这个轮数开始，每一轮做一个eval
        default=500,  # * 默认值设置为500
        type=int,
        help="from epoch (default: %(default)s, every epoch eval model",
    )
    parser.add_argument("--use_eval", type=str2bool, default=False, help="Use eval (True/False)")
    parser.add_argument(
        "--gradient_scale_facotr",
        default=5,  # * 默认值设置为5，
        type=float,
        help="gradient clipping scale factor (default: %(default)s",
    )
    parser.add_argument(
        "--optimizer_name",
        default='AdamW',
        # default='AdamW',
        # default='Adam',
        type=str,
        help="optimizer used: (default: %(default)s",
    )
    parser.add_argument(
        "--output_eval",
        type=str,
        default='./output',
        help="output_eval_directory")

    parser.add_argument(
        "--crop", 
        action="store_true", 
        help="use crop"
    )
    parser.add_argument("--use_pruning", type=str2bool, default=False, help="Use pruning in optuna (True/False)")
    parser.add_argument("--debug_slices", type=str2bool, default=False,
                        help="启用 slice 级别的 debug 诊断，监控每个 slice 的中间值、梯度、loss 分项 (True/False)")
    parser.add_argument("--debug_verbose", type=int, default=1,
                        help="Debug 输出详细等级: 0=仅异常, 1=摘要+首末slice, 2=每个batch每个slice全量输出")
    # STEP 5: 设置默认值来自 config
    parser.set_defaults(**defaults)

    # STEP 6: 最终解析所有参数（命令行传入的参数将覆盖默认值）
    args = parser.parse_args(argv)

    return args


def compute_aux_loss(aux_list: List, backward=False):
    aux_loss_sum = 0
    for aux_loss in aux_list:
        aux_loss_sum += aux_loss
        if backward is True:
            aux_loss.backward()

    return aux_loss_sum


def set_reorder(args, suffix: str = ".txt"):
    result_dir = args.output_directory
    result_file = f"{args.output_reordername}{suffix}" if suffix else args.output_reordername
    new_path = os.path.join(result_dir, result_file)
    os.makedirs(result_dir, exist_ok=True)
    return open(new_path, "a", encoding="utf-8")


def sanitize_args(args_dict):
    safe_dict = {}
    for k, v in args_dict.items():
        # 直接去掉 torch.Generator 或其他不支持的对象
        if isinstance(v, torch.Generator):
            safe_dict[k] = str(v)  # 或者直接跳过
        else:
            try:
                yaml.safe_dump({k: v})
                safe_dict[k] = v
            except yaml.representer.RepresenterError:
                safe_dict[k] = str(v)
    return safe_dict
