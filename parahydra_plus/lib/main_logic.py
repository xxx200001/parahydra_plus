import os

import argparse
import math
import random
import sys
import platform
import time


import torch


from parahydra_plus.lib.utils import get_gpu_name,set_seed,get_output_folder,save_args_to_json,\
AverageMeter,save_checkpoint

from parahydra_plus.lib.set_logic import sanitize_args,set_reorder,my_set_device,set_model,configure_optimizers,\
set_loss,load_my_model,set_metric,compute_aux_loss,set_datasets

from parahydra_plus.lib.mygradient import gradient_scheduler,calgradient_L2
from parahydra_plus.lib.myLrScheduler import set_LrScheduler
from parahydra_plus.lib.debug_utils import init_debugger, get_debugger
import numpy as np

import yaml
import swanlab
from tqdm import tqdm
from pytorch_msssim import ms_ssim
from datetime import datetime
import torch.optim as optim









def train_one_epoch(model,device, criterion, train_dataloader, optimizer, aux_optimizer, epoch, mygradient_scheduler, args):
    """_summary_
    整体介绍
    train_one_epoch 是一个用于训练神经网络模型的函数，它执行一个完整的训练周期（epoch）。在这个过程中，它完成以下关键任务：

    - 遍历训练数据集：使用 train_dataloader 逐批加载数据，并送入模型进行前向传播。
    - 计算损失：使用 criterion 计算损失，包括主要损失和比特率损失（bpp loss）。
    - 反向传播与优化：执行梯度更新，包括主优化器 (optimizer) 和辅助优化器 (aux_optimizer)。
    - 梯度裁剪：防止梯度爆炸，提高训练稳定性。
    - 记录训练过程中的各类指标，如总损失、比特率损失 (bpp_loss)、辅助损失 (aux_loss)、以及衡量图像质量的 mse_loss 或 ms_ssim_loss。
    - 返回训练周期的平均损失和性能指标。
    
    参数分析
    参数名	类型	作用
    model	nn.Module	训练的深度学习模型
    criterion	function	计算损失的函数
    train_dataloader	DataLoader	训练数据加载器
    optimizer	torch.optim.Optimizer	主优化器，用于更新模型参数
    aux_optimizer	torch.optim.Optimizer 或 None	辅助优化器，处理额外损失项
    epoch	int	当前训练的 epoch 数
    clip_max_norm	float	梯度裁剪的最大范数（防止梯度爆炸）
    args	Namespace	其他训练参数，如 num_camera、metric、lmbda
    
    返回值
    train_one_epoch 返回一个字典 out，包含该 epoch 训练过程中的平均损失和性能指标：
    {
        "loss": loss.avg,          # 总损失
        "mse_loss" 或 "ms_ssim_loss": metric_loss.avg,  # 主要损失 (mse 或 ms_ssim)
        "bpp_loss": bpp_loss.avg,  # 比特率损失 (bpp)
        "aux_loss": aux_loss.avg,  # 辅助损失
        "psnr" 或 "ms_db": metric_dB.avg  # PSNR 或 MS-SSIM 的对数值
    }
    其中：
    mse_loss 代表均方误差（MSE），用于衡量图像重建质量。
    ms_ssim_loss 代表多尺度结构相似度损失（MS-SSIM），衡量图像感知质量。
    psnr（峰值信噪比）或 ms_db 也是衡量图像质量的重要指标。

    """
    model.train()   #* 将 model 设为训练模式 model.train()。
    if next(model.parameters()).device != device:
        model = model.to(device)

    if args.mem_stat and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)  # 重置统计
    max_mem = 0  #* 记录显存峰值显存
    final_max_mem = 0
    #* 根据 args.metric 选择适当的度量标准 (mse_loss 或 ms_ssim_loss）
    if args.metric == "mse":
        metric_dB_name = 'psnr'
        metric_name = "mse_loss" 
    else:
        metric_dB_name = "ms_db"
        metric_name = "ms_ssim_loss"

    #* AverageMeter 用于存储和计算均值，避免直接存储所有损失值占用内存过大
    metric_dB = AverageMeter(metric_dB_name, ':.4e')    #* metric_dB 用来统计图像质量
    metric_loss = AverageMeter(args.metric, ':.4e')  #* metric_loss 用来统计重建图像的损失值

    loss = AverageMeter('Loss', ':.4e')
    rd_loss = AverageMeter('RDLoss', ':.4e')
    bpp_loss = AverageMeter('BppLoss', ':.4e')
    aux_loss = AverageMeter('AuxLoss', ':.4e')
    total_norm_meter = AverageMeter('total_norm', ':.4e')

    print()
    print('Train epoch:', epoch)
    is_fail = 0

    if args.use_tqdm:
        iterator = tqdm(train_dataloader, desc="Training progress")
    else:
        iterator = train_dataloader

    # ── Debug: 决定本 epoch 的 debug 策略 ──
    debug_enabled = getattr(args, 'debug_slices', False)
    dbg = get_debugger()

    for i, batch in enumerate(iterator):


        #* 对于一个小批量 batch, 他是一个长度为 args.num_camera 的 list; batch[i] 是一个维度为(batch_size, C,H,W)的张量，表示第i个视点的这个小批量图像

        d = [frame.to(device) for frame in batch]   #* 将小批量加载到制定设备商
        #* d是一个长度为 args.num_camera 的 list; d[i] 是一个维度为(batch_size, C,H,W)的张量，表示第i个视点的这个小批量图像
        
        #* 清空梯度。
        optimizer.zero_grad()
        if aux_optimizer is not None:
            aux_optimizer.zero_grad()

        # ── Debug: 设置 forward pass 的 debug 上下文 ──
        # 前3个batch + 每50个batch采样一次，避免过多输出
        should_debug_this_batch = debug_enabled and (i < 3 or i % 50 == 0)
        if hasattr(model, 'set_debug_context'):
            model.set_debug_context(should_debug_this_batch, epoch=epoch, batch_idx=i)
        elif hasattr(model, 'module') and hasattr(model.module, 'set_debug_context'):
            model.module.set_debug_context(should_debug_this_batch, epoch=epoch, batch_idx=i)

        out_net = model(d)  #* 过 model(d) 计算输出 out_net。#
        
        #* out_net 是一个字典
        out_criterion = criterion(out_net, d, args.lmbda)   #* criterion 计算主要损失（mse_loss 或 ms_ssim_loss）、bpp_loss、aux_loss
        
        # ── Debug: 检查 loss 分项 ──
        if should_debug_this_batch and dbg and dbg.enabled:
            dbg.check_loss_components(out_criterion, epoch, i, args.num_camera)

        # ── NaN/Inf 安全检查：跳过异常 batch ──
        if not torch.isfinite(out_criterion["loss"]):
            print(f"[WARNING] Epoch {epoch}, batch {i}: loss is {out_criterion['loss'].item()}, skipping this batch.")
            # ── Debug: NaN loss 时做详细诊断 ──
            if debug_enabled and dbg and dbg.enabled:
                dbg._log(f"\n[DEBUG-CRITICAL] Epoch {epoch}, Batch {i}: loss={out_criterion['loss'].item()}, 启动紧急诊断...")
                dbg.check_loss_components(out_criterion, epoch, i, args.num_camera)
                dbg.check_model_params(model, epoch, i)
            optimizer.zero_grad()
            if aux_optimizer is not None:
                aux_optimizer.zero_grad()
            is_fail += 1
            continue
        
        out_criterion["loss"].backward()
        
        total_norm = calgradient_L2(model)  #* 计算模型的全损失梯度
        
        # ── Debug: 检查逐模块梯度 ──
        if should_debug_this_batch and dbg and dbg.enabled:
            dbg.check_gradient_per_module(model, epoch, i)
        
        # ── 梯度 NaN 检查 ──
        if not math.isfinite(total_norm):
            print(f"[WARNING] Epoch {epoch}, batch {i}: gradient norm is {total_norm}, skipping this batch.")
            # ── Debug: NaN gradient 时做详细诊断 ──
            if debug_enabled and dbg and dbg.enabled:
                dbg._log(f"\n[DEBUG-CRITICAL] Epoch {epoch}, Batch {i}: grad_norm={total_norm}, 启动紧急诊断...")
                dbg.check_gradient_per_module(model, epoch, i)
                dbg.check_model_params(model, epoch, i)
            optimizer.zero_grad()
            if aux_optimizer is not None:
                aux_optimizer.zero_grad()
            is_fail += 1
            continue
        
        mygradient_scheduler(model = model, epoch = epoch, currentepoch_gradient = total_norm)

        total_norm_meter.update(total_norm)  #* 记录梯度范数

        optimizer.step()

        if aux_optimizer is not None:
            if hasattr(model, 'module'):
                out_aux_loss = compute_aux_loss(model.module.aux_loss(), backward=True)
            else:
                out_aux_loss = compute_aux_loss(model.aux_loss(), backward=True)
                aux_optimizer.step()
        else:
            if hasattr(model, 'module'):
                out_aux_loss = compute_aux_loss(model.module.aux_loss(), backward=False)
            else:
                out_aux_loss = compute_aux_loss(model.aux_loss(), backward=False)

        loss.update(out_criterion["loss"].item())
        rd_loss.update(out_criterion["rd_loss"].item())
        bpp_loss.update((out_criterion["bpp_loss"]).item())
        aux_loss.update(out_aux_loss.item())
        metric_loss.update(out_criterion[metric_name].item())
        metric_dB.update(out_criterion[metric_dB_name].item())
        
        if(args.mem_stat):
            final_max_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if(max_mem < final_max_mem):
                max_mem = final_max_mem
            # print(f'Train——最大显存占用: {max_mem:.2f} MB (当前最大显存占用: {final_max_mem:.2f} MB)')
        
        # ✅ 只有在启用 tqdm 时才更新进度条
        if args.use_tqdm:
            iterator.set_description(f'[{i}/{len(train_dataloader)}]')
            iterator.set_postfix({
                "Loss": loss.avg, 'RDLoss': rd_loss.avg, 'Bpp': bpp_loss.avg, args.metric: metric_loss.avg,
                'Aux': aux_loss.avg, metric_dB_name: metric_dB.avg,
                "total_norm": total_norm_meter.avg,
            })


    
    

    
    # torch.cuda.empty_cache()    
    out = {"loss": loss.avg, 'rd_loss':rd_loss.avg, metric_name: metric_loss.avg, "bpp_loss": bpp_loss.avg, 
            "aux_loss":aux_loss.avg, metric_dB_name: metric_dB.avg, "total_norm": total_norm_meter.avg,  "is_fail": is_fail,
            "GPU_max_mem":max_mem}

    return out


def eval_epoch(epoch,device, val_dataloader, model, criterion, args):
    model.eval()
    if next(model.parameters()).device != device:
        model = model.to(device)
    # 重置CUDA内存统计
    if (args.mem_stat) and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)  # 重置统计

    if args.metric == "mse":
        metric_dB_name = 'psnr'
        metric_name = "mse_loss" 
    else:
        metric_dB_name = "ms_db"
        metric_name = "ms_ssim_loss"

    metric_dB = AverageMeter(metric_dB_name, ':.4e')
    metric_loss = AverageMeter(args.metric, ':.4e')  

    loss = AverageMeter('Loss', ':.4e')
    rd_loss = AverageMeter('RDLoss', ':.4e')
    bpp_loss = AverageMeter('BppLoss', ':.4e')
    aux_loss = AverageMeter('AuxLoss', ':.4e')


    if args.use_tqdm:
        iterator = tqdm(val_dataloader, desc="Validation progress")
    else:
        iterator = val_dataloader

    
    with torch.no_grad():
        for i, batch in enumerate(iterator):
            d = [frame.to(device) for frame in batch]
            out_net = model(d)
            # 更新峰值统计
            
            out_criterion = criterion(out_net, d, args.lmbda)
            if hasattr(model, 'module'):
                out_aux_loss = compute_aux_loss(model.module.aux_loss(), backward=False)
            else:
                out_aux_loss = compute_aux_loss(model.aux_loss(), backward=False)

            loss.update(out_criterion["loss"].item())
            rd_loss.update(out_criterion["rd_loss"].item())
            bpp_loss.update((out_criterion["bpp_loss"]).item())
            aux_loss.update(out_aux_loss.item())
            metric_loss.update(out_criterion[metric_name].item())
            metric_dB.update(out_criterion[metric_dB_name].item())


            if args.use_tqdm:
                iterator.set_description('[{}/{}]'.format(i, len(val_dataloader)))
                iterator.set_postfix({"Loss":loss.avg, 'RDLoss':rd_loss.avg, 'Bpp':bpp_loss.avg, args.metric: metric_loss.avg, 
                              'Aux':aux_loss.avg,metric_dB_name:metric_dB.avg})


    
    out = {"loss": loss.avg,'rd_loss':rd_loss.avg, metric_name: metric_loss.avg, "bpp_loss": bpp_loss.avg, 
            "aux_loss":aux_loss.avg, metric_dB_name: metric_dB.avg, }
    
    return out


def set_swanlab(args):
    if(args.user_name =='lfy'):
        current_api = "IQAXJvoEO6GV74QODUn8r" # long feiyue API 
    elif(args.user_name == 'zht'):
        current_api = "XMhhzRinwzfi28SUtInon" # zht API 
    elif(args.user_name == 'LEE'):
        current_api = "dac62a6541874d68174114178bc80a27c0f7dfcc" # LEE API
    elif(args.user_name == 'moxu'):
        pass
    
    swanlab.login(api_key=current_api, save=True)
    swanlab_mode = 'cloud'
    if(args.wandb_offline):
        swanlab_mode = "offline"
    
    swanlab_run_id = None
    if(args.use_prewandb != None):
        swanlab_run_id = args.use_prewandb
    
    now = datetime.now()
    # 将日期和时间转换为字符串
    # 格式可以根据需要进行调整
    date_time_str = now.strftime("%Y-%m-%d-%H:%M:%S")
    gpu_name = get_gpu_name()
    display_name =gpu_name +'_' +(args.wandb_displayname if args.wandb_displayname is not None else '') + \
    f"model:{args.model_name},entropy_model: {args.entropy_model}" + date_time_str
    tags = "lmbda{}".format(args.lmbda)
    project_name = (args.wandb_project if args.wandb_project is not None else '') + args.data_name +f'{args.dir_num}'+ (args.wandb_name if args.wandb_name is not None else '')
    os_name = platform.system()
    if(os_name == 'Linux'):
        project_name = project_name + '_server'
    elif(os_name == 'Windows'):
        project_name = project_name + '_local'
    if(swanlab_mode == 'cloud'):
        run = swanlab.init(workspace="CompressedVision", project=project_name, name=display_name, tags=[tags],resume = 'allow', id = swanlab_run_id, config = vars(args),
                       mode = swanlab_mode )
    else:
        run = swanlab.init(workspace="CompressedVision", project=project_name, name=display_name, tags=[tags], id = swanlab_run_id, config = vars(args),
                       mode = swanlab_mode )        
        
         #notes="lmbda{}".format(args.lmbda))
    # wandb.watch_called = False  # Re-run the model without restarting the runtime, unnecessary after our next release
    # swandb.config.update(args , allow_val_change=True) # config is a variable that holds and saves hyper parameters and inputs




def main_logic(args, command_str=None):

    args_text = yaml.safe_dump(sanitize_args(args.__dict__), default_flow_style=False)
    if(args.use_reorder):
        reorder_file = set_reorder(args)
        sys.stdout = reorder_file    
        if command_str:
            print("命令行输入命令：", command_str)  # 写入重定向的日志文件

    if(args.use_swanlab):
        set_swanlab(args)
    if args.seed is not None:
        args.generator = set_seed(args.seed)
    
    print(args)
    if args.ckpt_save_dir is not None:
        ckpt_root = args.ckpt_save_dir
    else:
        ckpt_root = './checkpoints/{}/{}/{}/lamda{}/'.format(args.data_name, args.metric, args.model_name, int(args.lmbda))
    log_dir, experiment_id = get_output_folder(ckpt_root, 'train')
    save_args_to_json(args, f"{log_dir}/config_used.json")

    


    
    os_name = platform.system()
    print(f'current os is: {os_name}')
    
    train_dataset, test_dataset, train_dataloader, test_dataloader = set_datasets(args)
    
    device = my_set_device(args)

    net = set_model(args)
    net = net.to(device) 

    optimizer, aux_optimizer = configure_optimizers(net, args)

    lr_scheduler, lr_scheduler_aux = set_LrScheduler(
        optimizer,
        aux_optimizer=aux_optimizer,
        warmup_strategy=args.lr_warmup_strategy,
        scale_factor=args.lr_scale_factor,
        warmup_steps=args.warmup_steps,
        decay_strategy="step",
        con_decay_epoch=args.con_decay_epoch,
        decay_factor=args.lr_decay_factor,
    )
    mygradient_scheduler = gradient_scheduler(scale_facotr= args.gradient_scale_facotr, clip_max_norm = args.clip_max_norm if(args.clip_max_norm >0) else 1 ,
                                              scheduler_type=args.gradient_type,
                                              adaptive_milestones=args.adaptive_milestones,
                                              adaptive_interpolation=args.adaptive_interpolation,)
    
    criterion = set_loss(device, args)

    last_epoch = 0
    best_loss = float("inf")

    if args.i_model_path:  # load from previous checkpoint

        checkpoint, net, last_epoch, optimizer, aux_optimizer,best_loss, lr_scheduler, lr_scheduler_aux  = load_my_model(args, device, net, optimizer, aux_optimizer,lr_scheduler, lr_scheduler_aux)

        if(args.reset_bestloss):
            best_loss = float("inf")
            print('Reset best loss to inf.')

        if(args.reset_lr):
            # 将 optimizer 的学习率重置为命令行传入的 --learning_rate
            # 必须同时重置 initial_lr，否则新建的 lr_scheduler 会从 initial_lr（checkpoint 残留值）
            # 而非当前 lr 来计算 base_lrs，导致 lr 被覆盖回旧值
            new_lr = args.learning_rate
            for pg in optimizer.param_groups:
                pg['lr'] = new_lr
                pg['initial_lr'] = new_lr
            if aux_optimizer is not None:
                for pg in aux_optimizer.param_groups:
                    pg['lr'] = new_lr
                    pg['initial_lr'] = new_lr
            # 重建 lr_scheduler，使其基于新的学习率工作
            lr_scheduler, lr_scheduler_aux = set_LrScheduler(
                optimizer,
                aux_optimizer=aux_optimizer,
                warmup_strategy=args.lr_warmup_strategy,
                scale_factor=args.lr_scale_factor,
                warmup_steps=args.warmup_steps,
                decay_strategy="step",
                con_decay_epoch=args.con_decay_epoch,
                decay_factor=args.lr_decay_factor,
            )
            print(f'Reset learning rate to {new_lr}, lr_scheduler recreated.')

    metric_dB_name, metric_name = set_metric(args) 
    #* 设置评价函数

    #* 设置评价函数

    # ── Debug: 初始化 debugger ──
    if getattr(args, 'debug_slices', False):
        debug_log_dir = os.path.join(log_dir, 'debug_logs')
        debug_verbose = getattr(args, 'debug_verbose', 1)
        slice_debugger = init_debugger(log_dir=debug_log_dir, enabled=True, verbose_level=debug_verbose)
        print(f'[DEBUG] SliceDebugger 已启用, 日志目录: {debug_log_dir}, verbose_level={debug_verbose}')
    else:
        init_debugger(enabled=False)  # 创建一个禁用的 debugger，避免后续代码报错

    best_train_psnr = float("-inf")
    best_test_psnr = float("-inf")

    for epoch in range(last_epoch, args.epochs):

        print('')
        print(f"Epoch: {epoch}, Learning rate: {optimizer.param_groups[0]['lr']}")
        current_lr = optimizer.param_groups[0]['lr']
        train_loss = train_one_epoch(net, device , criterion, train_dataloader, optimizer, aux_optimizer, epoch, mygradient_scheduler, args)   

        # ── Debug: epoch 结束汇总 ──
        if getattr(args, 'debug_slices', False):
            dbg = get_debugger()
            if dbg:
                dbg.epoch_summary(epoch)

        print(f'train_loss: {train_loss["loss"]}, RDloss:{ train_loss["rd_loss"]}, {metric_dB_name}: {train_loss[metric_dB_name]},bpp_loss: {train_loss["bpp_loss"]}, \
            {metric_name}: {train_loss[metric_name]},aux_loss: {train_loss["aux_loss"]}, Learning_rate: {current_lr}, clip_max_norm: {mygradient_scheduler.clip_max_norm:.2f}')
        loss = train_loss["loss"]
        best_train_psnr = max(best_train_psnr, train_loss[metric_dB_name])
        lr_scheduler.step()
        lr_scheduler_aux.step()        
        is_best = False
        if(args.use_eval):
            if (epoch >= args.eval_epoch or epoch ==0 ):
                if(os_name == 'Windows'):
                    val_loss = eval_epoch(epoch, "cpu",test_dataloader, net, criterion, args)
                elif(os_name == 'Linux'):
                    val_loss = eval_epoch(epoch, device,test_dataloader, net, criterion, args)
                    
                loss = val_loss["loss"]
                is_best = loss < best_loss
                best_loss = min(loss, best_loss)                
                
                best_test_psnr = max(best_test_psnr, val_loss[metric_dB_name])

                if(args.use_swanlab):
                    swanlab.log({ 
                        "test": {"loss": val_loss["loss"], "RDloss": val_loss["rd_loss"],metric_name: val_loss[metric_name], "bpp_loss": val_loss["bpp_loss"],
                        "aux_loss": val_loss["aux_loss"], metric_dB_name: val_loss[metric_dB_name], "best_loss" : best_loss,
                        f"best_{metric_dB_name}": best_test_psnr}
                        })                    
                print(f'test_loss: {val_loss["loss"]}, RDloss:{ val_loss["rd_loss"]},{metric_dB_name}: {val_loss[metric_dB_name]}, bpp_loss: {val_loss["bpp_loss"]},\
                    {metric_name}: {val_loss[metric_name]}, aux_loss: {val_loss["aux_loss"]}, best_loss: {best_loss}')
        else:
            #* 如果不要评估，那么就是每次训练的时候都要修改best_loss
            best_loss = min(loss, best_loss)
        print(f"Epoch {epoch} finished, current loss: {loss}, best loss: {best_loss}")

        if(args.use_swanlab):
            swanlab.log({"train": {"loss": train_loss["loss"],"RDloss": train_loss["rd_loss"], metric_name: train_loss[metric_name], "bpp_loss": train_loss["bpp_loss"],
                        "aux_loss": train_loss["aux_loss"], metric_dB_name: train_loss[metric_dB_name], 
                        "Learning rate" : current_lr, "best_loss": best_loss,
                        "clip_max_norm": mygradient_scheduler.clip_max_norm,
                        f"best_{metric_dB_name}": best_train_psnr,
                        }, }
            )            
        if args.save:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": net.state_dict(),
                    "loss": loss,
                    "optimizer": optimizer.state_dict(),
                    "aux_optimizer": aux_optimizer.state_dict() if aux_optimizer is not None else None,
                    "lr_scheduler": lr_scheduler.state_dict(),
                    "lr_scheduler_aux": lr_scheduler_aux.state_dict(),
                },
                is_best,
                log_dir,
            )

    if args.use_reorder:
        # 恢复 sys.stdout
        sys.stdout = sys.__stdout__
        reorder_file.close()    
    
    

    if(args.use_swanlab):
        swanlab.finish()


