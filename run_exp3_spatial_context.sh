#!/bin/bash
set -eo pipefail

echo "========== Experiment 3: Spatial Context Comparison =========="
echo "目标: 对比 3 种空间上下文模块的性能 (QKV已改为卷积后重新测试)"
echo "控制变量: channel 模块统一用串行, M=320, 仅改变 local_context"

export PS1='dlc_fixed_env> '
if [ -f ~/.bashrc ]; then
    echo "Sourcing ~/.bashrc..."
    source ~/.bashrc
fi

echo "Current TMPDIR: ${TMPDIR:-Not Set (Check your .bashrc)}"
echo "FFmpeg Path: $(which ffmpeg || echo 'NOT FOUND')"
echo "Conda Env: $CONDA_DEFAULT_ENV"

conda activate parahydra

echo "Python: $(which python)"
python --version
echo "Conda env: $CONDA_DEFAULT_ENV"

cd /mnt/data/zhanghaotian/runspace_para_exp3

echo "Starting 8 training jobs (3 context types × 2 slice configs + 2 spatial_map tests)..."

DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260416_Exp3_SpatialContext'

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验 3 设计说明                                                         ║
# ║                                                                          ║
# ║ 自变量: local_context 模块类型 (3种)                                    ║
# ║   1. LocalContext (原始 local, 纯空间注意力)                             ║
# ║   2. SpatialChannelLocalContext sc_concat_mode=False (融合 local)         ║
# ║      — 串行 spatial + channel attention, 内部融合输出 2C                 ║
# ║   3. SpatialChannelLocalContext sc_concat_mode=True  (拼接 local)        ║
# ║      — 串行 spatial + channel attention, 双路拼接输出 4C                 ║
# ║                                                                          ║
# ║ 严格控制变量:                                                           ║
# ║   - channel 模块: 串行 (entropy_model=MLIC, 不用 MLIC_parallel)         ║
# ║   - M=320, N=192, BS=16, epochs=1200                                    ║
# ║   - 梯度策略: maxnorm=1 (固定)                                          ║
# ║   - 切片: 32×10 (均匀)                                                  ║
# ║   - enable_spatial_map=False (不开 w²→w² 映射)                          ║
# ║                                                                          ║
# ║ 另外同时在 s16(20×16) 上做一组验证, 确保结论在不同切片数下一致          ║
# ╚════════════════════════════════════════════════════════════════════════════╝

COMMON="--epochs 1200 --cuda --num_camera 3 --dir_num 3 --use_reorder \
  --batch_size 16 \
  --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 \
  --user_name zht --learning_rate 5e-4 \
  --con_decay_epoch 540 --lr_decay_factor 0.5 \
  --warmup_steps 120 \
  --lambda 4096 --model_name ParaHydra_plus \
  --use_swanlab true --use_eval true --eval_epoch 800 \
  --decay_strategy step --num_workers 8 \
  --wandb_project $WANDB_PROJECT --use_tqdm false --save \
  --entropy_model MLIC_parallel \
  --N 192 --M 320 \
  --gradient_type maxnorm --clip_max_norm 1"

S32="10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10"
S16="20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20"

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ s32 组 (GPU 0-2): 3 种空间上下文                                        ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 0: LocalContext (原始, 纯空间注意力)
python -m parahydra_plus.train $COMMON --GPU_ID 0 \
  --local_context LocalContext \
  --ckpt_save_dir ./checkpoints/exp3_s32_lc \
  --wandb_displayname "exp3_s32_LocalContext" \
  --output_reordername "exp3_s32_lc" \
  --slice_sizes $S32 > train_exp3_s32_lc_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: SpatialChannelLocalContext 融合模式 (spatial+channel → 内部融合 → 2C)
python -m parahydra_plus.train $COMMON --GPU_ID 1 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s32_sclc_fuse \
  --wandb_displayname "exp3_s32_SCLC_fuse" \
  --output_reordername "exp3_s32_sclc_fuse" \
  --slice_sizes $S32 > train_exp3_s32_sclc_fuse_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: SpatialChannelLocalContext 拼接模式 (spatial 2C + SC 2C → 拼接 → 4C)
python -m parahydra_plus.train $COMMON --GPU_ID 2 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp3_s32_sclc_concat \
  --wandb_displayname "exp3_s32_SCLC_concat" \
  --output_reordername "exp3_s32_sclc_concat" \
  --slice_sizes $S32 > train_exp3_s32_sclc_concat_gpu2.log 2>&1 &
pid2=$!
sleep 3

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ s16 组 (GPU 3-5): 3 种空间上下文 — 验证结论在粗切片下是否一致          ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 3: LocalContext (原始) — s16
python -m parahydra_plus.train $COMMON --GPU_ID 3 \
  --local_context LocalContext \
  --ckpt_save_dir ./checkpoints/exp3_s16_lc \
  --wandb_displayname "exp3_s16_LocalContext" \
  --output_reordername "exp3_s16_lc" \
  --slice_sizes $S16 > train_exp3_s16_lc_gpu3.log 2>&1 &
pid3=$!
sleep 3

# GPU 4: SpatialChannelLocalContext 融合 — s16
python -m parahydra_plus.train $COMMON --GPU_ID 4 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s16_sclc_fuse \
  --wandb_displayname "exp3_s16_SCLC_fuse" \
  --output_reordername "exp3_s16_sclc_fuse" \
  --slice_sizes $S16 > train_exp3_s16_sclc_fuse_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: SpatialChannelLocalContext 拼接 — s16
python -m parahydra_plus.train $COMMON --GPU_ID 5 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map False --sc_concat_mode True \
  --ckpt_save_dir ./checkpoints/exp3_s16_sclc_concat \
  --wandb_displayname "exp3_s16_SCLC_concat" \
  --output_reordername "exp3_s16_sclc_concat" \
  --slice_sizes $S16 > train_exp3_s16_sclc_concat_gpu5.log 2>&1 &
pid5=$!

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ GPU 6-7: 测试 enable_spatial_map=True (w²→w² 特征图映射)               ║
# ║ 导师建议: 空着也是空着, 顺手测了                                        ║
# ║ 目的: 验证 spatial_map 在 channel attention 前做 w²→w² 映射是否有收益   ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# GPU 6: SCLC 融合 + spatial_map — s32
python -m parahydra_plus.train $COMMON --GPU_ID 6 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map True --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s32_sclc_fuse_smap \
  --wandb_displayname "exp3_s32_SCLC_fuse_spatialMap" \
  --output_reordername "exp3_s32_sclc_fuse_smap" \
  --slice_sizes $S32 > train_exp3_s32_sclc_fuse_smap_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: SCLC 融合 + spatial_map — s16
python -m parahydra_plus.train $COMMON --GPU_ID 7 \
  --local_context SpatialChannelLocalContext \
  --enable_spatial_map True --sc_concat_mode False \
  --ckpt_save_dir ./checkpoints/exp3_s16_sclc_fuse_smap \
  --wandb_displayname "exp3_s16_SCLC_fuse_spatialMap" \
  --output_reordername "exp3_s16_sclc_fuse_smap" \
  --slice_sizes $S16 > train_exp3_s16_sclc_fuse_smap_gpu7.log 2>&1 &
pid7=$!

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ 实验总览                                                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝
echo ""
echo "Experiment 3: Spatial Context Comparison"
echo "  固定: M=320, N=192, BS=16, ep=1200, MLIC(串行), maxnorm=1"
echo "  自变量: local_context 类型 (仅此一个变量不同)"
echo ""
echo "╔═══════╦══════╦══════════════════════════╦══════════════════════════════════╗"
echo "║  GPU  ║ 切片 ║ local_context 类型       ║ 输出通道数                       ║"
echo "╠═══════╬══════╬══════════════════════════╬══════════════════════════════════╣"
echo "║   0   ║ s32  ║ LocalContext             ║ 2C (纯空间注意力)                ║"
echo "║   1   ║ s32  ║ SCLC (融合, concat=F)    ║ 2C (空间+通道, 内部融合)         ║"
echo "║   2   ║ s32  ║ SCLC (拼接, concat=T)    ║ 4C (空间路2C + SC路2C 拼接)      ║"
echo "║   3   ║ s16  ║ LocalContext             ║ 2C (纯空间注意力)                ║"
echo "║   4   ║ s16  ║ SCLC (融合, concat=F)    ║ 2C (空间+通道, 内部融合)         ║"
echo "║   5   ║ s16  ║ SCLC (拼接, concat=T)    ║ 4C (空间路2C + SC路2C 拼接)      ║"
echo "║   6   ║ s32  ║ SCLC (融合+spatialMap)   ║ 2C (空间+通道, w²→w²映射)        ║"
echo "║   7   ║ s16  ║ SCLC (融合+spatialMap)   ║ 2C (空间+通道, w²→w²映射)        ║"
echo "╚═══════╩══════╩══════════════════════════╩══════════════════════════════════╝"
echo ""
echo "PIDs: $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7"
echo ""
echo "核心对比:"
echo "  1. LC vs SCLC(融合): 加入通道注意力是否有收益？"
echo "  2. SCLC(融合) vs SCLC(拼接): 内部融合 vs 拼接双路，哪种更优？"
echo "  3. s32 vs s16: 结论是否在不同切片数下一致？"
echo "  4. SCLC(融合) vs SCLC(融合+spatialMap): w²→w² 映射是否有收益？"
echo ""

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "Experiment 3: All 8 jobs finished."
