#!/bin/bash
set -eo pipefail

echo "========== DLC run.sh start =========="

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

cd /mnt/data/zhanghaotian/runspace2

echo "Starting 8 training jobs (slice=4/16 x N=192/320 x spatial_map on/off)..."

# 公共参数（不含 N、M、slice）
DATA_PATH='/mnt/data/zhanghaotian/researchdata'
WANDB_PROJECT='20260412_AdaptiveGrad_SpatialMap_ablation'
BASE_ARGS="--epochs 800 --cuda --num_camera 3 --dir_num 3 --use_reorder --batch_size 8 --data_path $DATA_PATH --data_name wildtrack --test_batch_size 1 --user_name zht --learning_rate 1e-4 --con_decay_epoch 200 --lr_decay_factor 0.5 --warmup_steps 400 --gradient_type adaptive --adaptive_milestones 0:50,50:10,100:1,300:0.8 --adaptive_interpolation step --lambda 4096 --model_name ParaHydra_plus --use_swanlab true --use_eval true --eval_epoch 500 --decay_strategy step --num_workers 8 --wandb_project $WANDB_PROJECT --use_tqdm false --save --entropy_model MLIC --local_context SpatialChannelLocalContext"

ARGS_192="$BASE_ARGS --N 192 --M 192"
ARGS_320="$BASE_ARGS --N 320 --M 320"

# ============================================
# slice=4 组：N=192(48×4) vs N=320(80×4)
# ============================================

# GPU 0: N=192, slice=4, SCLC + spatial_map
python -m parahydra_plus.train $ARGS_192 --GPU_ID 0 \
  --enable_spatial_map True \
  --ckpt_save_dir ./checkpoints/N192_sclc_smap_slice4 \
  --wandb_displayname "N192_sclc_smap_slice4" \
  --output_reordername "N192_sclc_smap_slice4" \
  --slice_sizes 48 48 48 48 > train_N192_sclc_smap_slice4_gpu0.log 2>&1 &
pid0=$!
sleep 3

# GPU 1: N=192, slice=4, SCLC baseline
python -m parahydra_plus.train $ARGS_192 --GPU_ID 1 \
  --enable_spatial_map False \
  --ckpt_save_dir ./checkpoints/N192_sclc_nosmap_slice4 \
  --wandb_displayname "N192_sclc_nosmap_slice4" \
  --output_reordername "N192_sclc_nosmap_slice4" \
  --slice_sizes 48 48 48 48 > train_N192_sclc_nosmap_slice4_gpu1.log 2>&1 &
pid1=$!
sleep 3

# GPU 2: N=320, slice=4, SCLC + spatial_map
python -m parahydra_plus.train $ARGS_320 --GPU_ID 2 \
  --enable_spatial_map True \
  --ckpt_save_dir ./checkpoints/N320_sclc_smap_slice4 \
  --wandb_displayname "N320_sclc_smap_slice4" \
  --output_reordername "N320_sclc_smap_slice4" \
  --slice_sizes 80 80 80 80 > train_N320_sclc_smap_slice4_gpu2.log 2>&1 &
pid2=$!
sleep 3

# GPU 3: N=320, slice=4, SCLC baseline
python -m parahydra_plus.train $ARGS_320 --GPU_ID 3 \
  --enable_spatial_map False \
  --ckpt_save_dir ./checkpoints/N320_sclc_nosmap_slice4 \
  --wandb_displayname "N320_sclc_nosmap_slice4" \
  --output_reordername "N320_sclc_nosmap_slice4" \
  --slice_sizes 80 80 80 80 > train_N320_sclc_nosmap_slice4_gpu3.log 2>&1 &
pid3=$!
sleep 3

# ============================================
# slice=16 组：N=192(12×16) vs N=320(20×16)
# ============================================

# GPU 4: N=192, slice=16, SCLC + spatial_map
python -m parahydra_plus.train $ARGS_192 --GPU_ID 4 \
  --enable_spatial_map True \
  --ckpt_save_dir ./checkpoints/N192_sclc_smap_slice16 \
  --wandb_displayname "N192_sclc_smap_slice16" \
  --output_reordername "N192_sclc_smap_slice16" \
  --slice_sizes 12 12 12 12 12 12 12 12 12 12 12 12 12 12 12 12 > train_N192_sclc_smap_slice16_gpu4.log 2>&1 &
pid4=$!
sleep 3

# GPU 5: N=192, slice=16, SCLC baseline
python -m parahydra_plus.train $ARGS_192 --GPU_ID 5 \
  --enable_spatial_map False \
  --ckpt_save_dir ./checkpoints/N192_sclc_nosmap_slice16 \
  --wandb_displayname "N192_sclc_nosmap_slice16" \
  --output_reordername "N192_sclc_nosmap_slice16" \
  --slice_sizes 12 12 12 12 12 12 12 12 12 12 12 12 12 12 12 12 > train_N192_sclc_nosmap_slice16_gpu5.log 2>&1 &
pid5=$!
sleep 3

# GPU 6: N=320, slice=16, SCLC + spatial_map
python -m parahydra_plus.train $ARGS_320 --GPU_ID 6 \
  --enable_spatial_map True \
  --ckpt_save_dir ./checkpoints/N320_sclc_smap_slice16 \
  --wandb_displayname "N320_sclc_smap_slice16" \
  --output_reordername "N320_sclc_smap_slice16" \
  --slice_sizes 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 > train_N320_sclc_smap_slice16_gpu6.log 2>&1 &
pid6=$!
sleep 3

# GPU 7: N=320, slice=16, SCLC baseline
python -m parahydra_plus.train $ARGS_320 --GPU_ID 7 \
  --enable_spatial_map False \
  --ckpt_save_dir ./checkpoints/N320_sclc_nosmap_slice16 \
  --wandb_displayname "N320_sclc_nosmap_slice16" \
  --output_reordername "N320_sclc_nosmap_slice16" \
  --slice_sizes 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 > train_N320_sclc_nosmap_slice16_gpu7.log 2>&1 &
pid7=$!

# ============================================
# 等待所有进程完成
# ============================================
echo ""
echo "Started 8 experiments (adaptive grad: 0:50->100:20->200:5->300:1):"
echo "--- slice=4 ---"
echo "GPU0 PID: $pid0 (N192 SCLC+smap  48x4)"
echo "GPU1 PID: $pid1 (N192 SCLC       48x4)"
echo "GPU2 PID: $pid2 (N320 SCLC+smap  80x4)"
echo "GPU3 PID: $pid3 (N320 SCLC       80x4)"
echo "--- slice=16 ---"
echo "GPU4 PID: $pid4 (N192 SCLC+smap  12x16)"
echo "GPU5 PID: $pid5 (N192 SCLC       12x16)"
echo "GPU6 PID: $pid6 (N320 SCLC+smap  20x16)"
echo "GPU7 PID: $pid7 (N320 SCLC       20x16)"
echo ""

wait $pid0 $pid1 $pid2 $pid3 $pid4 $pid5 $pid6 $pid7

echo "All 8 training jobs finished."
