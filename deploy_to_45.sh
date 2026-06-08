#!/bin/bash
# 部署代码到 TsinghuaAIR-didi-02
set -eo pipefail

REMOTE_HOST="TsinghuaAIR-didi-02_jump_win"
REMOTE_DIR="/home/zhanght2504/zhanght2504_didi2/runspace_xj2"
TAR_NAME="parahydra_plus_deploy.tar.gz"

echo "=== Step 1: 压缩代码 ==="
cd /d/para
tar czf "/tmp/$TAR_NAME" \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='checkpoints' \
  --exclude='*.log' \
  --exclude='.git' \
  --exclude='*.tar.gz' \
  parahydra_plus

echo "=== Step 2: 在远程主机创建目录 ==="
ssh "$REMOTE_HOST" "mkdir -p $REMOTE_DIR"

echo "=== Step 3: 上传压缩包 ==="
scp "/tmp/$TAR_NAME" "$REMOTE_HOST:$REMOTE_DIR/"

echo "=== Step 4: 远程解压 ==="
ssh "$REMOTE_HOST" "cd $REMOTE_DIR && tar xzf $TAR_NAME && rm $TAR_NAME"

echo "=== 部署完成 ==="
echo "代码位置: $REMOTE_HOST:$REMOTE_DIR/parahydra_plus/"
