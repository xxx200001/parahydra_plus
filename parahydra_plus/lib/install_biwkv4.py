#!/usr/bin/env python3
"""
BiWKV4 预编译模块安装脚本

功能：
1. 编译并安装 BiWKV4 CUDA 扩展到当前激活的 conda 环境
2. 配置环境变量
3. 修改代码使用预编译模块

使用方法：
    python install_biwkv4.py --project-dir /path/to/parahydra_plus-main3
    python install_biwkv4.py -p /path/to/parahydra_plus-main3
    python install_biwkv4.py  # 使用默认路径

"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


class Colors:
    """终端颜色"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def print_step(step_num, message):
    """打印步骤信息"""
    print(f"\n{Colors.BLUE}{Colors.BOLD}{'='*60}{Colors.RESET}")
    print(f"{Colors.BLUE}{Colors.BOLD}步骤 {step_num}: {message}{Colors.RESET}")
    print(f"{Colors.BLUE}{Colors.BOLD}{'='*60}{Colors.RESET}\n")


def print_success(message):
    """打印成功信息"""
    print(f"{Colors.GREEN}✅ {message}{Colors.RESET}")


def print_error(message):
    """打印错误信息"""
    print(f"{Colors.RED}❌ {message}{Colors.RESET}")


def print_warning(message):
    """打印警告信息"""
    print(f"{Colors.YELLOW}⚠️  {message}{Colors.RESET}")


def run_command(cmd, shell=True, check=True, cwd=None):
    """执行命令并返回结果"""
    try:
        result = subprocess.run(
            cmd,
            shell=shell,
            check=check,
            cwd=cwd,
            capture_output=True,
            text=True
        )
        return result.returncode == 0, result.stdout, result.stderr
    except subprocess.CalledProcessError as e:
        return False, e.stdout, e.stderr


def check_cuda_sources(models_dir):
    """检查 CUDA 源码文件是否存在"""
    print_step(1, "检查 CUDA 源码文件")

    cuda_dir = models_dir / "cuda"
    cpp_file = cuda_dir / "biwkv4_op_new.cpp"
    cu_file = cuda_dir / "biwkv4_cuda_new.cu"

    if not cpp_file.exists():
        print_error(f"找不到文件: {cpp_file}")
        return False

    if not cu_file.exists():
        print_error(f"找不到文件: {cu_file}")
        return False

    print_success(f"找到 C++ 文件: {cpp_file}")
    print_success(f"找到 CUDA 文件: {cu_file}")
    return True


def create_setup_py(models_dir):
    """创建 setup.py 文件"""
    print_step(2, "创建 setup.py")

    setup_content = """from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

current_dir = os.path.dirname(os.path.abspath(__file__))

setup(
    name='biwkv4',
    ext_modules=[
        CUDAExtension(
            name='biwkv4',
            sources=[
                os.path.join(current_dir, 'cuda/biwkv4_op_new.cpp'),
                os.path.join(current_dir, 'cuda/biwkv4_cuda_new.cu'),
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': [
                    '-res-usage',
                    '--maxrregcount', '60',
                    '--use_fast_math',
                    '-O3',
                    '-Xptxas', '-O3',
                    # 自动检测 GPU 架构，兼容所有 CUDA GPU
                    # 如需手动指定，取消下面注释：
                    # '-gencode', 'arch=compute_80,code=sm_80',  # A30/A100
                    # '-gencode', 'arch=compute_86,code=sm_86',  # RTX A6000/3090
                    # '-gencode', 'arch=compute_89,code=sm_89',  # L20
                ]
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
"""

    setup_file = models_dir / "setup_biwkv.py"
    try:
        with open(setup_file, 'w') as f:
            f.write(setup_content)
        print_success(f"创建 setup.py: {setup_file}")
        return True
    except Exception as e:
        print_error(f"创建 setup.py 失败: {e}")
        return False


def install_module(models_dir):
    """编译并安装 BiWKV4 模块"""
    print_step(3, "编译并安装 BiWKV4 模块（需要几分钟）")

    print("开始编译...")
    success, stdout, stderr = run_command(
        "python setup_biwkv.py install",
        cwd=str(models_dir)
    )

    if success:
        print_success("BiWKV4 模块安装成功")
        return True
    else:
        print_error("安装失败")
        print(f"错误信息:\n{stderr}")
        return False


def configure_env_vars(conda_env_path):
    """配置环境变量"""
    print_step(4, "配置环境变量")

    activate_dir = conda_env_path / "etc" / "conda" / "activate.d"
    activate_dir.mkdir(parents=True, exist_ok=True)

    env_script = activate_dir / "env_vars.sh"
    env_content = """#!/bin/sh
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/torch/lib:$LD_LIBRARY_PATH
"""

    try:
        with open(env_script, 'w') as f:
            f.write(env_content)
        os.chmod(env_script, 0o755)
        print_success(f"环境变量配置文件已创建: {env_script}")
        return True
    except Exception as e:
        print_error(f"配置环境变量失败: {e}")
        return False


def verify_installation(conda_env_name):
    """验证模块安装"""
    print_step(5, "验证 BiWKV4 模块")

    success, stdout, stderr = run_command(
        "python -c \"import biwkv4; print('BiWKV4 模块导入成功')\""
    )

    if success:
        print_success(stdout.strip())
        return True
    else:
        print_error("模块导入失败")
        print_warning("请确保已重新激活 conda 环境:")
        print("  conda deactivate")
        print(f"  conda activate {conda_env_name}")
        return False


def modify_biwkv_py(models_dir):
    """修改 BiWKV.py 使用预编译模块"""
    print_step(6, "修改 BiWKV.py")

    biwkv_file = models_dir / "BiWKV.py"
    backup_file = models_dir / "BiWKV.py.bak"

    # 备份原文件
    if biwkv_file.exists():
        try:
            import shutil
            shutil.copy2(biwkv_file, backup_file)
            print_success(f"已备份原文件: {backup_file}")
        except Exception as e:
            print_error(f"备份文件失败: {e}")
            return False
    else:
        print_error(f"找不到文件: {biwkv_file}")
        return False

    # 读取原文件
    try:
        with open(biwkv_file, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print_error(f"读取文件失败: {e}")
        return False

    # 生成新内容
    new_content = """import os
import torch
import biwkv4  # 使用预编译模块

def load_biwkv4():
    \"\"\"直接返回预编译的 biwkv4 模块\"\"\"
    return biwkv4

"""

    # 找到 class BiWKV4 的位置
    class_start = content.find('class BiWKV4')
    if class_start == -1:
        print_error("未找到 'class BiWKV4'，请手动检查文件")
        return False

    new_content += content[class_start:]

    # 写入新内容
    try:
        with open(biwkv_file, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print_success("BiWKV.py 修改完成")

        # 显示修改后的前几行
        print("\n修改后的文件头部:")
        print("-" * 60)
        lines = new_content.split('\n')[:10]
        for i, line in enumerate(lines, 1):
            print(f"{i:2d}: {line}")
        print("-" * 60)

        return True
    except Exception as e:
        print_error(f"写入文件失败: {e}")
        return False


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='BiWKV4 预编译模块安装脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python install_biwkv4.py --project-dir /home/user/parahydra_plus-main3
  python install_biwkv4.py -p /home/user/parahydra_plus-main3
  python install_biwkv4.py  # 使用默认路径
        """
    )

    parser.add_argument(
        '-p', '--project_dir',
        type=str,
        default='/home/zhanght2504/zhanght2504_didi2/runspace_xj/parahydra_plus-main3',
        help='项目根目录路径 (默认: parahydra_plus-main3)'
    )

    parser.add_argument(
        '--skip_install',
        action='store_true',
        help='跳过编译安装步骤（仅修改代码）'
    )

    args = parser.parse_args()

    # 获取当前激活的 Conda 环境
    conda_prefix = os.environ.get('CONDA_PREFIX')
    conda_env_name = os.environ.get('CONDA_DEFAULT_ENV', '未知环境')

    if not conda_prefix:
        print_error("未检测到激活的 Conda 环境 (未找到 CONDA_PREFIX 环境变量)。")
        print("请先激活您的 Conda 环境，例如: conda activate your_env")
        sys.exit(1)

    # 转换为 Path 对象
    project_dir = Path(args.project_dir).expanduser().resolve()
    models_dir = project_dir / "parahydra_plus" / "models"
    conda_env_path = Path(conda_prefix).resolve()

    print(f"\n{Colors.BOLD}BiWKV4 预编译模块安装脚本{Colors.RESET}")
    print(f"{Colors.BOLD}{'='*60}{Colors.RESET}\n")
    print(f"项目目录: {project_dir}")
    print(f"Models 目录: {models_dir}")
    print(f"Conda 环境: {conda_env_path} (环境名: {conda_env_name})")
    print()

    # 检查目录是否存在
    if not models_dir.exists():
        print_error(f"Models 目录不存在: {models_dir}")
        print_warning("请检查项目路径是否正确")
        sys.exit(1)

    # 步骤 1: 检查 CUDA 源码
    if not check_cuda_sources(models_dir):
        sys.exit(1)

    if not args.skip_install:
        # 步骤 2: 创建 setup.py
        if not create_setup_py(models_dir):
            sys.exit(1)

        # 步骤 3: 编译安装
        if not install_module(models_dir):
            sys.exit(1)

        # 步骤 4: 配置环境变量
        if not configure_env_vars(conda_env_path):
            print_warning("环境变量配置失败，但可以手动配置")

        # 步骤 5: 验证安装
        if not verify_installation(conda_env_name):
            print_warning("验证失败，请重新激活环境后再试")

    # 步骤 6: 修改 BiWKV.py
    if not modify_biwkv_py(models_dir):
        sys.exit(1)

    # 完成
    print(f"\n{Colors.GREEN}{Colors.BOLD}{'='*60}{Colors.RESET}")
    print(f"{Colors.GREEN}{Colors.BOLD}✅ 所有步骤完成！{Colors.RESET}")
    print(f"{Colors.GREEN}{Colors.BOLD}{'='*60}{Colors.RESET}\n")

    print("现在运行训练脚本应该不会再看到编译信息了")
    print("启动时间将从分钟级降低到秒级\n")

    if not args.skip_install:
        print(f"{Colors.YELLOW}重要提示:{Colors.RESET}")
        print("1. 请重新激活 conda 环境以加载环境变量:")
        print("   conda deactivate")
        print(f"   conda activate {conda_env_name}")
        print()

    print("如需恢复原文件，执行:")
    print(f"   cp {models_dir}/BiWKV.py.bak {models_dir}/BiWKV.py")
    print()


if __name__ == "__main__":
    main()