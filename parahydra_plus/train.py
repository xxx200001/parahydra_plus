#python train_multi.py --cuda --entropy_model MLIC_new_test --epochs 40 --num_camera 3 --dir_num 2
from parahydra_plus.lib.main_logic import main_logic
from parahydra_plus.lib.set_logic import parse_args
import sys


def main(argv):
    full_command = ' '.join(sys.argv)  # 构造完整命令行字符串
    args = parse_args(argv)
    # Cache the args as a text string to save them in the output dir later
    main_logic(args = args, command_str= full_command)

if __name__ == "__main__":
    main(sys.argv[1:])