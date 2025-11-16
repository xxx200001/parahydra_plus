import argparse
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

_backends = ["matplotlib", "plotly"]

# ---------------------- 读取 Excel 数据 ----------------------
def parse_runtime_excel(filepath, sheet=0):
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Excel文件不存在：{filepath}")

    df = pd.read_excel(filepath, sheet_name=sheet, engine="openpyxl").dropna(how="all")

    required_cols = ["model_name", "num_camera", "compress_time(s)", "decompress_time(s)"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Excel中缺少必要列：{col}")

    # 类型转换
    df["num_camera"] = pd.to_numeric(df["num_camera"], errors="coerce")
    df["compress_time(s)"] = pd.to_numeric(df["compress_time(s)"], errors="coerce")
    df["decompress_time(s)"] = pd.to_numeric(df["decompress_time(s)"], errors="coerce")
    df = df.dropna(subset=required_cols)

    # 按模型名和视点数排序
    df = df.sort_values(by=["model_name", "num_camera"]).reset_index(drop=True)
    return df


# ---------------------- Matplotlib 绘图 ----------------------
def matplotlib_plot(df, time_type, title, output_file, figsize=(9, 6), show=False):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=figsize)

    para_color = "#F61C1C"
    markers = ["o", "^", "v", "D", "s", "p", "*", "h", "H", "d", "P", "X"]

    for i, (model, sub_df) in enumerate(df.groupby("model_name")):
        xs = sub_df["num_camera"]
        ys = sub_df[time_type]
        if model == "ParaHydra":
            ax.plot(
                xs, ys, marker="s", markersize=10, linestyle="-",
                linewidth=4.5, color=para_color, label=model,
                markeredgecolor="black", markeredgewidth=2
            )
        else:
            marker = markers[i % len(markers)]
            ax.plot(
                xs, ys, marker=marker, markersize=8, linestyle="--",
                linewidth=2.2, label=model, alpha=0.9
            )

    ax.set_xlabel("Number of View", fontsize=20, fontweight="bold")
    if time_type.startswith("compress"):
        ylabel = "Encoding Time (s)"
    else:
        ylabel = "Decoding Time (s)"
    ax.set_ylabel(ylabel, fontsize=20, fontweight="bold")

    # ✅ 设置横坐标为整数且间距为 1
    x_min, x_max = int(df["num_camera"].min()), int(df["num_camera"].max())
    ax.set_xticks(range(x_min, x_max + 1, 1))

    ax.tick_params(axis="both", which="major", width=2, length=8, labelsize=18)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

    legend = ax.legend(
        loc="upper left", fontsize=14, frameon=True,
        handlelength=1.5, labelspacing=0.4, borderpad=0.4
    )
    for text in legend.get_texts():
        if text.get_text() == "ParaHydra":
            text.set_fontweight("bold")
            text.set_color(para_color)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    ax.grid(True, linestyle="--", linewidth=1, alpha=0.7)
    ax.set_title(title, fontsize=22, fontweight="bold")
    plt.tight_layout()

    suffix = Path(output_file).suffix.lower()
    if suffix == "":
        output_file += ".pdf"
        suffix = ".pdf"

    if suffix == ".pdf":
        fig.savefig(output_file, format="pdf", bbox_inches="tight")
    else:
        fig.savefig(output_file, dpi=400, bbox_inches="tight")

    if show:
        plt.show()

    print(f"✅ 图表已保存: {output_file}")


# ---------------------- Plotly 绘图 ----------------------
def plotly_plot(df, time_type, title, output_file, show=False):
    import plotly.graph_objs as go
    import plotly.io as pio

    fig = go.Figure()
    for model, sub_df in df.groupby("model_name"):
        xs = sub_df["num_camera"]
        ys = sub_df[time_type]
        if model == "ParaHydra":
            fig.add_trace(go.Scatter(
                x=xs, y=ys, name=model,
                mode="lines+markers",
                line=dict(width=3.5, dash="solid", color="#F61C1C"),
                marker=dict(size=8, symbol="square", line=dict(color="black", width=1.5))
            ))
        else:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, name=model,
                mode="lines+markers",
                line=dict(width=1.5, dash="dash"),
                marker=dict(size=6)
            ))

    ylabel = "Encoding Time (s)" if "compress" in time_type else "Decoding Time (s)"
    fig.update_layout(
        title=title,
        xaxis_title="Number of Cameras",
        yaxis_title=ylabel,
        template="plotly_white",
    )

    suffix = Path(output_file).suffix.lower()
    if suffix == ".pdf":
        pio.write_image(fig, output_file, format="pdf")
    else:
        pio.write_html(fig, file=output_file, auto_open=show)

    print(f"✅ 图表已保存: {output_file}")


# ---------------------- 参数解析 ----------------------
def setup_args():
    parser = argparse.ArgumentParser(description="绘制模型的编解码时间曲线")
    parser.add_argument("-f", "--excel-file", type=str, required=True, help="Excel文件路径")
    parser.add_argument("--sheet", type=str, default="runtime_wildtrack", help="工作表名称")
    parser.add_argument("--backend", type=str, default=_backends[0], choices=_backends)
    parser.add_argument("--figsize", type=float, nargs=2, default=(9, 6))
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--outdir", type=str, default=".", help="输出文件夹")
    return parser


# ---------------------- 主函数 ----------------------
def main(argv):
    args = setup_args().parse_args(argv)
    df = parse_runtime_excel(args.excel_file, sheet=args.sheet)

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    funcs = {"matplotlib": matplotlib_plot, "plotly": plotly_plot}

    # 编码时间
    encode_out = outdir / "encode_time_curve.pdf"
    funcs[args.backend](df, "compress_time(s)", "Encoding Time vs Views",
                        str(encode_out), figsize=args.figsize, show=args.show)

    # 解码时间
    decode_out = outdir / "decode_time_curve.pdf"
    funcs[args.backend](df, "decompress_time(s)", "Decoding Time vs Views",
                        str(decode_out), figsize=args.figsize, show=args.show)


if __name__ == "__main__":
    main(sys.argv[1:])
