import argparse
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

try:
    import pandas as pd
except ImportError:
    raise SystemExit("请先安装pandas：pip install pandas")

_backends = ["matplotlib", "plotly"]


def parse_excel_file(filepath, metric, sheet=0, allow_multi_model=False, data_name=None):
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Excel文件不存在：{filepath}")

    df = pd.read_excel(filepath, sheet_name=sheet, engine="openpyxl").dropna(how="all")

    required_cols = ["model", "num_camera", "bpp", "data_name"]
    metric_col_map = {"psnr": "psnr_db", "ms-ssim": "ms_ssim_db"}
    if metric not in metric_col_map:
        raise ValueError(f"不支持的指标：{metric}")
    required_cols.append(metric_col_map[metric])

    if data_name is not None:
        df = df[df["data_name"] == data_name]
        if df.empty:
            return None

    df = df.dropna(subset=required_cols)
    df["bpp"] = pd.to_numeric(df["bpp"], errors="coerce")
    df[metric_col_map[metric]] = pd.to_numeric(df[metric_col_map[metric]], errors="coerce")
    df = df.dropna(subset=required_cols)
    if df.empty:
        return None

    model_str = "+".join(df["model"].unique())
    xs = df["bpp"].tolist()
    ys = df[metric_col_map[metric]].tolist()
    # if metric == "ms-ssim":
    #     ys = -10 * np.log10(1 - np.array(ys)).tolist()

    return {"name": model_str, "xs": xs, "ys": ys}


# ---------------------- 绘图逻辑 ----------------------
# ---------------------- 绘图逻辑 ----------------------
def matplotlib_plt(scatters, title, ylabel, output_file, limits=None, show=False, figsize=None):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=figsize or (12, 8))  # 🔹默认图更大一些

    para_color = "#F61C1C"
    markers = ["o", "^", "v", "D", "s", "p", "*", "h", "H", "d", "P", "X"]

    other_idx = 0
    for sc in scatters:
        if sc["name"] == "ParaHydra":
            ax.plot(
                sc["xs"], sc["ys"],
                marker="s", markersize=10, linestyle="-",
                linewidth=4.5, color=para_color, label=sc["name"],
                markeredgecolor="black", markeredgewidth=2
            )
        else:
            marker = markers[other_idx % len(markers)]
            other_idx += 1
            ax.plot(
                sc["xs"], sc["ys"],
                marker=marker, markersize=8, linestyle="--",
                linewidth=2.2, label=sc["name"], alpha=0.9
            )

    ax.set_xlabel("bits per pixel (bpp)", fontsize=20, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=20, fontweight="bold")
    if limits:
        ax.axis(limits)

    # 🔹 图例字体稍微调小，间距紧凑一点
    legend = ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=14,        # 从 16 → 14
        handlelength=1.5,   # 缩短图例线条长度
        labelspacing=0.4,   # 减小图例行间距
        borderpad=0.4       # 减小边框内边距
    )
    for text in legend.get_texts():
        if text.get_text() == "ParaHydra":
            text.set_fontweight("bold")
            text.set_color(para_color)

    if title:
        ax.set_title(title, fontsize=22, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")

    ax.tick_params(axis="both", which="major", width=2, length=8, labelsize=18)
    ax.tick_params(axis="both", which="minor", width=1.5, length=5, labelsize=14)

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

    ax.grid(True, which="major", linestyle="-", linewidth=1.2, alpha=0.75)
    ax.grid(True, which="minor", linestyle="--", linewidth=1, alpha=0.6)

    plt.tight_layout()
    if show:
        plt.show()

    if not output_file:
        output_file = "rd_curve.pdf"
    suffix = Path(output_file).suffix.lower()
    if suffix == ".pdf":
        fig.savefig(output_file, format="pdf", bbox_inches="tight")
    else:
        fig.savefig(output_file, dpi=400, bbox_inches="tight")




def plotly_plt(scatters, title, ylabel, output_file, limits=None, show=False, figsize=None):
    import plotly.graph_objs as go
    import plotly.io as pio

    fig = go.Figure()
    for sc in scatters:
        if sc["name"] == "ParaHydra":   # ✅ 精确匹配
            fig.add_trace(go.Scatter(
                x=sc["xs"], y=sc["ys"], name=sc["name"],
                mode="lines+markers",
                line=dict(width=3.5, dash="solid", color="#F61C1C"),
                marker=dict(size=8, symbol="square", line=dict(color="black", width=1.5))
            ))
        else:
            fig.add_trace(go.Scatter(
                x=sc["xs"], y=sc["ys"], name=sc["name"],
                mode="lines+markers",
                line=dict(width=1.5, dash="dash"),
                marker=dict(size=5)
            ))

    fig.update_xaxes(title_text="Bit-rate [bpp]")
    fig.update_yaxes(title_text=ylabel)
    if limits:
        fig.update_xaxes(range=[limits[0], limits[1]])
        fig.update_yaxes(range=[limits[2], limits[3]])
    if title:
        fig.update_layout(title=title)

    filename = output_file or "rd_curve.pdf"
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        pio.write_image(fig, filename, format="pdf")
    else:
        pio.write_html(fig, file=filename, auto_open=show)


# ---------------------- 参数解析 ----------------------
def setup_args():
    parser = argparse.ArgumentParser(description="从Excel读取多个工作表绘制RD曲线")
    parser.add_argument("-f", "--excel-file", type=str, nargs="+", required=True)
    parser.add_argument("-m", "--metric", type=str, default="psnr", choices=["psnr", "ms-ssim"])
    parser.add_argument("--sheet", nargs="*", default=[0])
    parser.add_argument("--data-name", type=str, required=True)
    parser.add_argument("--allow-multi-model", action="store_true")
    parser.add_argument("-t", "--title", type=str)
    parser.add_argument("-o", "--output", type=str, help="输出路径，默认 rd_curve.pdf")
    parser.add_argument("--figsize", type=float, nargs=2, default=(9, 6))
    parser.add_argument("--axes", type=float, nargs=4)
    parser.add_argument("--backend", type=str, default=_backends[0], choices=_backends)
    parser.add_argument("--show", action="store_true")
    return parser


# ---------------------- 主函数 ----------------------
def main(argv):
    args = setup_args().parse_args(argv)
    aggregated = {}

    for excel_path in args.excel_file:
        for sheet in args.sheet:
            rv = parse_excel_file(
                filepath=excel_path,
                metric=args.metric,
                sheet=sheet,
                allow_multi_model=args.allow_multi_model,
                data_name=args.data_name,
            )
            if rv is None:
                continue
            name = rv["name"]
            aggregated.setdefault(name, {"xs": [], "ys": []})
            aggregated[name]["xs"].extend(rv["xs"])
            aggregated[name]["ys"].extend(rv["ys"])

    scatters = []
    for name, data in aggregated.items():
        if not data["xs"]:
            continue
        xs, ys = zip(*sorted(zip(data["xs"], data["ys"]), key=lambda x: x[0]))
        scatters.append({"name": name, "xs": list(xs), "ys": list(ys)})

    if not scatters:
        raise ValueError("无有效数据可绘制")

    ylabel = f"{args.metric.upper()} (dB)"
    func_map = {"matplotlib": matplotlib_plt, "plotly": plotly_plt}
    func_map[args.backend](
        scatters, args.title, ylabel, args.output, limits=args.axes, figsize=args.figsize, show=args.show
    )


if __name__ == "__main__":
    main(sys.argv[1:])
