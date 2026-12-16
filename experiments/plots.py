"""Chinese, slide-sized figures from the regenerated metrics table."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

COLORS = ["#967039","#4879B9","#263D65","#008574"]
NAMES = ["Greedy","LP","ILP","改进 ILP"]
ORDER = ["greedy","lp","ilp","improved_ilp"]
INK = "#162F4A"
available = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ["Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei",
                         "PingFang SC","SimHei","Source Han Sans CN"] if f in available),None)
if font:
    plt.rcParams["font.family"] = font
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#D7E0E8","axes.labelcolor":INK,"text.color":INK,
    "xtick.color":INK,"ytick.color":INK,"font.size":13,"pdf.fonttype":42,
    "axes.unicode_minus":False})


def page(title,note,rows=1,cols=1):
    fig, axes = plt.subplots(rows,cols,figsize=(12.8,7.2),squeeze=False)
    fig.subplots_adjust(left=.09,right=.96,bottom=.15,top=.78,wspace=.3,hspace=.5)
    fig.text(.06,.90,title,fontsize=23,weight="bold")
    fig.text(.06,.835,note,fontsize=13,color="#476484")
    fig.text(.06,.038,"CampusMealOptimizer     /     模拟菜品与价格     ·     课程实验",fontsize=10,color="#597189")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E0E7EE",lw=.8)
        ax.tick_params(length=0,pad=6)
    return fig,axes.ravel()


def save(fig,out,name):
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    files = []
    for ext in ("png","pdf"):
        file = out/f"{name}.{ext}"
        fig.savefig(file,dpi=200)
        files.append(file)
    plt.close(fig)
    return files


def bars(ax,df,key,label,labels=NAMES,fmt=".2f",factor=1):
    y = df[key].to_numpy(float)*factor
    sd = df[key+"_sd"].fillna(0).to_numpy(float)*factor if key+"_sd" in df else np.zeros(len(df))
    ax.bar(range(len(y)),y,width=.59,color=COLORS,yerr=sd,capsize=5,ecolor=INK)
    high = max(np.nanmax(y+sd,initial=0),.001)
    for i,(v,s) in enumerate(zip(y,sd)):
        ax.text(i,(v+s if np.isfinite(v) else 0)+high*.04,
                format(v,fmt) if np.isfinite(v) else "无解",ha="center",fontsize=14)
    ax.set_ylim(0,high*1.22)
    ax.set_xticks(range(len(y)),labels)
    ax.set_ylabel(label)


def plot_comparison(summary,out_dir):
    df = summary[summary.group=="comparison"].set_index("method").loc[ORDER]
    files = []
    sample = "配对价格扰动   ·   各方法有效样本 " + " / ".join(
        f"{int(k)}例" for k in df.feasible_n) + f"   ·   每组共 {int(df.n.iloc[0])} 例"
    for stem,title,key,label,fmt,factor in [
        ("01_cost","四种算法的日均成本","cost_yuan","成本（元 / 天）",".2f",1),
        ("02_runtime","建模与求解用时","runtime_s","耗时（毫秒）",".1f",1000),
        ("03_diversity","每日不同菜品数","distinct_foods","菜品数（种）",".1f",1),
        ("04_penalty","偏好惩罚越低，菜单越符合设定偏好","preference_penalty","偏好惩罚 P",".4f",1)]:
        fig,(ax,) = page(title,sample)
        bars(ax,df,key,label,fmt=fmt,factor=factor)
        if key=="distinct_foods":
            ax.axhline(6,color="#BA5731",linestyle="--")
        fig.text(.53,.038,"均值 ± 样本标准差    ·    LP 为连续松弛"+("    ·    虚线为 6 种" if key=="distinct_foods" else ""),fontsize=10)
        files += save(fig,out_dir,stem)
    fig,axes = page("每日营养与模拟约束区间",sample+"   ·   绿色为允许区间，点为均值 ± 样本标准差",2,2)
    for ax,(key,label) in zip(axes,[("energy_kcal","能量（kcal）"),("protein_g","蛋白质（g）"),
                                    ("fat_g","脂肪（g）"),("carb_g","碳水化合物（g）")]):
        lo = (df[key]-df[key+"_above_min"]).mean()
        hi = (df[key]+df[key+"_below_max"]).mean()
        ax.axhspan(lo,hi,color="#DAF1E9")
        for i,(y,sd) in enumerate(zip(df[key],df[key+"_sd"])):
            ax.errorbar(i,y,yerr=sd,fmt="o",color=COLORS[i],capsize=5,ms=8)
        ax.set_title(f"{label}   {lo:g} – {hi:g}",fontsize=14)
        ax.set_xticks(range(4),NAMES)
        ax.set_xlim(-.5,3.5)
        ax.set_ylim(lo-.15*(hi-lo),hi+.15*(hi-lo))
    files += save(fig,out_dir,"05_nutrients")
    fig,(ax,) = page("约束通过率与求解失败率",f"每种算法 {int(df.n.iloc[0])} 例   ·   完整约束含多样性，整数性单列   ·   失败率按各模型自身要求计算")
    keys = ["base_feasible_rate","full_feasible_rate","integer_feasible_rate","executable_full_rate","failure_rate"]
    z = df[keys].values*100
    ax.grid(False)
    ax.imshow(z,cmap="Blues",vmin=0,vmax=120,aspect="auto")
    ax.set_xticks(range(5),["基础约束","完整约束","整数份数","完整且整数","失败率"])
    ax.set_yticks(range(4),NAMES)
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,f"{v:.0f}%",ha="center",va="center",color="white" if v>60 else INK,fontsize=17)
    return files+save(fig,out_dir,"06_constraints")


def plot_ablation(summary,out_dir):
    df = summary[summary.group=="ablation"].set_index("value").loc[["P0D0","P1D0","P0D1","P1D1"]]
    fig,axes = page("偏好与多样性分别改变了什么？",
        f"改进 ILP   ·   每格 {int(df.n.iloc[0])} 个配对价格实例   ·   均值 ± 样本标准差   ·   开启时 λ = 0.2、最低 6 种",2,2)
    for ax,key,label,fmt,factor in zip(axes,["cost_yuan","distinct_foods","preference_penalty","runtime_s"],
        ["日成本（元）","菜品数（种）","偏好惩罚 P","耗时（毫秒）"],[".2f",".1f",".4f",".0f"],[1,1,1,1000]):
        bars(ax,df,key,label,["均关闭","仅偏好","仅多样性","均开启"],fmt,factor)
    return save(fig,out_dir,"07_ablation")


def plot_sensitivity(summary,out_dir):
    files = []
    for i,(group,title,xlabel) in enumerate([
        ("budget","预算上限","每日预算（元）"),("size","可选菜品规模","备选菜数（种）"),
        ("demand","四项营养下界","下界倍数"),("preference","偏好权重","权重 λ"),
        ("diversity","最低菜品数","多样性下限（种）")],8):
        df = summary[summary.group==group]
        if df.empty:
            continue
        n = int(df.n.iloc[0])
        note = f"每点 {n} 例   ·   实线连接样本均值，阴影为 ±1 个样本标准差   ·   无可行菜单时指标留空"
        fig,axes = page(title+"变化对配餐结果的影响",note,2,2)
        fig.subplots_adjust(top=.72,hspace=.68,bottom=.16)
        metrics = [("active_feasible_rate","可行率（%）"),("cost_yuan","成本（元）"),
                   ("preference_penalty","偏好惩罚 P"),("distinct_foods","菜品数（种）")]
        if group=="size":
            metrics[2]=("runtime_s","耗时（毫秒）")
        if group=="demand":
            metrics[3]=("energy_kcal_above_min","能量下界余量（kcal）")
        lines = []
        for method, name, color,marker in zip(ORDER,NAMES,COLORS,["s","^","D","o"]):
            d = df[df.method==method]
            if d.empty:
                continue
            lines.append(Line2D([],[],marker=marker,color=color,label=name))
            x = d.value.astype(float).to_numpy()
            for ax,(key,label) in zip(axes,metrics):
                factor = {"active_feasible_rate":100,"runtime_s":1000}.get(key,1)
                y = d[key].to_numpy(float)*factor
                ax.plot(x,y,marker=marker,color=color,lw=2,ms=6,markerfacecolor="white")
                if key+"_sd" in d:
                    sd = d[key+"_sd"].to_numpy(float)*factor
                    ax.fill_between(x,y-sd,y+sd,color=color,alpha=.10)
                else:
                    ax.set_ylim(-6,106)
                if group!="preference":
                    ax.set_xticks(x)
                ax.set_ylabel(label,fontsize=12)
                ax.set_xlabel(xlabel,fontsize=11)
                ax.tick_params(labelsize=11)
        if len(lines)>1 and df.active_feasible_rate.eq(1).all():
            axes[0].text(.5,.48,"四种算法均为 100%",ha="center",transform=axes[0].transAxes,color=INK)
        fig.legend(handles=lines,loc="upper center",bbox_to_anchor=(.5,.825),ncol=4,frameon=False)
        files += save(fig,out_dir,f"{i:02d}_{group}")
    return files


def plot_diagnostics(summary,out_dir):
    fig,axes = page("两种独立扰动下的成本与完整可执行率",
                    "每种扰动各 10 个模拟实例   ·   成本显示均值 ± 样本标准差   ·   可执行要求同时满足全部约束和整数份数",1,2)
    x = np.arange(4)
    for j,(group,label,color) in enumerate([("comparison","价格 ±10%",INK),("stability","营养 ±5%",COLORS[-1])]):
        d = summary[summary.group==group].set_index("method").loc[ORDER]
        for ax,key,title in zip(axes,["cost_yuan","executable_full_rate"],["日均成本（元）","完整可执行率（%）"]):
            values = d[key].to_numpy()*(100 if key.endswith("rate") else 1)
            sd = d[key+"_sd"] if key+"_sd" in d else None
            ax.bar(x+(j-.5)*.36,values,width=.34,yerr=sd,capsize=4,label=label,color=color)
            ax.set_xticks(x,NAMES)
            ax.set_title(title,pad=10)
            ax.set_ylim(0,125 if sd is None else 30)
    axes[0].legend(frameon=False,ncol=2,loc="upper center",fontsize=11)
    return save(fig,out_dir,"13_stability")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",required=True)
    parser.add_argument("--out",required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.input,dtype={"value":str})
    if not font:
        raise RuntimeError("Install Noto Sans CJK or Microsoft YaHei for Chinese figures.")
    for plot in (plot_comparison,plot_ablation,plot_sensitivity,plot_diagnostics):
        print(*plot(df,args.out),sep="\n")


if __name__=="__main__":
    main()
