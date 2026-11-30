"""Render aggregate development charts in the isolated Matplotlib environment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    stem=args.run_id.upper().replace("-","_")
    result=json.loads((ROOT/"reports"/args.run_id/(stem+"_ANALYSIS.json")).read_text())
    config=result["config"]
    state=json.loads((ROOT/config["output"]/"trainer_state.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold"})
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(left=.075,right=.98,bottom=.15,top=.87,wspace=.22,hspace=.38)
    baseline_color,selected_color="#8d9aa9","#087f8c"
    x=np.arange(3)
    groups=("overall","language_group:ur","language_group:en")
    for axis,metric in zip(axes[0],("wer","cer")):
        before=[100*result["relative_comparisons"][group]["baseline"]["normalized"][metric]["rate"] for group in groups]
        after=[100*result["relative_comparisons"][group]["selected"]["normalized"][metric]["rate"] for group in groups]
        for offset,values,color,label in ((-.18,before,baseline_color,"Pretrained"),(.18,after,selected_color,"Selected checkpoint 350")):
            bars=axis.bar(x+offset,values,width=.35,color=color,label=label)
            axis.bar_label(bars,labels=[f"{value:.2f}" for value in values],padding=4,fontsize=9)
        axis.set_xticks(x,["Overall","Urdu","English"])
        axis.set_ylabel(metric.upper()+" (%)")
        axis.set_title("Normalized "+metric.upper()+" on the same 660 development clips")
        axis.set_ylim(0,max(before+after)*1.25)
        axis.grid(axis="y",alpha=.18)
        axis.set_axisbelow(True)
        axis.legend(loc="upper right",frameon=False,fontsize=9)
    evaluations=result["evaluations"]
    steps=[row["step"] for row in evaluations]
    wers=[100*row["eval_wer"] for row in evaluations]
    axis=axes[1,0]
    axis.plot(steps,wers,"o-",color=selected_color,linewidth=2)
    best=result["best_step"]
    axis.axvline(best,color="#c87818",linestyle="--",alpha=.8)
    axis.scatter([best],[100*result["best_development_wer"]],s=110,color="#c87818",zorder=4)
    axis.annotate(f"Best: step {best}, {100*result['best_development_wer']:.2f}%",xy=(best,100*result["best_development_wer"]),
                  xytext=(205,20.4),arrowprops={"arrowstyle":"->","color":"#c87818"},fontsize=10)
    axis.set(title="Development WER stopped improving after step 350",xlabel="Optimizer step",ylabel="Normalized WER (%)")
    axis.grid(alpha=.18)
    axis=axes[1,1]
    logs=[row for row in state["log_history"] if "loss" in row]
    smooth=[sum(row["loss"] for row in logs[max(0,i-49):i+1])/len(logs[max(0,i-49):i+1]) for i in range(len(logs))]
    axis.plot([row["step"] for row in logs],smooth,color="#8d9aa9",linewidth=2,label="Training loss: trailing 50-step mean")
    axis.plot(steps,[row["eval_loss"] for row in evaluations],"o-",color=selected_color,label="Development loss")
    axis.axvline(best,color="#c87818",linestyle="--",alpha=.8)
    axis.set(title="Lower loss did not guarantee lower transcription WER",xlabel="Optimizer step",ylabel="Cross-entropy loss")
    axis.grid(alpha=.18)
    axis.legend(frameon=False,fontsize=9)
    for axis in axes.flat:
        axis.title.set_fontsize(11)
    fig.suptitle("Whisper Small | FLEURS Urdu and English | Clean run 002",fontsize=16,fontweight="bold",y=.98)
    fig.supxlabel("Bars use standalone scoring; the checkpoint curve uses Trainer scoring (three word edits differ).\nDevelopment only: 267 Urdu + 393 English clips. Final test split remains unevaluated.",fontsize=9,y=.025)
    for extension in ("png","svg"):
        path=ROOT/"reports"/args.run_id/(stem+"_PERFORMANCE."+extension)
        fig.savefig(path,dpi=180,facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
