"""Draw the measured architecture. No training labels feed inference."""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from tline_priority import choice
from tline_figures import canvas, text, band, save, JADE, BLUE, INK, PALE, GRAY, MUTE, RULE


def draw():
    fig, ax=canvas(13.5,8.8)

    def box(x,y,w,h,title,lines,c=INK,fill=GRAY):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=.075",
                                    facecolor=fill,edgecolor=RULE,linewidth=.9))
        text(ax,x+.17,y+.26,title,11,c,True)
        for j,label in enumerate(lines):
            text(ax,x+.17,y+.55+.214*j,label,9.1,INK)

    def arrow(x,y,z,t,c=MUTE):
        ax.add_patch(FancyArrowPatch((x,y),(z,t),color=c,arrowstyle="-|>",mutation_scale=12,lw=1.25))

    text(ax,.4,.4,"Can A predict the next lines before a pointer returns?",19,INK,True)
    text(ax,.42,.82,"Two kinds of memory in A    /    A saved route names the lines. A streaming neural network decides which ones to send.",10,MUTE)
    band(ax,.42,1.13,12.62,.015,RULE)
    text(ax,.43,1.48,"NEW IN A     /     HISTORY OF ACCESSES",10,JADE,True)
    text(ax,9.15,1.48,"EXISTING PATHS",10,BLUE,True)
    green="#E7F5F1"
    box(.43,1.8,3.74,1.24,"Write at retirement",["Record a new line visit and service time.",
        "Check returned values for a pointer","to the next observed line."],JADE,green)
    box(4.77,1.8,3.74,1.24,"Read at an L1 miss",["Use the load PC tag and virtual line.",
        f"Skip inference with {choice()} or more","active key walks. Use published rows."],JADE,green)
    for x in (2.3,6.64):
        arrow(x,3.05,x,3.47,JADE)
    box(.43,3.52,8.08,.97,"Long reuse    /    512 rows with four observed successors per row",
        ["Remember lines at visits +2, +3, +4 and +5. These can be anywhere in memory.",
         "Favor paths with pointer evidence. Resolve ties by a stable hash of the PC tag and line."],JADE,green)
    arrow(4.47,4.52,4.47,4.92,JADE)
    box(.43,4.97,3.74,1.36,"State over accepted matches",["16 features per event and two past links.",
        "Self-attention, cross-attention, TCN,","GRU, LSTM, temporal GNN or MLP.",
        "One encoder per run."],JADE,green)
    arrow(4.2,5.65,4.74,5.65,JADE)
    box(4.77,4.97,3.74,1.36,"One score for each line",["Eight features per candidate.",
        "Apply a shared readout and cutoff.","Drop duplicate lines. Propose up to","four requests in score order."],JADE,green)
    box(9.15,1.8,3.88,1.24,"Fast stays on",["Stride and SPP keep predicting.","Fast can operate even when neither","learned path issues a request."],BLUE,PALE)
    box(9.15,3.45,3.88,1.24,"A keeps the prior mechanisms",["The existing gates, temporal jumps,",
        "future keys, pointer walks and subtree","entries run with their original weights."],BLUE,PALE)
    box(9.15,5.1,3.88,1.23,"Gate B and B stay fixed",["Predict a producer and read it early.",
        "Use returned values to form the","addresses of dependent consumers."],BLUE,PALE)
    arrow(6.64,6.37,6.64,6.84,JADE)
    arrow(11.1,6.37,11.1,6.84,BLUE)
    box(.43,6.89,12.6,.96,"Shared resources for learned requests    /    L2 destination",
        ["All learned paths pay for inference on the shared 32-MAC engine. Address translation, queue limits and memory service affect arrival time.",
         "Fast uses its own predictors. The combined execution determines whether a load actually waits less."],INK,GRAY)
    text(ax,.44,8.25,"Training only",9.5,INK,True)
    text(ax,1.69,8.25,"Future demand time, Fast outcomes and ROB wait can supervise training. Only earlier observations update the running predictor.",9,MUTE)
    save(fig,"architecture")


if __name__=="__main__":
    draw()
