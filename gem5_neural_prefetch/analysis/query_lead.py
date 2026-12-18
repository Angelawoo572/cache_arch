"""Does the neural choice beat the best constant from the early lead screen?

Keep all gate work, fitted weights, field choice and walk storage in place.
This measures only the consequences of overriding the chosen lead.
"""
from query_plan import SEEDS, OUT, plans, read

if __name__=="__main__":
    rows=read(OUT/"screen.csv")
    shape,=[r for r in rows if int(r["chosen"])]
    static=max((r for r in rows if int(r["force"])>=0),key=lambda r:float(r["ipc_vs_old_pct"]))
    plan=tuple(int(shape[k]) for k in ("depth","rows","walks","cap"))+(int(static["force"]),)
    print("Constant comparison from early windows",plan)
    plans({"q_lead":("cross",plan)},SEEDS)
