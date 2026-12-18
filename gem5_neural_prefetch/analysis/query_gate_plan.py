"""Keep the selected pointer network and schedule. Change gate images only."""
from query_runs import SEEDS, OUT, publish

if __name__=="__main__":
    for seed in SEEDS:
        where=OUT/"plans"/str(seed)
        cfg=(where/"q_cross.txt").read_text()
        assert cfg.count("/gate.txt")==1
        publish(where/"q_unique.txt",cfg.replace("/gate.txt","/unique.txt"))
