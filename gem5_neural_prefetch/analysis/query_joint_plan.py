"""Combine the independently selected field scorer and unique-credit Gate A.

The held-out programs never affect the images, thresholds or walk geometry.
"""
from query_runs import OUT, SEEDS, publish

if __name__ == "__main__":
    for seed in SEEDS:
        folder=OUT / "plans" / str(seed)
        field=(folder/"q_mlp.txt").read_text().split()
        gate=(folder/"q_unique.txt").read_text().split()
        assert field[0]==gate[0]=="queryA" and field[3:]==gate[3:]
        field[2]=gate[2]
        publish(folder/"q_joint.txt"," ".join(field)+"\n")
