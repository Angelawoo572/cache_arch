"""Count field choices after discovery, repeat with independent random keys."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
from query_inputs import TRAIN, RAW, OUT
from qfield import FAMILIES,SEEDS


def run(pair):
    kind,seed=pair
    return subprocess.check_output([RAW/"verify",kind,str(seed),OUT/"models"/str(seed)/(kind+".txt"),
                                    *TRAIN,"key_new4","key_new2","radix4","radix_base"],text=True)


if __name__=="__main__":
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","analysis/query_verify.cc",
                    "-o",RAW/"verify"],check=True)
    with ThreadPoolExecutor(5) as pool:
        runs=list(pool.map(run,product(FAMILIES,SEEDS)))
    (OUT/"association.csv").write_text(
        "name,kind,seed,random_key,starts,ready,links,scored,present,correct,complete,exact\n"+"".join(runs))
