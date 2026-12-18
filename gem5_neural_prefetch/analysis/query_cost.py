"""Byte-aligned control and history, packed nibbles for network input.
Estimate state provisioned for one policy and one resident field model."""
from query_runs import OUT, prior, read, online
from qfield import FAMILIES


def ledger(r,gate,base,plan):
    # Arrays are sized to the chosen geometry. A software model uses
    # worst-case arrays to support all experiments in the same binary.
    # Entries keep full tags. No optimistic cost reduction for tag aliasing.
    components=dict(streams=16*24,stream_hand=4,prior_node=8*4+3+4,
        # Four fields with two 64-bit masks, count and word index each.
        levels=24*(4*18+3),prefix_rows=int(plan["rows"])*16,
        history=13*8+2*4+1,layout=5*4+4,commit_queue=8*48+3,
        walks=int(plan["walks"])*(4*8+2*4+1),
        # Token reuses the displacement lane in a local job.
        input_and_selection=28+4+1+4*4,
        field_image=int(r["image_bytes"]),field_state=int(r["state_bytes"]),
        gate_image=int(gate["image_bytes"]),gate_state=int(gate["scratch_bytes"]))
    a=int(base["a_bytes"])
    shared=int(base["shared_and_b_bytes"])
    add=sum(components.values())
    return dict(kind=r["kind"],**components,added_bytes=add,existing_a=a,a_bytes=a+add,
        b_and_shared=shared,total_over_fast=a+shared+add,
        field_parameters=r["parameters"],gate_parameters=gate["parameters"],
        gate_macs=gate["macs"],gate_cycles=gate["cycles"],
        two_macs=r["macs_2"],four_macs=r["macs_4"],
        two_cycles=r["cycles_2"],four_cycles=r["cycles_4"],
        key_first_launch=3+int(gate["cycles"])+1,
        four_next_launch=1+int(r["cycles_4"])+3)


if __name__=="__main__":
    base,=[r for r in read(prior.OUT/"cost.csv") if r["kind"]=="mlp"]
    policy,=[r for r in read(OUT/"screen.csv") if int(r["chosen"])]
    gates=[r for r in read(OUT/"qgate.csv") if int(r["chosen"])]
    entries=[]
    for kind in FAMILIES:
        models=[r for r in read(OUT/"field_selected.csv") if r["kind"]==kind]
        checks=[ledger(m,g,base,policy) for m,g in zip(models,gates)]
        assert len(checks)==5 and all(c==checks[0] for c in checks)
        entries.append(checks[0])
    online.write(OUT/"hardware.csv",entries)
