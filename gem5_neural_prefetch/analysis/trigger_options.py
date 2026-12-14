"""Export a human-readable ledger and the same parameters in simulator order."""

import json

from warning_extract import write_rows
from trigger_replay import RAW, REPORT


def profiles(c):
    base = dict(
        c["reference"],
        span=c["horizon"],
        taps=7,
        heads=3,
        paths=7,
        distance=0,
        field_limit=64,
        schedule=0,
        sample=1,
        current_gap=0,
        control=0,
        routes=63,
    )

    # paths bitset: scalar, page-typed field, delayed root, untyped field.
    def make(name, **kw):
        return dict(name=name, **(base | kw))

    yield make("reference")
    yield make("common", relative=0, control=1)
    for k in c["outputs"]:
        yield make(f"fixed_{k}", outputs=k, control=2)
    for key, axis in (
        ("pages", "page_entries"),
        ("decision", "decision_cycles"),
        ("service", "service_cycles"),
        ("translation", "translation_cycles"),
    ):
        for x in c[axis]:
            yield make(f"{key}_{x}", **{key: x})
    for lines in (8, 16, 32):
        yield make(f"relative_{lines}", relative=lines)
    yield make("no_service", service=0)
    for d in c["distances"]:
        yield make(f"arm_{d}", distance=d)
    for k in c["outputs"]:
        yield make(f"fields_{k}", field_limit=k)
    for x in (256, 512):
        yield make(f"span_{x}", span=x)
    yield make("observed_service", service=-1)
    yield make("only_pages", relative=0)
    yield make("no_armed_plan", paths=3)
    yield make("only_armed", paths=4, heads=2)
    yield make("only_scalar", paths=1, heads=2)
    yield make("untyped_allowed", paths=15)
    yield make("any_preissue", service=-2)
    yield make("periodic", sample=base["activation"])
    yield make("reactive_commit", taps=1, current_gap=1)
    # Resource experiments are independent replays. A branch chosen first
    # can displace a different request even with identical total credits.
    for tag, taps in (("C", 1), ("P", 2), ("F", 4), ("all", 7)):
        for head, heads in (("A", 1), ("B", 2), ("AB", 3)):
            yield make(f"cap_{tag}_{head}", taps=taps, heads=heads, schedule=1)
    for label in ("CP", "CF", "PF"):
        yield make("cap_" + label, taps=sum(1 << "CPF".index(i) for i in label), schedule=1)
    for key, axis in (
        ("outputs", "outputs"),
        ("interval", "intervals"),
        ("activation", "activation_periods"),
    ):
        for x in c[axis]:
            yield make(f"cap_{key}_{x}", schedule=1, **{key: x})
    routes = 1 | 8 | 32  # direct at commit, scalar at return, typed fields at fill
    yield make("routed", routes=routes, paths=3)
    yield make("cap_routed", routes=routes, paths=3, schedule=1)
    for k in c["outputs"]:
        yield make(f"compact_{k}", routes=routes, paths=3, schedule=1, outputs=k, pages=0, queue=8)
    yield make("compact_observed", routes=routes, paths=3, schedule=1, pages=0, queue=8, service=-1)
    yield make(
        "compact_translation", routes=routes, paths=3, schedule=1, pages=0, queue=8, translation=33
    )
    yield make("compact_unlimited", routes=routes, paths=3, pages=0, queue=8)
    yield make("cap_without_fast", schedule=2)
    yield make("cap_observed_service", schedule=1, service=-1)
    yield make("cap_periodic", schedule=1, sample=base["activation"])
    yield make("cap_untyped", schedule=1, paths=15)
    yield make("cap_no_armed", schedule=1, paths=3)
    yield make("cap_no_issue_cap", schedule=3)
    for depth in (1, 4, 8, 16):
        yield make(f"cap_queue_{depth}", schedule=1, queue=depth)


if __name__ == "__main__":
    rows = list(profiles(json.loads((REPORT / "design.json").read_text())))
    write_rows(REPORT / "options.csv", rows)
    with (RAW / "options.txt").open("w") as f:
        for r in rows:
            print(*r.values(), file=f)
