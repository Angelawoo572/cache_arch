"""Rebuild the audited transfer descriptors from the checked-in weights and sweeps."""

from route_lead import configure
from route_trials import SEEDS, load, model
from transfer_trials import FULL, GRAPH, install_from_template, installed, verify_design


def restore():
    """Verify all three policies for every fit and return the full model paths by seed."""
    policy = load("policy.json")
    route = policy["selected"]
    advance = load("advance.json")
    arm = advance["overall"]

    # The original export checked equivalent settings across the graph windows
    # and kept the last window's filenames. Its path strings enter the hashes.
    window = GRAPH[-1]
    for seed in SEEDS:
        source = model(seed, window, route, policy["arms"][route])
        template = (source / (route + ".txt")).read_text()
        folder = configure(seed, window, arm, advance["arms"][arm], template)
        install_from_template(seed, (folder / (arm + ".txt")).read_text().split())

    verify_design()
    return {seed: installed(seed, FULL) for seed in SEEDS}


if __name__ == "__main__":
    for seed, path in restore().items():
        print(seed, path)
