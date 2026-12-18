# Restoring the pinned ChampSim revision

The research branch points to ChampSim commit `838be17e3e5eb61d5c4fb615e5f8eae1883aca28`. The configured upstream served its parent but did not serve that commit during the sync check. [The incremental bundle](ChampSim-838be17.bundle) preserves the single missing commit from the original study archive. It adds the raw demand-event logger. The gem5 experiments are independent of this dependency.

For a fresh clone, from the cache repository root, use an empty destination for ChampSim. These commands first verify that the recovered revision matches the Git link in the parent repository.

```bash
set -e
target=$(git rev-parse HEAD:external/ChampSim)
bundle="$PWD/docs/dependencies/ChampSim-838be17.bundle"
git clone --no-checkout https://github.com/Angelawoo572/ChampSim.git external/ChampSim
git -C external/ChampSim bundle verify "$bundle"
git -C external/ChampSim fetch --no-tags "$bundle" HEAD
test "$(git -C external/ChampSim rev-parse FETCH_HEAD)" = "$target"
git -C external/ChampSim checkout --detach "$target"
```

Existing checkouts already at the pinned revision require no changes.
