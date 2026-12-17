# Hardware budget for the joint prefetcher

The [top early configuration](finalists.csv) uses **31,219 B (30.49 KiB)** above the always-on Fast pair with packed addresses and clocks. The wide estimate is **36,510 B (35.65 KiB)**. Both estimates include waiting operands, decision reuse, delayed evidence, physical ownership, translation jobs and the shared issue path. Both retain all three learned paths.

These settings use depth 2, up to 4 A lines, 4-cycle launch spacing, passive anchors 0, router `neural` and decision lifetime `fixed` with a 1024-cycle base. The same storage stays provisioned across bypasses and issue clamps. Removing the decision cache physically saves 1,808 B. Setting lifetime to zero only bypasses reuse in the provisioned design.

| Build | Packed B | Wide B | Bytes saved vs. two links |
|---|---:|---:|---:|
| Two links | 31,219 | 36,510 | 0 |
| One link | 29,464 | 34,755 | 1,755 |
| Two links without reuse storage | 29,411 | 34,702 | 1,808 |
| One link without reuse storage | 27,656 | 32,947 | 3,563 |

| Incremental resource | Packed bits | Wide bits |
|---|---:|---:|
| Issuer and traversal | 62,868 | 74,684 |
| Feedback and ownership | 40,290 | 57,834 |
| Indicator | 33,417 | 34,489 |
| Spatial A | 66,694 | 76,010 |
| Attention B | 21,682 | 23,178 |
| Shared compute | 24,794 | 25,882 |
| **Total** | **249,745** | **292,077** |

[Field breakdown](storage.csv) gives entry counts, payload and separate control bits. Round to bytes once per design. The packed boundary assumes 47-bit user addresses, 41-bit virtual lines, 32-bit sequence numbers and rebased 32-bit clocks. It requires an execution epoch without wrap while any dependent record is live. Wide uses 64-bit addresses, sequence numbers and absolute clocks with 58-bit virtual lines. Explicit 32-bit relative times retain their width. Both keep full 64-bit PC tags, operands and modular bases. Physical addresses need 31 bits in this 2 GiB machine. Indexed tags omit physical index bits. FIFO control allows head, tail and occupancy unless the live object uses fewer fields.

## Where the bits go

- **Traversal.** The [original job schema](../traversal/hardware.csv) retains its generic operand, relation and displacement resources, plus the live owner sequence. Each of 96 jobs holds a snapshot of each allowed hop. Each descriptor has a 64-bit consumer PC, 64-bit base, four-bit width including invalid, and a three-bit form. The job PC or preceding consumer identifies the producer. The learned link's serial is always zero. The optional second descriptor adds 1,755 B across the jobs and 8 held decisions. The output FIFO keeps 8 physical lines, owner sequences, original VAs and deadlines. Port state includes the prior control allowance, launch interval, capacity, quota and epochs. Legacy stream detection is disabled.
- **Feedback.** 256 demand slots track sequence, completion, eight outcome and fragment flags, and issue credit. Two sets of 64 cache tags mark source and fill status. A 128-entry learned directory associates physical lines with handoff times and sources. The 8 delayed observations carry PC, line, publication, issue, deadline and credit cycles plus two fragment bits. 32 anchors store sequence, PC, stamp index and trigger time. The first issued line records the stamp's reward. The later lines still consume bandwidth.
- **Indicator.** 32 histories include PC, line, two relative clocks, two 12-bit smoothed measurements, occupancy, run length, signed step and four eight-event masks. Its 8 pending writes also keep a full service time and five feedback bits. The image includes signed weights, biases, feature indices, shift and three cutoffs. Each decision-cache key includes the triggering PC, need bit, consumer, base, width, transform, signed 16-bit stride and eight-bit lead. Each cached result holds two enables, two timing bits, lifetime, three full scores, decision epoch, expiry and publication cycle. The 8 held decisions retain key, optional next descriptor, owner, VA, trigger and due times, all 32 input bytes, complete output and a scored flag.
- **Spatial A.** The table keeps a PC, eight counters, decay and circular-buffer control, and sixteen anchors per row. Each stamp carries a virtual line, trigger and handoff times, signed guess and useful bit. The previous byte address has its own full PC tag. The recent filter holds four virtual lines and a two-bit cursor. The 12 B image includes the cutoff. Earlier A-only replay estimates used a shared byte-offset sidecar. This ledger charges the live tagged previous-address table.
- **Attention B.** The committed ring stores the full producer value, PC, VA, relative time, encoded width, five-bit log service and strength. The stream table stores PC, VA, ordinal, width, stride and strength. Published and pending links keep the producer, root, operand, immutable descriptor, support, margin, lag and publication time. Confidence and age are derived. The image contains query, key and null projections. Its operating words include the cutoff, minimum support, three leads and geometry.
- **Shared compute.** The live simulator evaluates arithmetic eagerly and delays visibility. The ledger also reserves 8 private operand bundles. Each fits 8 candidates with PC, root, operand, base, width, transform, lag and eight key features, plus a query, consumer PC, time and count. The same slots can hold A or Indicator inputs. Charge 32 32-bit accumulation registers, scratch for the largest active model and a pipelined masked reduction for A. A priority queue is assumed to maintain due order with stable ties by moving entries.

## Timing assumptions

| Operation | MACs | MAC issue cycles | Uncontended completion |
|---|---:|---:|---|
| Indicator, 12 → 8 → 6 | 144 | 5 | 8 cycles after lookup |
| A, shared spatial kernel | 43 | 3 | 9 cycles after permission |
| B, one to 8 candidates plus null | 72–324 | 3–11 | issue cycles + 1, then four verification cycles |

A commit looks up histories and reusable decisions in two cycles. With a free port and translation hit, one dispatch, one translation entry, two service cycles and one packet handoff give five more cycles. A fresh Indicator decision permits an earliest A handoff at **+24 cycles** and B root at **+15**. When a cached decision is eligible the corresponding bounds are **+16** and **+7**. Those are individual path minima. Concurrent plans compete for shared MAC time, the launch permit, finite queues and the Fast plus learned budget of two packet handoffs per aligned 16 cycles.

A ready B edge comes from a previously verified observation. Discovering a new edge can contend with the Indicator but its result cannot affect the current lookup. The learner publishes only on a later commit, and a previously supported single candidate may bypass ranking. A translation miss adds 30 cycles. A resident root needs a ten-cycle data read and a two-cycle link stage before child translation. Missing data incurs real service time and 16-cycle rechecks. All descendants inherit the original 1,024-cycle lifetime.

This is a logical capacity and schedule estimate. The sim charges a common 32-lane throughput for byte projections and wider attention dot products. A physical implementation must support the wider products or remeasure the schedule. The estimate excludes ports, tag comparators, candidate matching across seven shift forms, arithmetic area, timing closure, SRAM padding, ECC, power and frequency. Native caches, TLBs, conventional prefetchers, statistics and simulation containers are outside the incremental boundary. Use the live counters to measure actual stalls and useful traffic.

Run `python3 -B analysis/brain_storage.py` from the study root to regenerate both estimates. The script checks the full image sizes and schedules for all five seeds.
