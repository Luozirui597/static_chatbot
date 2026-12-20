# Historical engineering diagnostics

The [web protocol](../../docs/benchmarks/WEB.md) governs all subsequent tests. These files document the pre-protocol engineering comparison and are not the formal testing route. No application code loads the benchmark.

`replay.py` defines the frozen-table parser, the V6 fixed-candidate replay and pair accounting. `review.py` collected one blind model reading per public lesson and question, reused for both candidates across three strategies. `recorded.py` reconstructs that check with the synthetic reader outputs stored here. `live.py` was the isolated pre-protocol API smoke runner. Network runners require a deliberate paid API flag. Neither is an end-to-end browser run.

The two JSONL files contain only public synthetic material outputs. They are not a human holdout. The independent reading hides the proposed answer, not the teacher text. Both model stages can make correlated errors.
