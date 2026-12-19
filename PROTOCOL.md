# Experimental protocols and table map

All utilization values in the evaluation CSVs are percentages. Subtract them in percentage points. Time is in seconds, except for explicit per-call microsecond counters. T in a trial row denotes FT. The code A passed to the deployment executable selects F. A separate, historical calibration solver used to define target levels is not a paper comparison arm.

## Restart comparisons and transfer

[results/restart](results/restart) contains the four phases. Files ending in _trials.csv contain individual calls, _cases.csv contains per-instance summaries and _joint.csv links separate time and quality batches by instance. The two preplanned H vs FT time tests are in [primary.json](results/restart/primary.json).

| Phase | Instances | Seeds per instance | Metric |
|---|---:|---:|---|
| classic_goal | 10 | 30 | Actual stop at target, 12 s solver limit |
| classic_fixed | 10 | 30 | Best valid solution by 3 s of solver time |
| jp_goal | 1,020 | 2 | Actual stop at target, 12 s solver limit |
| jp_fixed | 1,020 | 1 | Best valid solution by 3 s of solver time |

The common target is the per-instance median achieved by the historical solver at 3 internal seconds, using five independent calibration seeds for classic and three for converted inputs. Exact thresholds are in the goal trial rows. Fixed phases use a sentinel goal of 101%. The model never receives the final threshold as a feature.

Goal time (e2e) starts at input preparation, includes initialization, process launch, model loading, search, return, reading and one solution validation. The internal limit is not an end-to-end cap. Unsuccessful calls are retained. The unused internal budget would be charged for an early miss. The reported goal totals equal the measured times. The fixed phases use different seeds and the internal solver clock (u). Scores based on the full input clock (raw_u) are separate sensitivity checks.

The converted sets retain all original pieces and integer coordinates. Strip height is 1,000. Bin boundaries are removed and all four quarter-turn orientations are allowed. The two groups have 540 and 480 instances. These results concern strip packing. They do not evaluate the original multiple-bin objective. Prior development considered public benchmark distributions. No test-time fitting was performed.

## External comparison

[results/quality](results/quality) contains independent starts at 3, 10, 30 and 60 seconds. Each duration has 10 cases × 30 seed blocks × 3 arms. Matched seed numbers do not imply identical random choices across programs. Use raw_u for elapsed-time results from before raw input until legal discovery. Post-discovery writing and verification are excluded. Check polygons in original coordinates with boundary and pairwise overlap tolerances of 1e-8. Utilization uses actual occupied length. The external solver uses its own initialization, one worker, an 80/20 exploration/compression split, no additional gap, no shape simplification and no narrow-gap filling.

At 3 s there were nine missed outputs across seven blocks (F 2, FT 2, S 5), scored as zero. The complete-block sensitivity analysis uses 293 blocks. Only the 3 s FT vs S comparison passed the eight-test Holm correction. See [cases.csv](results/quality/cases.csv) and [all.json](results/quality/all.json).

## First-hit analysis

[results/targets](results/targets) reuses the 900 calls from the 60 s phase. The 1,800 rows of times.csv are not independent runs. Level 0 uses the historical median. Level 1 uses the 81st sorted value out of 90 earlier 3 s outcomes per case from three methods, excluding FT. The targets coincide on jakobs1. The choice of a higher target is retrospective. The first valid discovery counts with tolerance 1e-8 percentage points. Misses are assigned 60 s for the capped mean. Read wall together with wall_hit. Approximately 80% of the high-target F vs FT mean difference came from pairs where only one method succeeded.

## Statistics and costs

Within a case, average matched trials before giving each case equal weight. Use paired case resampling (30,000 draws, stratified by source for transfer), two-sided sign flips and separate Holm families of 2, 8 and 4. Intervals are pointwise. Single-case evidence uses seed pairs. Keep the distinction between group effects and individual cases. The reference runs used serial methods within blocks and up to five simultaneous restart blocks or six external comparison blocks. The public wrapper defaults to serial blocks.

[results/training/cost.json](results/training/cost.json) records reconstruction, data collection and training costs. The wall-time total starts with existing generated polygons. It includes separately measured geometry reconstruction (24.63 s), collection and validation (674.81 s), and fitting with export (9.66 s). Six collection processes were used. Development adds 350.71 s. The one-time sum is 709.10 s before development and 1,059.81 s with it. The cumulative duration of individual offline tasks was 4,056.68 s. These are different resource measures. Divide each cost by the corresponding mean per-call end-to-end saving and round up only if the saving is positive. Converted cases vs H require approximately 1,188 calls on the first basis.

[heldout.json](results/restart/heldout.json) describes offline decisions. The mean short-term utility was 0.06874 for H and 0.06808 for FT. This diagnostic did not establish an advantage over H. End-to-end results concern the entire policy. No architecture-necessity claim follows from these controls.

## Training records

Each training NPZ contains h (sample number, step, incumbent width, pool size, factual action, trial width), x (up to 18 candidates × 36 features), mask (valid candidates) and y (two streams × 18 candidates × eight fields). Outcome fields are candidate index, in-budget hit, resulting width or incumbent, energy evaluations, probes, attempts, success before censoring and microseconds. Only in-budget improvements score. Zero-utility pools are omitted from fitting. The loss averages the utility-weighted negative log preference divided by the square root of total pool utility. Seed 31861011, 1,200 steps, batch 64. SHA-256 fields in archived JSON can refer to original internal manifests, precomputed inputs or executables. Use the release checksums.json for the distributed files.
