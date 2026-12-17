# BeatLab execution smoke tests and GPU queue

This validation followed commit `32d6d20`. The three end-to-end jobs ran on
2026-12-17 through `python3 -m beatlab.cli swarm run ... --execute`, using the
existing research interpreters and GPU 0 (NVIDIA RTX A6000). They used the
two-record Ballroom smoke partition, one epoch, batch size one, one validation
record, reduced 64-wide/one-layer models, and outputs under
`/tmp/beatlab-native-campaign-c25687a/e2e-runs`. No SMC Blind Spot swarm or
full training job was launched.

| Model | Result | Checkpoint written | Notes |
|---|---|---:|---|
| Beat This | Passed; one epoch and validation completed | Yes, 10.9 MB | Optional upstream compilation was disabled after its generated backward kernel failed a stride assertion. |
| Explore This | Passed; one epoch and validation completed | Yes, 15.5 MB | Validation cadence was set to one epoch; native excerpt length 500 and grid window 50. |
| AlignBeat | Passed; one epoch and validation completed | Yes, 8.0 MB | `train_length=1500` is needed because native validation supplies the full 1500-frame excerpt. |

All three commands used `--no-test-after-training`, and their native argument
namespaces reported `test_after_training=False`. The original objective and
native training step were retained. The first Beat This attempt used the
upstream default `torch.compile` selections and failed during compiled
backward with an Inductor stride assertion; rerunning the smoke configuration
with `compile: []` succeeded. The first AlignBeat attempt set
`train_length=500`; the native validation path then exceeded the head's
504-frame fragment limit. Rerunning at 1500 frames succeeded. These are
recorded as smoke configuration findings; no upstream source changes were
made for them.

## Queue implementation

`beatlab queue run CONFIG --registry REGISTRY --gpu-pool 0,1 --execute` prepares
and queues the configured model/partition/seed runs. At most one child process
runs per GPU identifier. The scheduler assigns each child a single visible GPU
through `CUDA_VISIBLE_DEVICES`, writes combined output to that run's
`logs/queue.log`, and atomically updates a persistent JSON state with queued,
running, succeeded, or failed status, attempt count, GPU, timestamps, return
code, failure detail, and log path.

Use `beatlab queue status --state-file PATH` to inspect the queue. Re-run the
same queue state with `beatlab queue run CONFIG --registry REGISTRY
--state-file PATH --gpu-pool 0,1 --resume --execute` to keep successful jobs
and retry failed jobs from their persisted commands and run directories. If
the scheduler is interrupted while a job is marked running, resume stops with
an explicit error rather than potentially starting a duplicate process; inspect
the recorded log and process before taking recovery action. Queue execution
itself was not used for these three sequential smoke runs. The subsequent
three-GPU concurrent queue run, checkpoint-based continuation, native
inference, production partition coverage, and production-sized dry-run are in
[BEATLAB_QUEUE_PRODUCTION_VALIDATION.md](BEATLAB_QUEUE_PRODUCTION_VALIDATION.md).
