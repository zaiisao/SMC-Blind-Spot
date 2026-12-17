# Upstream revisions and worktree state

The repository uses `third-party/` submodules. Pins below come from the parent
repository index for this feature branch. Runtime adapters archive source from
these exact Git objects; they do not import from a modified submodule checkout.

| Upstream | Path | Pinned revision | Runtime integration |
|---|---|---|---|
| CPJKU/beat_this | `third-party/beat_this` | `c8c320e84f1a4e5b291327debe754734ea802afc` | generated native script overlay |
| CPJKU/beat_this_annotations | `third-party/beat_this_annotations` | `c3c47fd37d3074d9f8119f18bbf460f909609f22` | annotation importer |
| CPJKU/explore_this | `third-party/explore_this` | `066c36ea8c82661b77938ee88e3e0a10070ce494` | generated native script overlay |
| zaiisao/AlignBeat | `third-party/AlignBeat` | `d2df394b1ed5e637fdd1d95c4dbb21cf69d49dc7` | generated native script overlay |
| zhaojw1998/Beat-Transformer | `third-party/Beat-Transformer` | `063667fc9e4e11507f9d76dc1154d9db953a85eb` | existing unrelated submodule |

## Pre-existing dirty submodule state observed before these changes

`third-party/beat_this` was checked out at `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c`, while the parent repository pins `c8c320e84f1a4e5b291327debe754734ea802afc`. It had tracked modifications to `beat_this/model/loss.py`, `beat_this/model/pl_module.py`, and `launch_scripts/train.py` (the latter adds `--data-dir`, gated-phase loss, and resume loading behavior), plus untracked `data_all/`, `data_filt/`, `data_r3/`, `data_tf1/`, `data_u/`, and `prec.csv`. These files were not changed or discarded by BeatLab. The adapter uses the parent-pinned object through `git archive`, so these edits are not required for its operation.

`third-party/beat_this_annotations` had untracked `sdedit/` and `sdedit_r3/` directories. They were preserved. The tracked annotation files were not modified by BeatLab. The new Explore This and AlignBeat submodules were added at the revisions above.
