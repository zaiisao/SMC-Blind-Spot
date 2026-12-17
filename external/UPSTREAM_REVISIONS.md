# Upstream revisions

The repository's checked out `third-party/beat_this` and
`third-party/beat_this_annotations` are pre-existing Git submodules. Their
revisions observed during BeatLab implementation:

| Repository | Revision | Status |
|---|---|---|
| CPJKU/beat_this | `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c` | inspected locally; working tree had pre-existing modifications before BeatLab work |
| CPJKU/beat_this_annotations | `c3c47fd37d3074d9f8119f18bbf460f909609f22` | inspected locally |
| CPJKU/explore_this | unavailable | network DNS failed; source not inspected |
| zaiisao/AlignBeat | unavailable | network DNS failed; source not inspected |

The requested `external/` submodule additions could not be completed in this
environment because outbound DNS/network access is unavailable. No upstream
source was copied or edited. Preserve the existing `third-party/` layout until
the two missing repositories can be fetched and pinned.
