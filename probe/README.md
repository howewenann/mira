# Approved Phase 3 transcript UX reference

[mira_legacy_transcript_probe.py](mira_legacy_transcript_probe.py) preserves the
approved Phase 3 transcript and Inspector appearance and interaction behaviour.
It is an isolated historical UX reference, not a maintained alternative
implementation or a production rendering path. It uses fixture events, makes no
model calls, starts no Core session and invokes no external tools.

The maintained native transcript lives in [ui/textual/](../ui/textual/). Production
work must adapt those actual widgets directly; do not migrate or reuse the
frozen probe implementations wholesale.

## Running the reference

From the repository root with the MIRA environment activated:

```powershell
python -B probe/mira_legacy_transcript_probe.py
python -B probe/mira_legacy_transcript_probe.py --check --out "$env:TEMP\mira-legacy-probe-check"
```

Contributor verification uses `conda run -n mira --no-capture-output python -B`
in place of `python -B`. Use `-B` to avoid generating caches, and keep check
exports outside the working tree with `--out`.

## Frozen historical dependencies

The approved probe was preserved against the completed Phase 2C baseline,
`d3484c5720aa980f65c9585e1662098d4da91259`. It depends on historical UI APIs
absent from that commit: `assistant_turn`,
grouped ChatLog lifecycle hooks, expanded tool argument preview support and the
`collapse_output` constructor option. Its original imports fail on Phase 2C.

[_legacy_ui/](_legacy_ui/) contains **frozen historical dependencies**:
`__init__.py` and copies of `assistant_turn.py`,
`chat_log.py`, `tool_bubble.py`, `inspector.py` and `mira.tcss` from the backup
commit below. Only sibling import paths in these copies have been changed.
The approved probe was adapted only in its dependency imports, stylesheet path and
launch documentation. Its fixtures, interactions and assertions are retained.

These snapshots exist solely to execute this reference. They are not kept in
sync with production features or fixes and do not establish a second supported
UI. The probe also uses other repository widgets and the pinned Textual 8.2.8;
a passing reference check does not validate the maintained production renderer.

## Isolation and accounting

- Production code must not import anything from `probe/`, including `_legacy_ui/`.
- Exclude the entire `probe/` directory, including its frozen dependencies,
  from production code and line-count accounting. Tracking these historical
  sources does not make them production code.
- Keep screenshots, SVG exports, validation artifacts and caches out of this
  directory and out of the reference commit. Use `-B` and a temporary `--out`
  directory for verification.

## Historical validation and provenance

On 2026-11-29 the complete built-in `--check` passed with Textual 8.2.8, covering
large thinking/tool previews, 50 fast reads, scrolling, spacing at 60/110/150
columns, Plan/Goal actions, transient waiting, toolbar scenarios and Inspector
completion/replay. Exports were written to the system temporary directory.
One repeat run concurrent with the 72,623-file checksum scan failed the viewport
assertion after collapsing tool output. The subsequent isolated run passed
without source changes; the check can be sensitive to layout timing under load.
Desktop interaction was not manually tested.

The original approved source is stored at
`tests/probes/mira_legacy_transcript_probe.py` on the pushed backup branch
`backup/phase3-before-reset-20261129-171454`, commit
`9da3c992987e0261dd8374c94e8c7646bc721b71`.

That existing branch also retains the other probe sources, historical
documentation and rendered evidence. This directory tracks only the approved
executable, its frozen dependencies and this README as a separate historical
reference; it contains no generated evidence or caches.
