# Dissertation reference and writing guide

Start with [Dissertation.md](Dissertation.md), then read the complete
[source heading register](SOURCE_HEADING_REGISTER.md). The root
[AGENTS.md](../../AGENTS.md) routes future dissertation work here. This directory
contains writing guidance, not another experiment or a replacement journal draft.

The guide derives structure and writing functions from the user's uploaded
*Small Language Models for Healthcare* (`FINAL.pdf`). It covers all seven chapters,
eight appendices, 115 bookmarks, 16 figures and 31 tables, with original S4-specific
adaptations and explicit limits on transferring institutional requirements.

Files:

- `Dissertation.md`: writing rules, section/paragraph flow, sentence patterns,
  visual/table schemas, supporting records and review checklist.
- `SOURCE_HEADING_REGISTER.md`: every source bookmark and its PDF/printed page.
- `source_outline.json`: machine-readable bookmark inventory.
- `source_audit.json`: source hash, metadata, measurements and their limitations.
- `coverage_audit.json`: checks performed on this guide; not a dissertation acceptance certificate.
- `tools/audit_source.py`: regenerate source measurements using PyMuPDF.
- `references/`: ignored local original and verbatim extraction; not redistributed.

To regenerate the source profile, supply the identical uploaded PDF locally at
`references/FINAL.pdf`, install PyMuPDF in a local environment, and run from the
repository root:

```bash
python 'Scintillation Detection/Dissertation_Writing/tools/audit_source.py'
```

The script resolves files relative to its location and can also run from another
working directory. It needs the original PDF; the structural guide itself can be
read without it. Measurements describe this source, not official university rules.
Do not commit the source dissertation or its verbatim working extracts.

No model configuration, scientific partition, metric or archived output is changed
by this documentation. Follow root authority/Git rules before later scientific work.
