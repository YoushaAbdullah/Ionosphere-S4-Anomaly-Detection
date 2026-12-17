"""Record structural measurements from the locally supplied reference PDF.

Run from any working directory with Python and PyMuPDF installed. This audits
structure, not the scientific correctness or institutional approval of the PDF.
The source PDF is intentionally ignored and must be supplied locally.
"""
from pathlib import Path
import collections
import hashlib
import json
import re
import fitz

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'references' / 'FINAL.pdf'
if not SOURCE.is_file():
    raise SystemExit('Supply the original FINAL.pdf in references/; it is not redistributed.')
doc = fitz.open(SOURCE)
outline = [{'level': level, 'title': title, 'pdf_page': page,
            'printed_page': page - 3 if page >= 4 else None}
           for level, title, page in doc.get_toc()]
(ROOT / 'source_outline.json').write_text(json.dumps(outline, indent=2, ensure_ascii=False)+'\n')
font_chars = collections.Counter()
for page in doc:
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            for span in line['spans']:
                font_chars[(span['font'], round(span['size'], 2))] += len(span['text'])
ranges = [('Front matter', 1, 10), ('Introduction', 11, 15), ('Design', 16, 23),
          ('Implementation', 24, 33), ('Experimental Results', 34, 43),
          ('Analysis and Discussion', 44, 53), ('Conclusion and Future Work', 54, 57),
          ('BCS Project Criteria and Self Reflection', 58, 61), ('Bibliography', 62, 65),
          ('Appendices', 66, 78)]
profile = {
    'source_filename': SOURCE.name, 'source_title': 'Small Language Models for Healthcare',
    'source_author_as_printed': 'Zehaab Ahmad', 'source_institution_as_printed': 'University of Liverpool',
    'sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(), 'bytes': SOURCE.stat().st_size,
    'pdf_pages': len(doc), 'bookmark_count': len(outline), 'metadata_as_stored': doc.metadata,
    'page_sizes_points': sorted({tuple(page.rect[2:]) for page in doc}),
    'counts_checked_against_lists': {'chapters': 7, 'appendices': 8, 'figures': 16,
                                    'tables': 31, 'bibliography_entries': 52},
    'abstract_including_heading_and_keywords_approx_words': len(doc[3].get_text().split()),
    'font_characters': [{'font': f, 'size_points': s, 'characters': n}
                        for (f, s), n in font_chars.most_common()],
    'section_profile': [{'section': name, 'pdf_first': a, 'pdf_last': b, 'pages': b-a+1,
                         'approx_extracted_words': sum(len(doc[i-1].get_text().split()) for i in range(a,b+1))}
                        for name,a,b in ranges],
    'measurement_limits': ['PDF text extraction is not Word paragraph metadata.',
                           'Word counts include headings, tables, captions and page numbers.',
                           'Font counts weight extracted characters, not paragraphs.',
                           'Page geometry and visible text positions do not establish university margin rules.',
                           'Structural counts do not establish scientific correctness or institutional acceptance.']}
(ROOT / 'source_audit.json').write_text(json.dumps(profile, indent=2, ensure_ascii=False)+'\n')
lines = ['## Complete source heading register', '',
         'This register transcribes all PDF bookmarks. Page numbers identify the supplied PDF, not a required target length.', '',
         '| Level | Source heading | PDF page | Printed page |', '|---|---|---:|---:|']
for item in outline:
    lines.append(f"| {item['level']} | {item['title'].replace('|', '/')} | {item['pdf_page']} | {item['printed_page'] or 'unnumbered'} |")
(ROOT / 'SOURCE_HEADING_REGISTER.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'pages': len(doc), 'bookmarks': len(outline), 'sha256': profile['sha256'],
                  'sections': profile['section_profile']}, indent=2))
