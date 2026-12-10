"""Align table columns to PDF rows for the audited HellaSwag-Pro archive version."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from src.paper_loader import validate_paper

ARTICLE = Path('data/papers/hellaswag_pro.json')
PDF = 'source/2025.findings-acl.472.pdf'
NUMBER = re.compile(r'-?\d+(?:\.\d+)?')


def rows(lines, fields, labels=1):
    width = labels + len(fields)
    if len(lines) % width:
        raise ValueError(f'PDF rows are not aligned to {width} fields')
    formatted = []
    for i in range(0, len(lines), width):
        values = lines[i + labels:i + width]
        if not all(NUMBER.fullmatch(value) for value in values):
            raise ValueError('unexpected PDF numeric value')
        formatted.append(' | '.join([' '.join(lines[i:i + labels]),
                                     *(f'{name}={value}' for name, value in zip(fields, values))]))
    return '\n'.join(formatted)


def repair(archive):
    import pymupdf

    with ZipFile(archive) as source:
        pdf = source.read(PDF)
        manifest = json.loads(source.read('MANIFEST.json'))
        if hashlib.sha256(pdf).hexdigest() != manifest['files'][PDF]:
            raise ValueError('PDF does not match the archive manifest')
        original = json.loads(source.read(ARTICLE.as_posix()))
    with pymupdf.open(stream=pdf, filetype='pdf') as document:
        def lines(page):
            return [item.strip() for item in document[page - 1].get_text().splitlines() if item.strip()]

        p4, p6, p8, p23, p34 = map(lines, (4, 6, 8, 23, 34))
    length = p4.index('Length Type')
    question = p4.index('# Questions')
    names = p4[length + 1:question]
    counts = p4[question + 1:question + 5]
    if len(names) != 4 or sum(int(n.replace(',', '')) for n in counts[:3]) != int(counts[3].replace(',', '')):
        raise ValueError('unexpected PDF Table 2 layout')
    start = p6.index('GPT-4o')
    middle = p6.index('Llama3-8B', start)
    end = next(i for i, line in enumerate(p6) if line.startswith('Table 4:'))
    fields = [f'{language} {metric} (%)' for language in ('Chinese', 'English', 'AVG')
              for metric in ('OA', 'ARA', 'RLA', 'CRA')]
    t5_groups = ('Chinese HellaSwag-Pro', 'English HellaSwag-Pro', 'HellaSwag-Pro')
    t5_starts = [p8.index(label) for label in t5_groups]
    t5_ends = t5_starts[1:] + [next(i for i, line in enumerate(p8) if line.startswith('Table 5:'))]
    t5_fields = ('CN LLM ARA (%)', 'EN LLM ARA (%)', 'AVG ARA (%)')
    t10_end = next(i for i, line in enumerate(p23) if line.startswith('Table 10:'))
    t21_end = next(i for i, line in enumerate(p34) if line.startswith('Table 21:'))
    edits = {
        'b0160': (4, 'Table 2', 'Table 2: Statistics for Chinese HellaSwag.\n' + '\n'.join(
            f'{name} | Questions={count}' for name, count in zip(names, counts))),
        'b0208': (6, 'Table 4', 'Table 4: Direct prompt, closed-source language models.\n'
                  + rows(p6[start:middle - 1], fields)),
        'b0209': (6, 'Table 4', 'Table 4: Direct prompt, open-source English language models.\n'
                  + rows(p6[middle:end], fields)),
        'b0513': (23, 'Table 10', 'Table 10: Chinese HellaSwag by category, direct prompt.\n'
                  + rows(p23[10:t10_end], ('Education', 'Health', 'Family', 'Leisure', 'Shopping',
                                           'Sociality', 'Traffic', 'Work', 'AVG'))),
        'b0537': (34, 'Table 21', 'Table 21: Instruct models under Direct Prompt. SO = Sentence Ordering.\n'
                  + rows(p34[9:t21_end], p34[1:9])),
    }
    for bid, label, lo, hi in zip(('b0266', 'b0267', 'b0268'), t5_groups, t5_starts, t5_ends):
        edits[bid] = (8, 'Table 5', f'Table 5: {label}. Prompt strategy, language and shot count.\n'
                      + rows(p8[lo + 1:hi], t5_fields, labels=3))
    article = json.loads(ARTICLE.read_bytes())
    if [(b['bid'], b['page']) for b in article['blocks']] != [(b['bid'], b['page']) for b in original['blocks']]:
        raise ValueError('article block IDs and pages differ from the audited version')
    changed = False
    original_blocks = {b['bid']: b for b in original['blocks']}
    for block in article['blocks']:
        if block['bid'] not in edits:
            continue
        page, label, text = edits[block['bid']]
        if block['page'] != page:
            raise ValueError('block is on an unexpected page')
        replacement = {**original_blocks[block['bid']], 'kind': 'table', 'label': label, 'text': text}
        if block != replacement:
            if block != original_blocks[block['bid']]:
                raise ValueError(f"{block['bid']}: existing text differs from the audited source")
            block.update(replacement)
            changed = True
    validate_paper(article)
    if changed:
        ARTICLE.write_text(json.dumps(article, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return sorted(edits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    try:
        print('Audited blocks: ' + ', '.join(repair(args.archive)))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
