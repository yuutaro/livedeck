"""Evaluate the production Markdown index on labelled interview questions, without an LLM."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

from cheetsheet.core import Interview, Speaker, Utterance
from cheetsheet.search import DocumentIndex


_HEADING = re.compile(r'^#{1,6}\s+(.+?)\s*$')


def document_id(source):
    heading = _HEADING.fullmatch(source.text.splitlines()[0])
    if heading is None or not source.text.partition('\n')[2].strip():
        raise ValueError(f'評価資料は見出しと本文からなる1チャンクにしてください: {source.path}:{source.first_line}')
    return f'{Path(source.path).name}#{heading[1]}'


def evaluate(directory, questions, k=3):
    if k < 1:
        raise ValueError('k must be positive')
    # Use the same file loading, chunking and ranking as the application.
    # Validate that each benchmark section actually became one searchable chunk.
    index = DocumentIndex.load([directory])
    known = set()
    for path in sorted(directory.glob('*.md')):
        headings = [_HEADING.fullmatch(line)[1] for line in path.read_text(encoding='utf-8').splitlines()
                    if _HEADING.fullmatch(line)]
        ids = [f'{path.name}#{heading}' for heading in headings]
        if not headings or len(ids) != len(set(ids)):
            raise ValueError(f'見出しがないか重複しています: {path}')
        known.update(ids)
    chunks = [document_id(source) for source in index.sources]
    if len(chunks) != len(known) or set(chunks) != known:
        raise ValueError('各見出しが検索器の1チャンクに対応していません。')
    rows, seen = [], set()
    for case in questions:
        expected = set(case['relevant'])
        if case['id'] in seen or not expected <= known:
            raise ValueError(f'質問IDが重複しているか、関連資料IDが不明です: {case["id"]}')
        seen.add(case['id'])
        interview = Interview()
        history = case.get('history', [])
        for i, turn in enumerate(history):
            interview.record(Utterance(Speaker(turn['speaker']), i, i + 1, turn['text']))
        n = len(history)
        interview.record(Utterance(Speaker.INTERVIEWER, n, n + 1, case['question']))
        cutoff = interview.snapshot(n + 1, after_ns=n)
        ranked = [document_id(source) for source in index.search(cutoff, limit=k)]
        matched = expected.intersection(ranked)
        rows.append({'id': case['id'], 'question': case['question'], 'relevant': sorted(expected),
                     'ranked': ranked, 'missing': sorted(expected - matched),
                     'recall': len(matched) / len(expected) if expected else None,
                     'precision': len(matched) / k, 'hit': bool(matched) if expected else None})
    positive = [r for r in rows if r['relevant']]
    negative = [r for r in rows if not r['relevant']]
    return {'k': k, 'queries': rows, 'summary': {
        'recall': mean(r['recall'] for r in positive) if positive else None,
        'precision': mean(r['precision'] for r in positive) if positive else None,
        'hit_rate': mean(r['hit'] for r in positive) if positive else None,
        'false_retrieval': sum(bool(r['ranked']) for r in negative),
        'negative_count': len(negative), 'positive_count': len(positive),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('eval/datasets/single-turn/retrieval'))
    parser.add_argument('-k', type=int, default=3)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    questions = json.loads((args.dataset / 'questions.json').read_text(encoding='utf-8'))
    report = evaluate(args.dataset / 'documents', questions, args.k)
    s = report['summary']
    for key in ('recall', 'precision', 'hit_rate'):
        value = s[key]
        print(f'{key}@{args.k}: {value:.2%}' if value is not None else f'{key}@{args.k}: N/A')
    print(f'no-evidence queries with results: {s["false_retrieval"]}/{s["negative_count"]}')
    for row in report['queries']:
        if row['missing'] or (not row['relevant'] and row['ranked']):
            print(f'{row["id"]}: missing={row["missing"]} ranked={row["ranked"]}')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
