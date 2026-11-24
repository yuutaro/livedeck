"""Compare original per-annotation display against reviewed IngCrowd block labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

from cheetsheet.transcript_layout import Fragment, display_runs, layout
from tools.label_sentence_boundaries import read_eaf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eaf', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    turns = read_eaf(args.eaf)
    fragments = [Fragment(t.speaker, t.start_ms * 10**6, t.end_ms * 10**6, t.text) for t in turns]
    assert [item for _, run in display_runs(fragments) for item in run] == fragments
    predicted = {}
    previous = {}
    for turn, (_, continuation) in zip(turns, layout(fragments), strict=True):
        if turn.speaker in previous:
            predicted[previous[turn.speaker], turn.id] = 'join' if continuation else 'split'
        previous[turn.speaker] = turn.id
    records = []
    by_id = {t.id: t for t in turns}
    seen = set()
    for line in args.labels.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        key = row['left_id'], row['right_id']
        if (key in seen or row['label'] not in ('join', 'split') or key not in predicted
                or (row['left_text'], row['right_text']) != tuple(by_id[id_].text for id_ in key)):
            raise ValueError(f'Invalid or stale label {key!r}')
        seen.add(key)
        records.append({**row, 'baseline': 'split', 'prediction': predicted[key]})
    if not records:
        raise ValueError('No evaluation labels')

    def score(items, field):
        counts = Counter((r['label'], r[field]) for r in items)
        tp, fp, fn, tn = (counts[key] for key in [('join','join'), ('split','join'), ('join','split'), ('split','split')])
        ratio = lambda a, b: round(a / b, 4) if b else None
        return dict(n=len(items), accuracy=ratio(tp + tn, len(items)), join_precision=ratio(tp, tp + fp),
                    join_recall=ratio(tp, tp + fn), join_f1=ratio(2 * tp, 2 * tp + fp + fn),
                    missed_joins=fn, false_joins=fp, correct_joins=tp, correct_splits=tn)

    slices = {'all': records, 'user_confirmed': [r for r in records if r['source'] == 'user_confirmed'],
              'with_intervening_speaker': [r for r in records if r['intervening_ids']]}
    scores = {k: {field: score(items, field) for field in ('baseline','prediction')} for k, items in slices.items()}
    print(json.dumps(scores, ensure_ascii=False, indent=2))
    if args.json:
        args.json.write_text(json.dumps({'scores': scores, 'boundaries': records}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
