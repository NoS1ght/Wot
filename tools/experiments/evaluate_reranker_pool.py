"""Replay local Qwen reranker scores on an existing candidate pool, before source verification."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def broaden(selected, channels, *, positive_odds=3.0, relative_fraction=.6):
    """Preserve baseline IDs; combine score slope and raw yes/no evidence per channel."""
    if positive_odds is not None and (not math.isfinite(positive_odds) or positive_odds <= 0):
        raise ValueError('positive_odds must be positive and finite')
    if not 0 <= relative_fraction <= 1:
        raise ValueError('relative_fraction must be in [0,1]')
    output = dict.fromkeys(selected)
    if any(type(mid) is not int for mid in output):
        raise ValueError('expected integer memory IDs')
    threshold = positive_odds / (1 + positive_odds) if positive_odds is not None else None
    strong = []
    for channel in ('linked', 'caption'):
        scores = {}
        for raw_id, value in channels[channel].items():
            mid = int(raw_id)
            if mid in scores or type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError('expected unique IDs and finite yes/no scores between zero and one')
            scores[mid] = value
        if not scores:
            continue
        order = sorted(scores,key=lambda mid:(-scores[mid],mid))
        logits = []
        for mid in order:
            prob = min(1-1e-5,max(1e-5,scores[mid]))
            logits.append(math.log(prob/(1-prob)))
        background = median(logits)
        spread = logits[0] - background
        if spread > .001:
            output.update(dict.fromkeys(mid for mid,z in zip(order,logits) if z >= background + relative_fraction*spread))
        if threshold is not None:
            strong.extend(mid for mid in order if scores[mid] >= threshold)
    output.update(dict.fromkeys(strong))
    return list(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True,help='JSON with cases keyed by question, each containing selected IDs')
    parser.add_argument('--scores',type=Path,nargs='+',required=True,help='Per-question linked and caption score maps')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--relative-fraction',type=float,default=.6)
    parser.add_argument('--positive-odds',type=float,default=3.)
    parser.add_argument('--relative-only',action='store_true')
    args = parser.parse_args()
    base = json.loads(args.baseline.read_text(encoding='utf-8-sig'))['cases']
    scores = {}
    for path in args.scores:
        batch = json.loads(path.read_text(encoding='utf-8-sig'))
        if scores.keys() & batch.keys():
            raise ValueError('duplicate question across score files')
        scores.update(batch)
    result = {key:broaden(case['selected'],scores[key],relative_fraction=args.relative_fraction,
                          positive_odds=None if args.relative_only else args.positive_odds) for key,case in base.items()}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
