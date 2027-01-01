"""compare_numbers.py — which thesis numbers changed between two thesis_numbers.json files (at 2 decimals).

    python compare_numbers.py OLD.json NEW.json [decimals]
Prints every number that differs after rounding (default 2 decimals, as in the thesis) and how many were compared.
"""
import json, sys


def flat(x, key=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f'{key} / {k}' if key else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f'{key}[{i}]')
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield key, float(x)


old = dict(flat(json.load(open(sys.argv[1]))))
new = dict(flat(json.load(open(sys.argv[2]))))
nd = int(sys.argv[3]) if len(sys.argv) > 3 else 2
both = sorted(set(old) & set(new))
diff = [(k, old[k], new[k]) for k in both if round(old[k], nd) != round(new[k], nd)]
print(f'{len(both)} numbers compared, {len(diff)} differ at {nd} decimals')
for k, a, b in diff:
    print(f'  {k}:  {a:.4g} -> {b:.4g}')
