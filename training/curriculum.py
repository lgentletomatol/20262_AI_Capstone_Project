"""Deterministic tool-balanced order without duplicating or dropping examples."""
import random
from collections import defaultdict
PRIORITY_WEIGHTS={name:2 for name in ('thread','hole','delete_faces','measure_capacity','clip_body','compare_bodies','apply_body','transform_body','request_tool_group','final_report')}
def balanced_order(examples,seed=71):
    pools=defaultdict(list)
    for example in examples:pools[example['tool']].append(example)
    rng=random.Random(seed);names=sorted(pools);rng.shuffle(names)
    for values in pools.values():rng.shuffle(values)
    cycle=[name for name in names for _ in range(PRIORITY_WEIGHTS.get(name,1))];out=[]
    while len(out)<len(examples):
        for name in cycle:
            if pools[name]:out.append(pools[name].pop())
    return out
