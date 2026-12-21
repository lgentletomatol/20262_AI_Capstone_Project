"""Compare recorded initial shape observations with current program replay.

This audit does not discard data: differences need diagnosis before quarantine.
Extra bookkeeping fields in newer get_model responses are intentionally ignored.
"""
import argparse,json
from pathlib import Path
from training.batch import atomic

KEYS=('units','bbox','volume','features','faces')


def first_saved(row):
    replies={m.get('tool_call_id'):m.get('content') for m in row['messages'] if m.get('role')=='tool'}
    for message in row['messages']:
        for call in message.get('tool_calls',[]):
            if call['function']['name']=='get_model':return json.loads(replies[call['id']])
    raise ValueError('No initial model observation')


def first_current(events):
    for e in events:
        d=e.get('data',{})
        if e.get('kind')=='tool' and d.get('name')=='get_model' and not d.get('is_error'):
            return json.loads(next(c['text'] for c in d['content'] if c.get('type')=='text'))
    raise ValueError('No current model observation')


def compare(before,now):
    differences=[]
    for key in KEYS:
        old,new=before.get(key),now.get(key)
        if old==new:continue
        if key in ('features','faces'):
            a={v['id']:v for v in old or []};b={v['id']:v for v in new or []}
            differences.append({'field':key,'removed_ids':sorted(set(a)-set(b)),'added_ids':sorted(set(b)-set(a)),'changed_ids':[k for k in a.keys()&b.keys() if a[k]!=b[k]]})
        else:differences.append({'field':key,'before':old,'now':new})
    return differences


def run(replay,out):
    replay=Path(replay);scanned=0;different=[];errors=[]
    for line in (replay/'ledger.jsonl').read_text().splitlines():
        item=json.loads(line);ident=item['id'];case=Path(item['out'])
        try:
            row=json.loads((replay/'rows'/(ident+'.json')).read_text());old=first_saved(row);current=first_current(json.loads((case/'events.json').read_text()))
            diff=compare(old,current);scanned+=1
            if diff:different.append({'id':ident,'provenance':row.get('provenance'),'family':row.get('family'),'replay_passed':item.get('passed'),'trace_path':row.get('trace_path'),'differences':diff})
        except (OSError,ValueError,KeyError,StopIteration) as e:errors.append({'id':ident,'error':repr(e)})
    result={'scanned_completed_records':scanned,'different_initial_observations':len(different),'differences':different,'errors':errors,'scope':'Initial get_model core fields only; read-only differences, not automatic semantic rejection or all-tool-output certification.'}
    atomic(Path(out),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(a.replay,a.out);print(json.dumps({k:v for k,v in r.items() if k not in ['differences','errors']},ensure_ascii=False),flush=True)
