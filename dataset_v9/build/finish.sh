#!/bin/bash
# stop the general pass once enough tasks exist, then spend the remaining parts on edits of existing features
cd "$(dirname "$0")"; source ../v8_en2_off/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P0=$(pgrep -o -f 'gen.py all.jobs')
while kill -0 $P0 2>/dev/null; do
  n=$(grep -c '"id": "N_[0-9]*", "ok": true' gen.log); [ "$n" -ge 10300 ] && { pkill -TERM -P $P0; kill $P0; break; }; sleep 10
done
sleep 3; python3 - <<'P'
import json,re
done={json.loads(l)['id'] for l in open('gen.log')};o=open('focus.jobs','w');n=0
for l in open('train.jobs'):
    j=json.loads(l)
    if j['id'] in done:continue
    ids={x['id'][0] for x in json.load(open(j['path']))['model_before']['features']}
    if ids&set('HBR'):j.update(id='N_F'+j['id'][2:],focus=True,n=[1,1,2,2,3][n%5]);o.write(json.dumps(j)+'\n');n+=1
print('focus jobs',n)
P
nice -n 12 $PY gen.py focus.jobs gen.log 40 3000
echo ALLDONE
