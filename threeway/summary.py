import json,statistics as st,collections,csv
sets=[json.load(open('%d.json'%s)) for s in (12,73,319)]
names=['pandas','redframe','polars']
assert all(len(d['runs'])==47 and d['cpu']==sets[0]['cpu'] for d in sets)
wins=collections.Counter()
with open('results.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['#','Rows','Missing','Test','pandas ms','RedFrame ms','Polars ms','Winner'])
 for i,g in enumerate(zip(*(d['runs'] for d in sets)),1):
    assert len({(r['rows'],r['nan_fraction'],r['case']) for r in g})==1
    a=g[0]
    for r in g:
        for key in names:
            t=r[key+'_samples']
            assert len(t)==12 and st.median(t)==r[key+'_ms']
    v=[st.median(r[k+'_ms'] for r in g) for k in names]
    best=v.index(min(v));wins[names[best]]+=1
    w.writerow([i,a['rows'],a['nan_fraction'],a['case'],*v,names[best]])
    fmt='.4f' if a['rows']==10000 else '.3f'
    print(i,a['case'],' '.join(('*' if x==min(v) else '')+format(x,fmt) for x in v))
print(wins)
