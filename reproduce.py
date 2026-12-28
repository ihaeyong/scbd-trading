"""Rebuild model selection and SCBD alarms, then aggregate archived comparators and risk."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import numpy as np
from scbd import log_bf

DATA = Path(__file__).resolve().parent / 'data'


def read(name):
    with (DATA / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def load_phase(name):
    rows = read(name)
    return {src: {k: np.array([r[k] for r in rows if r['source'] == src],
                              dtype=str if k == 'month' else int)
                  for k in rows[0] if k != 'source'}
            for src in ('macroB', 'industryB')}


def select():
    calm = load_phase('calm')
    chosen = set()
    for row in read('selection'):
        d = calm[row['source']]
        a, b = d[row['a']], d[row['b']]
        gap = np.mean(b == d['rule']) - np.mean(a == d['rule'])
        def dist(x, g):
            return np.bincount(x[d['group'] == g], minlength=4) / np.sum(d['group'] == g)
        tv = np.mean([abs(dist(a, g) - dist(b, g)).sum()/2 for g in range(6)])
        take = abs(gap) < .1 and tv >= .2
        assert take == (row['chosen'] == 'True')
        assert abs(gap-float(row['gap'])) <= .000051 and abs(tv-float(row['tv'])) <= .000051
        if take:
            chosen.add((row['source'], row['a'], row['b']))
    assert len(chosen) == 18
    return chosen


def main():
    chosen = select()
    data = load_phase('window')
    windows = json.loads((DATA/'windows.json').read_text())
    null, switches, selected = [], [], []
    for row in read('cases'):
        src, a, b = (row[k] for k in ('source','old','new'))
        d = data[src]
        start, end = windows[row['event']]
        ref_start = str(int(start[:4])-2) + start[4:]
        month = d['month']
        ref = (month >= ref_start) & (month < start)
        test = (month >= start) & (month <= end)
        expected = 285 if (src, start) == ('macroB', '2020-03') else 288
        assert ref.sum() == expected and test.sum() == int(row['n'])
        score = log_bf(d['group'][None,ref], d[a][None,ref],
                       d['group'][None,test], d[b][None,test], G=6)[0]
        hit = np.flatnonzero(score >= np.log(20))
        assert int(row['scbd']) == (hit[0]+1 if hit.size else 0)
        (null if a == b else switches).append(row)
        keep = (src, *sorted((a,b))) in chosen and test.sum() >= 300
        assert keep == bool(int(row['selected']))
        if keep:
            selected.append(row)
    assert (len(null),len(switches),len(selected)) == (96,672,108)
    long = [r for r in switches if int(r['n']) >= 300]
    methods = ['scbd','adwin','error_cusum','strata_cusum','repeated']
    def hits(rows,m):
        return sum(int(r[m]) > 0 for r in rows)
    assert [hits(rows,'scbd') for rows in (null,selected,long,switches)] == [6,106,279,499]
    assert [hits(selected,m) for m in methods[1:3]] == [14,28]
    print('Method | FA/96 | selected/108 | long/336 | all/672 | mean capped delays (long, all)')
    for m in methods + ['matched_'+k for k in methods if k != 'adwin']:
        print(m, *[hits(rows,m) for rows in (null,selected,long,switches)],
              *[round(mean(int(r[m]) or int(r['n']) for r in rows)) for rows in (long,switches)])
    portfolios = [r for r in read('portfolios') if int(r['n']) >= 300]
    assert len(portfolios) == 108
    print('Exposure gap and annual tracking error (%)',
          *[round(100*median(float(r[k]) for r in portfolios),2) for k in ['gap','te']])
    print('Residual exposure (%)',*[round(100*mean(float(r[k]) for r in portfolios),1)
          for k in ('SCBD (class, strength)','ADWIN errors','CUSUM errors')])
    print('Policy | risk | costs for (q,c) = (.01,1), (.01,10), (.1,1), (.1,10)')
    risk = {m:mean(float(r['risk_'+m]) for r in switches) for m in methods+['none']}
    for m,k in risk.items():
        f,h = (hits(rows,m)/len(rows) if m != 'none' else 0 for rows in (null,switches))
        print(m,round(k,2),*[round(q*k+c*((1-q)*f+q*h),2) for q in [.01,.1] for c in [1,10]])
        if m == 'scbd':
            cost = .01*(risk['none']-k)/(.99*f+.01*h)
            assert round(cost,2) == 16.67
            print('Break-even at q=1% (bp)',round(cost,2))


if __name__ == '__main__':
    main()
