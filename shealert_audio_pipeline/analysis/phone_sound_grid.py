"""Grid over the app's sound rules on the phone's score diary (2026-12-26). Usage, from shealert_audio_pipeline/analysis:
  py -3.12 phone_sound_grid.py DIARY_DIR   (needs diary_20261221/22/23.csv, diary_20261226.csv and events.csv)
Grid over the sound rules (Standard, motion unchanged). Selection rule declared before running (2026-12-26):
keep settings that catch all 9 live shouted words, >= 11/20 P-select clips and >= 1/3 live screams (the final app's
counts); choose the fewest everyday alarms/h (21-23 Dec, 7.98 h); ties -> fewer strong; ties -> lower thresholds.
P-test (fold 0) and normal talk are reported only, never used to choose."""
import sys, itertools; sys.path.insert(0,'.')
import replay_score_diary as r, pandas as pd
from dataclasses import replace
D=(sys.argv[1].rstrip('/\\') + '/') if len(sys.argv) > 1 else '../../_handoff/phone_diary_2026-12-26/'
ev=r.read_diary([D+f for f in ['diary_20261221.csv','diary_20261222.csv','diary_20261223.csv']])
s=r.read_diary([D+'diary_20261226.csv'])
e=r.read_event_table(D+'events.csv')
H=r.protected_hours(ev)
e['grp']=e.scene.map(lambda x: 'words' if x.startswith('L-') else x); e.loc[e.detail=='scream','grp']='scream'
std=replace(r.CURRENT,motion_check=None)
rows=[]
for st,sk,mt,mk in itertools.product([0.8377,0.86,0.88,0.90,0.92],[1,2],[0.7351,0.76,0.78,0.80,0.82,0.84,0.86,0.88],[3,4]):
    c=replace(std,name='g',strict=r.Point(st,sk,4),medium=r.Point(mt,mk,4))
    al=r.replay(ev,c).alarms; sa=r.replay(s,c).alarms
    row=dict(strict_t=st,strict_k=sk,med_t=mt,med_k=mk,false_h=round(len(al)/H,2),strong_h=round(sum(k=='SOS' for _,k,_ in al)/H,2))
    for g in ['words','scream','N','P-select','P-test']:
        sub=e[e.grp==g]; row[g]=sum(any(a<=t<=b for t,_,_ in sa) for a,b in zip(sub.start_ms,sub.until_ms))
    rows.append(row)
g=pd.DataFrame(rows); import os; os.makedirs(D+'out',exist_ok=True); g.to_csv(D+'out/grid_sound_rules.csv',index=False)
ok=g[(g.words>=9)&(g['P-select']>=11)&(g.scream>=1)].sort_values(['false_h','strong_h','strict_t','med_t'])
pd.set_option('display.width',250)
print('kept',len(ok),'of',len(g)); print(ok.head(15).to_string(index=False))
print('\nfinal app row:'); print(g[(g.strict_t==0.8377)&(g.strict_k==1)&(g.med_t==0.7351)&(g.med_k==3)].to_string(index=False))
