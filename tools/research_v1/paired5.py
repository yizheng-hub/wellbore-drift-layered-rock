from repeat import *
calls=pd.read_csv(out/'repeat_calls.csv',dtype={'key':str}).set_index('key')
rows=[]
for i,w in enumerate(W):
 for label,key in [('rank',order[i]),('none','none')]:
  ls=seed+[canon(l) for l in json.loads(calls.loc[key,'candidates'])[:2]]
  assert len(ls)==5
  idx,sq,t=select(ls,w)
  rows.append([i,label,idx+1,sq,t])
d=pd.DataFrame(rows,columns='fold mode pick mse seconds'.split())
d.to_csv(out/'paired5.csv',index=False)
print(np.sqrt(d.groupby('mode').mse.mean()))
