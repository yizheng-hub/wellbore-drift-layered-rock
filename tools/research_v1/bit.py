from operation_coverage import df,a,out,pd
import numpy as np
w=a.windows()
w=w[w.common] if 'common' in w else w[w.L<=150].merge(w[w.L==150][['section','md']],on=['section','md'],validate='m:1')
w=w.merge(df[['well','section','lo','hi','bit']],on=['section','well'])
w=w[(w.lo<=w.md)&(w.md<w.hi)].copy()
assert len(w)==416
w['stable']=[not ((df.section==r.section)&(df.lo<r.md+r.L)&(df.hi>r.md)&(df.bit!=r.bit)).any() for r in w.itertuples()]
def summary(w):
 z=w.groupby(['bit','L']).agg(n=('L','size'),wells=('well','nunique'),single=('single_strike','mean'),fixed=('fixed_strike','mean'),N=('single','mean'),NS=('fixed','mean'))
 z['strike_gain']=100*(1-np.sqrt(z.fixed/z.single))
 z['en_gain']=100*(1-np.sqrt(z.NS/z.N))
 return z
z=summary(w);z.to_csv(out/'bit_origin.csv')
print(z.xs(150,level=1)[['wells','n','strike_gain','en_gain']])
z=summary(w[w.stable]);z.to_csv(out/'bit_stable.csv')
print(z.xs(150,level=1)[['wells','n','strike_gain','en_gain']])
