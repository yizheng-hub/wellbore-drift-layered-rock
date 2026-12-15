from synthetic import *
ops=list(dict.fromkeys(op for law in pool() for op in law))
X=design(ops);wf=np.repeat([e['well'] for e in a.edges],3)
def pairs(x):return [p for p in itertools.combinations(range(len(ops)),2) if np.linalg.matrix_rank(x[:,p])==2]
print(len(ops),len(pairs(X)),[pairs(X[wf!=w])==pairs(X) for w in W])
