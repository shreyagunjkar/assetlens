"""Recall is fraction of all labelled relevant assets; Hit@k is separately reported."""
def score(ranked, positives):
    positives=set(positives)
    if not positives: raise ValueError("Unanswerable queries need separate rejection evaluation")
    hits=[int(x in positives) for x in ranked]
    out={f"recall@{k}":sum(hits[:k])/len(positives) for k in (1,5,10)}
    out.update({f"hit@{k}":float(any(hits[:k])) for k in (1,5,10)})
    out["mrr"]=next((1/(i+1) for i,v in enumerate(hits) if v),0.)
    return out
