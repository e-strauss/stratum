from helper import get_pipeline
import sys
from sklearn.metrics import make_scorer, mean_squared_error, r2_score
from sklearn.model_selection import KFold, ShuffleSplit

file = sys.argv[1]
pre_process = sys.argv[2]
model = sys.argv[3]

pipeline = get_pipeline(file=file, pre_process=pre_process, model=model)
pipeline.skb.draw_graph().open()


cv = 3
cv = ShuffleSplit(n_splits=1,test_size=0.2,random_state=42) if cv == 1 else KFold(n_splits=cv, shuffle=True, random_state=42)
scorer = make_scorer(r2_score)
search = pipeline.skb.make_grid_search(cv=cv, n_jobs=1, fitted=True, scoring=scorer)

print(search.results_)