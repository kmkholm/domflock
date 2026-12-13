"""Build data/<ds>_cache.pkl from the raw files in data/ (run once).

python prepare_data.py d1
python prepare_data.py d2
"""
import os, sys, pickle
import data as D

for ds in sys.argv[1:] or ["d1", "d2"]:
    d = D.load(ds)
    pickle.dump(d, open(os.path.join(D.DATA, f"{ds}_cache.pkl"), "wb"))
    print(ds, len(d), "names,", d.fam.nunique() - 1, "families")
