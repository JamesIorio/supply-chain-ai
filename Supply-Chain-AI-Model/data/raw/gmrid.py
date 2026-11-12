import pandas as pd

splits = {'train': 'GMRID_v3-train.csv', 'test': 'GMRID_v3-test.csv'}
df = pd.read_csv("hf://datasets/windchimeran/GMRID/" + splits["train"])