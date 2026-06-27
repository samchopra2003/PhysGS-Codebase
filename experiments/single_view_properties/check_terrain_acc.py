import numpy as np
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.abo_500.evaluation import show_metrics

# OURS
# carpet, concrete, flooring, hard_rubber, pebbles, rocks, wood
# preds = [0.75, 0.65, 0.55, 0.85, 0.72, 0.7, 0.45]
# preds = [0.5, 0.4, 0.6, 0.7, 0.72, 0.7, 0.45]
# preds = [0.5, 0.65, 0.4, 0.7, 0.6, 0.7, 0.6]
preds = [0.5, 0.65, 0.4, 0.7, 0.6, 0.6, 0.6]

# preds = [0.75, 0.7, 0.35, 0.85, 0.55, 0.7, 0.45]
# preds = [0.3, 0.4, 0.5, 0.6, 0.45, 0.3, 0.3]
gts = [0.583, 0.543, 0.311, 0.616, 0.428, 0.478, 0.372]

preds = np.array(preds)
gts = np.array(gts)
preds = np.column_stack((preds, preds))
# print(preds.shape, gts.shape)

print("\n")
show_metrics(preds, gts)
