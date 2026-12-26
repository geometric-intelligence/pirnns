"""Refresh the local site's frozen experiment inputs from the research outputs."""
import json
from pathlib import Path
import shutil

root=Path(__file__).resolve().parent
source=root.parent/'experiments/sparsity_bcl/results'
target=root/'public/data'
target.mkdir(parents=True,exist_ok=True)
data=json.loads((source/'dashboard_data.json').read_text())
assert len(data['runs'])==195
(target/'sparsity-bcl.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
shutil.copy2(source/'summary.csv', target/'sparsity-bcl.csv')
print(f'Synced {len(data["runs"])} runs to {target}')
