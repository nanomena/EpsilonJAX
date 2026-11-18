# SPDX-License-Identifier: GPL-3.0-only
"""Audit retained Java transition counts without playing or executing a policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    paths=sorted({file for path in args.fixtures for file in (path.rglob('*.npz') if path.is_dir() else [path])})
    values=[];digest=hashlib.sha256()
    for path in paths:
        with np.load(path,allow_pickle=False) as fixture:
            counts=np.asarray(fixture['ROW_COLUMN'][:,5],np.int32)
        values.extend(counts.tolist())
        digest.update(path.name.encode());digest.update(counts.tobytes())
    if not values or min(values)<1:
        raise ValueError('Expected positive real decision transition counts.')
    counts=np.asarray(values)
    report=dict(files=len(paths),decisions=len(counts),mean=float(counts.mean()),
        p99=int(np.percentile(counts,99,method='higher')),maximum=int(counts.max()),
        histogram=np.bincount(counts).tolist(),counts_sha256=digest.hexdigest(),
        capacity_counts={str(cap):int(((counts>low)&(counts<=cap)).sum())
                         for low,cap in zip((0,32,64,128,192),(32,64,128,192,352))})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key!='histogram'}),flush=True)


if __name__=='__main__':
    main()
