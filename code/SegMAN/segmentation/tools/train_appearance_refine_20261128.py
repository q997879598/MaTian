"""Restart the November 27 appearance experiment after a patched normal-entry ablation."""
from pathlib import Path
import time
import train_appearance_refine_20261127 as original


def wait_for_updated_ablation(_):
    path = Path('outputs/segman_b_scale_refine_20261127/ablations_20261128.json')
    while not path.is_file():
        time.sleep(4)


if __name__=='__main__':
    original.wait_for=wait_for_updated_ablation
    original.main()
