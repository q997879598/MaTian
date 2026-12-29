"""Run the official-metric comparison once training has committed the final expert."""
import os
from pathlib import Path
import subprocess
import sys
import time

from backup_maritime_261129 import backup

RUN = Path('outputs/segman_dino_recall_261129')


def main():
    pid = int((RUN/'pid_train_261129.txt').read_text())
    while not (RUN/'expert_261129.pth').is_file():
        try:
            os.kill(pid,0)
            if Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':
                raise ProcessLookupError(pid)
        except (ProcessLookupError, FileNotFoundError):
            raise RuntimeError('Training exited before an expert was saved. See training_261129.log.')
        time.sleep(10)
    subprocess.run([sys.executable,'-u','tools/evaluate_maritime_261129.py'],check=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        backup('interrupted','训练或自动评估中断，查看 training_261129.log 和 evaluation_261129.log。'+str(exc))
        raise
