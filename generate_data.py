from pathlib import Path
from analysis_core import simulate,as_csv,CONDITIONS
if __name__=='__main__':
    folder=Path(__file__).parent/'examples';folder.mkdir(exist_ok=True)
    for mode in CONDITIONS:
        (folder/f'{mode}.csv').write_text(as_csv(*simulate(mode,42)),encoding='utf-8')
