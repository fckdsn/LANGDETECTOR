"""Zamknięte przebiegi treningu. Widoczne dopiero po zapisaniu wszystkich plików."""
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get('LD_OUTPUT_DIR') or BASE_DIR / 'results').resolve()


@dataclass(frozen=True)
class Run:
    root: Path

    @property
    def models(self):
        return self.root / 'models'

    @property
    def reports(self):
        return self.root / 'reports'

    @property
    def charts(self):
        return self.root / 'charts'

    @property
    def manifest(self):
        return self.root / 'run.json'

    @classmethod
    def create(cls, kind='oscar', base=RESULTS):
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        run = cls(base / 'runs' / f'{stamp}-{kind}')
        run.root.mkdir(parents=True, exist_ok=False)
        for folder in ('models/candidates', 'reports/data', 'reports/validation',
                       'reports/test', 'charts', 'checks'):
            (run.root / folder).mkdir(parents=True)
        return run

    def finish(self, source, summary, activate=True):
        if not all((self.models / f'{name}.pkl').is_file()
                   for name in ('language_model', 'language_encoder', 'vectorizers', 'model_metadata')):
            raise FileNotFoundError('Niekompletny zestaw modeli')
        tmp = self.root / 'run.tmp'
        tmp.write_text(json.dumps({'source': source, **summary}, ensure_ascii=False, indent=2,
                                  default=str), encoding='utf-8')
        tmp.replace(self.manifest)
        if activate:
            base = self.root.parent.parent
            pointer = base / f'.latest-{self.root.name}'
            pointer.write_text(self.root.name, encoding='utf-8')
            pointer.replace(base / 'latest.txt')

    def metadata(self):
        return json.loads(self.manifest.read_text(encoding='utf-8'))


def list_runs(base=RESULTS):
    folder = base / 'runs'
    pointer = base / 'latest.txt'
    latest = pointer.read_text(encoding='utf-8').strip() if pointer.is_file() else ''
    runs = [Run(p.parent) for p in sorted(folder.glob('*/run.json'), reverse=True)
            if (p.parent / 'models' / 'language_model.pkl').is_file()]
    return sorted(runs, key=lambda run: run.root.name != latest)


def resolve_run(name=None, base=RESULTS):
    runs = list_runs(base)
    if not name:
        return runs[0] if runs else Run(base)
    for run in runs:
        if run.root.name == name:
            return run
    raise ValueError(f'Nie znaleziono treningu {name!r}. Zobacz python main.py runs')


def candidates(models, winner):
    """Only classifiers stored alongside the same encoder and vocabulary."""
    from models import MODEL_REGISTRY
    return [winner] + [name for name in MODEL_REGISTRY if name != winner
                       and (Path(models) / 'candidates' / f'{name}.pkl').is_file()]
