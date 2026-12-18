from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
import tomllib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source_fingerprint(path: Path) -> dict:
    path = Path(path).resolve()
    stat = path.stat()
    with path.open('rb') as stream:
        first = stream.read(1024 * 1024)
        stream.seek(max(0, stat.st_size - 1024 * 1024))
        last = stream.read(1024 * 1024)
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                edge_sha256=hashlib.sha256(first + last).hexdigest(),
                hash_scope='first_1MiB_plus_last_1MiB_not_full_file')


def validate_sources(records: list[dict]) -> None:
    for record in records:
        if source_fingerprint(Path(record['path'])) != record:
            raise ValueError(f"Source changed: {record['path']}")


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    json.loads(temporary.read_text(encoding='utf-8'))
    os.replace(temporary, path)


def read_config(path: Path | None = None) -> dict:
    path = path or ROOT / 'config/study.toml'
    cfg = tomllib.loads(Path(path).read_text(encoding='utf-8'))
    if cfg['schema_version'] != 3 or cfg['study_id'] != 'heat_identification_v3':
        raise ValueError('Only the new v3 study configuration is accepted')
    if cfg['start_year'] > cfg['end_year']:
        raise ValueError('Study years are in the wrong order')
    if not 0 < cfg['minimum_annual_valid_fraction'] <= 1 or not 0 < cfg['minimum_city_area_coverage_fraction'] <= 1:
        raise ValueError('Invalid coverage fraction')
    for name in ('utci_targets_c','temperature_thresholds_c'):
        values=cfg[name]
        if not values or values != sorted(set(values)):
            raise ValueError(f'{name} must be unique and increasing')
    if cfg['primary_utci_c'] not in cfg['utci_targets_c'] or cfg['primary_temperature_c'] not in cfg['temperature_thresholds_c']:
        raise ValueError('Primary comparison is absent from fixed thresholds')
    if cfg['primary_disagreement_denominator'] != 'all_jointly_valid_hours':
        raise ValueError('Primary disagreement denominator must match the user decision')
    cfg['_config_path'] = str(Path(path).resolve())
    cfg['_sha256'] = digest(path)
    return cfg


def resolve_source(value: str) -> Path:
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    if any(part.lower().startswith('archive_') for part in path.parts):
        raise ValueError('Archived experiments cannot be used as new analysis inputs')
    return path


class ResourceGuard:
    def __init__(self, cfg: dict):
        import psutil
        self.psutil = psutil
        self.process = psutil.Process()
        options = cfg['runtime']
        self.max_rss = options['max_rss_gib'] * 2**30
        self.min_available = options['minimum_available_gib'] * 2**30
        if hasattr(self.process, "cpu_affinity"):
            allowed = self.process.cpu_affinity()
            self.process.cpu_affinity(allowed[:options["cpu_limit"]])
        if os.name == 'nt':
            self.process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        self.peak_rss = 0
        self.check()

    def check(self):
        rss = self.process.memory_info().rss
        available = self.psutil.virtual_memory().available
        self.peak_rss = max(rss, self.peak_rss)
        if rss > self.max_rss or available < self.min_available:
            raise MemoryError(f'Resource limit reached: RSS={rss}, available={available}')


class Run:
    def __init__(self, stage: str, cfg: dict):
        self.cfg = cfg
        self.id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f') + '_' + stage
        self.directory = ROOT / 'runs' / self.id
        self.directory.mkdir(parents=True)
        self.guard = ResourceGuard(cfg)
        self.outputs = []
        self.started = time.monotonic()
        self.record = dict(run_id=self.id, study_id=cfg['study_id'], stage=stage, status='running',
                           started_utc=datetime.now(timezone.utc).isoformat(), config_sha256=cfg['_sha256'],
                           executable=sys.executable, command=sys.argv, inputs=[], outputs=[])
        shutil.copyfile(cfg['_config_path'], self.directory / 'study.toml')
        code = []
        for folder in ('src', 'scripts', 'tests'):
            for path in sorted((ROOT / folder).rglob('*')):
                if path.is_file() and path.suffix in ('.py', '.ps1'):
                    relative = path.relative_to(ROOT)
                    destination = self.directory / 'source' / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
                    code.append(dict(path=relative.as_posix(), sha256=digest(path)))
        self.record['code'] = code
        self.handler = logging.FileHandler(self.directory / 'run.log', encoding='utf-8')
        self.handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logging.getLogger().addHandler(self.handler)
        write_json(self.directory / 'manifest.json', self.record)

    def input(self, path: Path):
        self.record['inputs'].append(dict(path=str(Path(path).resolve()), sha256=digest(path)))

    def output(self, path: Path):
        path = Path(path).resolve()
        if not path.is_relative_to(ROOT) or any(p.startswith('archive_') for p in path.parts):
            raise ValueError('Output outside active workspace')
        self.outputs.append(path)

    def finish(self, error=None):
        try:
            self.record.update(status='failed' if error else 'completed',
                               elapsed_seconds=time.monotonic() - self.started,
                               peak_rss_bytes=self.guard.peak_rss,
                               finished_utc=datetime.now(timezone.utc).isoformat())
            if error:
                self.record['error'] = repr(error)
            else:
                self.record['outputs'] = [dict(path=str(p), bytes=p.stat().st_size, sha256=digest(p)) for p in self.outputs]
            write_json(self.directory / 'manifest.json', self.record)
        finally:
            logging.getLogger().removeHandler(self.handler)
            self.handler.close()


def publish(pointer: Path, artifact: Path, run: Run, **details):
    if run.record['status'] != 'completed':
        raise ValueError('Only completed runs can be published')
    write_json(pointer, dict(study_id=run.cfg['study_id'], config_sha256=run.cfg['_sha256'],
                             run_id=run.id, manifest=str(run.directory / 'manifest.json'),
                             artifact=str(artifact.resolve()), sha256=digest(artifact), **details))


def open_pointer(pointer: Path, cfg: dict, run: Run | None = None) -> tuple[Path, dict]:
    info = json.loads(Path(pointer).read_text(encoding='utf-8'))
    if info['study_id'] != cfg['study_id'] or info['config_sha256'] != cfg['_sha256']:
        raise ValueError(f'Pointer belongs to a different study/config: {pointer}')
    artifact = resolve_source(info['artifact'])
    if digest(artifact) != info['sha256']:
        raise ValueError(f'Artifact checksum mismatch: {artifact}')
    manifest = json.loads(resolve_source(info['manifest']).read_text(encoding='utf-8'))
    if manifest['status'] != 'completed' or manifest['run_id'] != info['run_id']:
        raise ValueError('Incomplete or inconsistent input run')
    if run:
        run.input(pointer)
    return artifact, info

def load_generated(pointer, cfg, run):
    path, _ = open_pointer(ROOT / pointer, cfg, run)
    run.input(path)
    return path


def annual_count_sources(cfg, run):
    pointer = 'data/processed/evaluation_acceptance_current.json'
    report = json.loads(load_generated(pointer, cfg, run).read_text(encoding='utf-8'))
    if report['status'] != 'accepted_annual_evaluations':
        raise ValueError('Annual evaluations have not been accepted')
    output = []
    for item in report['evaluation_sources']:
        path = Path(item['description'])
        if digest(path) != item['sha256']:
            raise ValueError(f'Changed annual evaluation: {path}')
        evaluation = json.loads(path.read_text(encoding='utf-8'))
        if evaluation['support_sha256'] != report['support_sha256']:
            raise ValueError(f'Fixed support mismatch: {path}')
        output.append(dict(year=item['year'], evaluation=dict(path=str(path), sha256=item['sha256']),
                           counts=dict(path=evaluation['counts'], sha256=evaluation['counts_sha256'])))
    return output
