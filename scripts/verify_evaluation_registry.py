import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, publish, read_config, write_json


def main():
    cfg = read_config()
    run = Run('verify_evaluation_registry', cfg)
    try:
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        essential = ['src/heat_bias/project.py', 'src/heat_bias/rules.py', 'src/heat_bias/pipeline.py',
                     'src/heat_bias/fast_counts.py', 'src/heat_bias/fast_area.py', 'src/heat_bias/source_qc.py',
                     'scripts/study.py']
        expected = None
        evaluations = []
        for year in range(cfg['start_year'], cfg['end_year'] + 1):
            path, pointer = open_pointer(ROOT / 'data/processed' / f'evaluation_{year}.json', cfg, run)
            metadata = json.loads(path.read_text(encoding='utf-8'))
            manifest = json.loads(Path(pointer['manifest']).read_text(encoding='utf-8'))
            code = {item['path']: item['sha256'] for item in manifest['code'] if item['path'] in essential}
            if set(code) != set(essential) or (expected is not None and code != expected):
                raise AssertionError(f'Evaluation implementation changed in {year}')
            expected = code
            if metadata['year'] != year or metadata['support_sha256'] != digest(support_path):
                raise AssertionError('Year or fixed support mismatch')
            for key in ('table', 'counts'):
                if digest(Path(metadata[key])) != metadata[key + '_sha256']:
                    raise AssertionError('Evaluation output changed: ' + key)
            evaluations.append(dict(year=year, description=str(path), sha256=digest(path), run_id=pointer['run_id']))
            run.guard.check()
        output = ROOT / 'data/processed' / run.id / 'evaluation_registry.json'
        write_json(output, dict(status='matched_implementation_and_support', support=str(support_path),
                                support_sha256=digest(support_path), evaluations=evaluations,
                                essential_scientific_code_sha256=expected,
                                note='Implementation consistency does not itself establish scientific acceptance.'))
        run.output(output)
        run.finish()
        publish(ROOT / 'data/processed/evaluation_registry_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
