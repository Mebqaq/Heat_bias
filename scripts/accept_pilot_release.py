import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, publish, read_config, write_json


def verified_report(path, stage, cfg):
    path = Path(path).resolve()
    manifest_path = ROOT / 'runs' / path.stem / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    outputs = [item for item in manifest['outputs'] if Path(item['path']).resolve() == path]
    if (manifest['status'] != 'completed' or manifest['stage'] != stage
            or manifest['config_sha256'] != cfg['_sha256'] or len(outputs) != 1
            or outputs[0]['sha256'] != digest(path)):
        raise ValueError(f'Unverified report for stage {stage}: {path}')
    report = json.loads(path.read_text(encoding='utf-8'))
    if not report.get('passed'):
        raise ValueError(f'Report did not pass: {path}')
    return path, report, manifest_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot-report', type=Path, required=True)
    parser.add_argument('--audit-report', type=Path, required=True)
    args = parser.parse_args()
    cfg = read_config()
    run = Run('pilot_acceptance', cfg)
    try:
        pilot_path, pilot, pilot_manifest = verified_report(args.pilot_report, 'pilot', cfg)
        audit_path, audit, audit_manifest = verified_report(args.audit_report, 'independent_pilot_audit', cfg)
        expected_windows = [(48, 40), (744, 744), (744, 744)]
        observed_windows = [(item['calendar_hours'], item['source_hours']) for item in pilot['windows']]
        if observed_windows != expected_windows:
            raise AssertionError('Pilot calendar coverage is incomplete')
        if any(sum(item['audited_HLFC'][index] for item in pilot['windows']) == 0 for index in range(4)):
            raise AssertionError('Pilot did not contain all four classification states')
        if (audit['finite_grid_hours'] < 300 or audit['max_temperature_difference_c'] > 1e-9
                or audit['max_utci_difference_c'] > 1e-9
                or audit['utci_targets_c'] != cfg['utci_targets_c']
                or audit['temperature_thresholds_c'] != cfg['temperature_thresholds_c']):
            raise AssertionError('Independent raw-data audit is incomplete or inconsistent')
        catalog, _ = open_pointer(ROOT / 'data/catalog/current.json', cfg, run)
        spatial, _ = open_pointer(ROOT / 'data/interim/spatial/current.json', cfg, run)
        spatial_info = json.loads(spatial.read_text(encoding='utf-8'))
        if spatial_info['catalog_sha256'] != digest(catalog):
            raise ValueError('Spatial weights and source catalog do not match')
        for path in (pilot_path, pilot_manifest, audit_path, audit_manifest, catalog, spatial):
            run.input(path)
        output = ROOT / 'results/reports' / f'{run.id}.json'
        write_json(output, dict(status='accepted', kind='pilot_acceptance', catalog=str(catalog),
                                catalog_sha256=digest(catalog), spatial=str(spatial),
                                spatial_sha256=digest(spatial),
                                evidence=dict(pilot=dict(report=str(pilot_path), sha256=digest(pilot_path)),
                                              independent_pilot_audit=dict(report=str(audit_path), sha256=digest(audit_path))),
                                claim='data and numerical validation only'))
        run.output(output)
        run.finish()
        publish(ROOT / 'data/processed/pilot_acceptance_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
