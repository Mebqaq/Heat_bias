import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
import argparse
import logging
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, read_config, publish


def execute(command, cfg, year=None):
    run = Run(command if year is None else f'{command}_{year}',cfg)
    try:
        if command == 'inventory':
            from heat_bias.sources import inventory
            artifact = inventory(cfg,run)
            pointer = ROOT/'data/catalog/current.json'
        else:
            from heat_bias import pipeline
            artifact, pointer = getattr(pipeline,command)(cfg,run,year=year)
        run.finish()
        if pointer:
            publish(pointer,artifact,run)
        logging.info('Completed %s: %s',run.id,artifact)
        print(str(run.directory/'manifest.json'),flush=True)
    except BaseException as error:
        logging.exception('Run failed: %s',run.id)
        run.finish(error)
        raise


def main():
    parser = argparse.ArgumentParser(description='v3 heat identification study; fresh raw inputs')
    parser.add_argument('command', choices=['inventory','weights','pilot','pairs','support','evaluate'])
    parser.add_argument('--year',type=int)
    parser.add_argument('--config',type=Path,default=ROOT/'config/study.toml')
    args = parser.parse_args()
    if (args.command in ('pairs','evaluate')) != (args.year is not None):
        parser.error('--year is required only for pairs/evaluate')
    cfg = read_config(args.config)
    if args.year is not None and not cfg['start_year'] <= args.year <= cfg['end_year']:
        parser.error('year outside study period')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    execute(args.command,cfg,args.year)

if __name__ == '__main__':
    main()
