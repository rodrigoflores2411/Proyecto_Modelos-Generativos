"""Entrenamiento por línea de comandos de las extensiones v3.

Ejemplos:
    python -m generativo.train_extensions --model flow --epochs 30
    python -m generativo.train_extensions --model matching --epochs 30
    python -m generativo.train_extensions --model temporal --epochs 40
Requiere un CVAE entrenado con frutos NORMALES de la misma distribución.
"""
from __future__ import annotations
import argparse
from pathlib import Path

from generativo.generative_extensions import (train_normalizing_flow, train_flow_matching,
                                   train_temporal_cvae)


def main():
    parser=argparse.ArgumentParser(description='Entrenamiento de modelos generativos Blueberry Vision')
    parser.add_argument('--model', choices=('flow','matching','temporal'),required=True)
    parser.add_argument('--manifest',type=Path,default=Path('data/crops/manifest.csv'))
    parser.add_argument('--cvae',type=Path,default=Path('models/cvae_madurez.pt'))
    parser.add_argument('--epochs',type=int,default=35)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--max-gap-days',type=int,default=7)
    args=parser.parse_args()
    if not args.manifest.is_file() or not args.cvae.is_file():
        parser.error('Falta el manifiesto real de frutos o el CVAE entrenado.')
    funcs={'flow':(train_normalizing_flow,'normalizing_flow.pt'),
           'matching':(train_flow_matching,'flow_matching.pt'),
           'temporal':(train_temporal_cvae,'temporal_cvae.pt')}
    fn,name=funcs[args.model]
    out=args.out or Path('models')/name
    kwargs={'epochs':args.epochs,'batch_size':args.batch_size}
    if args.model=='temporal':
        kwargs['max_gap_days']=args.max_gap_days
    saved,history=fn(args.manifest,args.cvae,out,**kwargs)
    print(f'Checkpoint: {saved}; épocas ejecutadas: {len(history)}')
    if history:
        print('Última época:',history[-1])

if __name__=='__main__':
    main()
