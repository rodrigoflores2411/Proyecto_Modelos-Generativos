"""Pruebas sintéticas de integración v3: no validan precisión agroindustrial."""
import csv
from datetime import date, timedelta
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image

from nucleo.blueberry_core import ConditionalVAE, STAGES, load_cvae
from generativo.generative_extensions import (
    ConditionalRealNVP, LatentFlowMatching, TemporalConditionalVAE,
    conditional_fm_loss, build_temporal_windows, temporal_cvae_loss,
    train_normalizing_flow, train_flow_matching, train_temporal_cvae,
    load_normalizing_flow, load_flow_matching, load_temporal_cvae,
    inspect_flow_crop, generate_flow_matching_samples, forecast_temporal_cvae)


class TestArchitectures(unittest.TestCase):
    def test_realnvp_density_and_gradient(self):
        net=ConditionalRealNVP(latent_dim=6,layers=4,width=24)
        x=torch.randn(5,6,requires_grad=True)
        stages=torch.tensor([0,1,2,3,0])
        loss=net(x,stages).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(net.couplings[-1].net[-1].weight.grad)

    def test_flow_matching_sampling_objective_and_gradients(self):
        model=LatentFlowMatching(latent_dim=6,width=28)
        x=torch.randn(7,6)
        stage=torch.tensor([0,0,1,1,2,3,3])
        loss=conditional_fm_loss(model,x,stage)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.net[-1].weight.grad.abs().sum()),0)

    def test_temporal_vae_shape_and_gradients(self):
        model=TemporalConditionalVAE(6,hidden=14,future_z=3)
        seq=torch.rand(3,4,11)
        labels=torch.tensor([0,2,3])
        horizon=torch.tensor([1.,2.,3.])
        predicted,logits,mu,lv=model(seq,torch.tensor([4,3,2]),horizon)
        self.assertEqual(predicted.shape,(3,6))
        loss,_,_=temporal_cvae_loss(predicted,logits,mu,lv,torch.randn(3,6),labels)
        loss.backward()
        self.assertIsNotNone(model.gru.weight_ih_l0.grad)

    def test_temporal_requires_dated_real_history(self):
        rows=[{'split':'train','fruit_id':'f1','normal':'1','stage':'inmaduro',
               'image_path':f'train/{i}.png','capture_date':f'2026-02-0{i+1}'}
              for i in range(3)]
        wins=build_temporal_windows(rows)
        self.assertEqual(len(wins['train']),1)
        self.assertEqual(wins['train'][0]['horizon_days'],1)
        rows[1]['capture_date']=rows[0]['capture_date']
        with self.assertRaisesRegex(ValueError,'duplicadas'):
            build_temporal_windows(rows)
        rows[1]['capture_date']='2026-02-02'
        rows[1]['split']='val'
        with self.assertRaisesRegex(ValueError,'Fuga'):
            build_temporal_windows(rows)

    def test_temporal_refuses_absent_history(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);manifest=root/'manifest.csv'
            manifest.write_text('image_path,split,stage,normal,fruit_id,capture_date\n',encoding='utf-8')
            with self.assertRaises(ValueError):
                train_temporal_cvae(manifest,root/'fake.pt',root/'temp.pt',epochs=1)


class TestTrainingSmoke(unittest.TestCase):
    """Pruebas reducidas: 8 frutos distintos x3 fechas, CVAE no entrenado como fixture.

    Comprobar shapes, rutas, checkpoints y carga. NO valida utilidad del modelo.
    """
    def test_training_load_inference(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            model=ConditionalVAE(latent_dim=4)
            cvpath=root/'cvae.pt'
            torch.save({'state_dict':model.state_dict(),'latent_dim':4,
                        'stages':list(STAGES),'model_type':'conditional',
                        'threshold_global':0.1,'threshold_by_stage':{}},cvpath)
            rows=[]
            # 6 train +3 val frutos; misma identidad nunca atraviesa splits.
            for f in range(9):
                split='train' if f<6 else 'val'
                for d in range(3):
                    fn=f'{split}/f{f}_{d}.png'
                    (root/split).mkdir(exist_ok=True)
                    rgb=np.full((128,128,3), (f*9 + d*5)%200+25,dtype=np.uint8)
                    Image.fromarray(rgb).save(root/fn)
                    rows.append({'image_path':fn,'split':split,'stage':STAGES[f%4],
                                 'normal':'1','fruit_id':f'f{f}',
                                 'capture_date':(date(2026,1,1)+timedelta(days=d)).isoformat(),
                                 'source_image':f'{split}_f{f}_{d}.jpg'})
            manifest=root/'manifest.csv'
            with manifest.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            fpath,_=train_normalizing_flow(manifest,cvpath,root/'flow.pt',epochs=1,batch_size=9,
                                           layers=2,width=16)
            fm_path,_=train_flow_matching(manifest,cvpath,root/'fm.pt',epochs=1,batch_size=9,width=24)
            tp_path,_=train_temporal_cvae(manifest,cvpath,root/'t.pt',epochs=1,batch_size=3,
                                          hidden=16,future_z=4)
            cv=load_cvae(cvpath,device=torch.device('cpu'))
            nf=load_normalizing_flow(fpath,cvpath,device=torch.device('cpu'))
            fm=load_flow_matching(fm_path,cvpath,device=torch.device('cpu'))
            tc=load_temporal_cvae(tp_path,cvpath,device=torch.device('cpu'))
            crop=Image.open(root/rows[0]['image_path'])
            outcome=inspect_flow_crop(crop,'inmaduro',nf,cv)
            self.assertTrue(np.isfinite(outcome['score']))
            self.assertEqual(generate_flow_matching_samples(fm,cv,'inmaduro',count=1,steps=4)[0].size,(128,128))
            observations=[{'image':Image.open(root/r['image_path']), 'stage':r['stage'],
                           'capture_date':r['capture_date']} for r in rows[:2]]
            prediction=forecast_temporal_cvae(observations,1,tc,cv)
            self.assertEqual(prediction['synthetic_image'].size,(128,128))
            self.assertAlmostEqual(sum(prediction['stage_probabilities'].values()),1.,places=5)
            with self.assertRaisesRegex(ValueError,'dos o más'):
                forecast_temporal_cvae(observations[:1],1,tc,cv)
            # Si se cambia el checkpoint padre, los pesos derivados quedan invalidados.
            with cvpath.open('ab') as fp: fp.write(b'changed')
            with self.assertRaisesRegex(ValueError,'no coinciden'):
                load_flow_matching(fm_path,cvpath)

if __name__=='__main__':
    unittest.main()
