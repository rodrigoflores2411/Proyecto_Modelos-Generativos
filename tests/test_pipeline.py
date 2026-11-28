"""Pruebas sintéticas de estructura: NO equivalen a validación predictiva con datos reales."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from nucleo.blueberry_core import (ConditionalVAE,STAGES,crop_fruit,cvae_loss,
                            get_names,parse_yolo_object,normalize_stage,
                            FruitCropDataset,temporal_features,inspect_crop)

class TestPipeline(unittest.TestCase):
    def test_names(self):
        names=['immature','mature','overmature','semi-mature']
        cmap=get_names(names)
        self.assertEqual(cmap[0],'inmaduro')
        self.assertEqual(cmap[1],'maduro')
        self.assertEqual(set(cmap.values()),set(STAGES))
        with self.assertRaises(ValueError):get_names(['immature','mature'])

    def test_polygon_and_box(self):
        c,mask,box,kind=parse_yolo_object('2 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8',100,100)
        self.assertEqual(c,2);self.assertEqual(kind,'polygon')
        self.assertGreater(mask.sum(),0)
        self.assertTrue(box[2]>box[0])
        c,mask,box,kind=parse_yolo_object('1 0.5 0.5 0.4 0.4',100,100)
        self.assertEqual(kind,'bbox');self.assertEqual(box,(30,30,70,70))
        with self.assertRaises(ValueError):parse_yolo_object('0 0.1 0.2 0.3',100,100)

    def test_crop(self):
        rgb=np.full((120,120,3),220,dtype=np.uint8)
        mask=np.zeros((120,120),dtype=np.uint8);mask[30:90,30:90]=1
        im=crop_fruit(rgb,(30,30,90,90),mask)
        self.assertEqual(im.size,(128,128))
        self.assertEqual(np.asarray(im)[0,0,0],24)

    def test_cvae_conditional_shapes_and_scores(self):
        model=ConditionalVAE(latent_dim=8)
        x=torch.rand(2,3,128,128);y=torch.tensor([0,3])
        recon,mu,logvar=model(x,y,sample=False)
        self.assertEqual(recon.shape,x.shape)
        self.assertEqual(mu.shape,(2,8))
        loss,rec,kl=cvae_loss(recon,x,mu,logvar)
        self.assertTrue(np.isfinite(float(loss.detach())))
        checkpoint={'threshold_global':0.1,'threshold_by_stage':{'0':0.2}}
        result=inspect_crop(Image.fromarray(np.full((128,128,3),125,dtype=np.uint8)),
                            'inmaduro',model,checkpoint,torch.device('cpu'))
        self.assertEqual(result['heatmap'].size,(128,128))
        self.assertEqual(result['threshold'],0.2)

    def test_manifest_normal_not_fabricated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'train').mkdir()
            Image.new('RGB',(128,128)).save(root/'train/one.png')
            rows=[{'image_path':'train/one.png','split':'train','stage':'maduro','normal':''}]
            with (root/'manifest.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            ds=FruitCropDataset(root/'manifest.csv','train',True)
            self.assertEqual(len(ds),0)
            ds=FruitCropDataset(root/'manifest.csv','train',False)
            self.assertEqual(len(ds),1)

    def test_temporal_features(self):
        feat=temporal_features(Image.new('RGB',(128,128),'purple'),'mature')
        self.assertEqual(feat.ndim,1)
        self.assertTrue(np.isfinite(feat).all())

if __name__=='__main__':unittest.main()
