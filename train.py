import warnings, os
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml')
    # model.load('') # loading pretrain weights
    model.train(data='/root/autodl-tmp/pcb/data.yaml',
                cache=False,
                imgsz=640,
                epochs=300,
                batch=8, # batchsize
                workers=8,
                # device='0,1',
                # resume='', # last.pt path
                lr0=0.001,
                weight_decay=0.0001,
                patience=0,
                project='runs/train',
                name='r18-pcb',
                )