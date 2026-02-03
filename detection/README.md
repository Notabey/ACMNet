# Object Detection and Instance Segmentation

Detection and instance segmentation on MS COCO 2017 is implemented based on [MMDetection](https://github.com/open-mmlab/mmdetection).

## Models
Results with MaskR-CNN. Pretrained weights and training logs will be released soon.
| Model | $AP^b$ | $AP_{50}^b$ | $AP_{75}^b$ | $AP^m$ | $AP_{50}^m$ | $AP_{75}^m$ | Log |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| [ACMNet-T]() | 37.5 | 59.5 | 40.3 | 34.9 | 56.3 | 37.1 | |
| [ACMNet-S]() | 39.4 | 61.5 | 42.8 | 36.4 | 58.6 | 38.7 | |
| [ACMNet-B]() | 41.5 | 64.1 | 45.1 | 38.3 | 60.8 | 40.6 | |

## Installation
```bash
# if using uv:
uv add mmcv-full==1.7.2
uv add mmdet==2.28.2
uv add mmengine==0.10.7
```

## Data preparation

Please prepare COCO 2017 dataset according to the [instructions in MMDetection](https://github.com/open-mmlab/mmdetection/blob/master/docs/en/1_exist_data_model.md#test-existing-models-on-standard-datasets).
The dataset should be organized as 
```
detection
├── data
│   ├── coco
│   │   ├── annotations
│   │   ├── train2017
│   │   ├── val2017
│   │   ├── test2017
```

## Testing
For Mask R-CNN
```bash
bash ./dist_test.sh configs/mask_rcnn_acmnet_b_fpn_1x_coco.py pretrain/acmnet_t_maskrcnn.pth 4 --eval bbox segm --out results.pkl
```

## Training
Download ImageNet-1K pretrained weights into `./pretrain` 
For Mask R-CNN
```bash
bash ./dist_train.sh configs/mask_rcnn_acmnet_b_fpn_1x_coco.py 4
```
