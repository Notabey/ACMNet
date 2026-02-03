# [Modulating Dense Content with Sparse Context for Real-time Visual Recognition](https://arxiv.org/abs/2503.23135)


Official PyTorch implementation of **ACMNet**.

<!-- <p align="center">
  <img src="figures/" width=60%> <br>
  Models are trained on ImageNet-1K and the throughput
 is tested on a Nvidia RTX3090.
</p> -->

[Modulating Dense Content with Sparse Context for Real-time Visual Recognition](paper is not ready yet).\
Xuyang Wang, Lingjuan Miao, Zhiqiang Zhou\

<details>
  <summary>
  <font size="+1">Abstract</font>
  </summary>
Efficient vision backbones face a fundamental conflict between expanding the receptive field to enhance semantic understanding and reducing the computational cost of real-time inference. While Vision Transformers (ViTs) and recently revived Large-Kernel CNNs can capture global contextual information, they often suffer from excessive redundancy and feature over-smoothing. To resolve this, we propose the Asymmetric Contextual Modulation Convolution (ACMConv), a novel operator that introduces an asymmetric dual-branch design. The Context Modulator branch utilizes multi-scale dilated convolutions to aggregate long-range contextual information with minimal cost. The Content Descriptor branch employs dense convolutions to strictly preserve local details. By modulating the dense content with the sparse context, we effectively mitigate the detail loss common in large-kernel paradigms. Based on this core operator, we construct ACMNet, a pure ConvNet architecture that prioritizes role-specific efficiency. During inference, this multi-branch structure can be reparameterized into standard single convolutions, ensuring contiguous memory access and high throughput. ACMNet achieves state-of-the-art performance on ImageNet-1K, COCO object detection, and instance segmentation. Furthermore, our ACMNet-T model achieves a latency of 8.9 ms on an Intel i7-12700KF CPU, demonstrating real-time efficiency on commodity hardware.
</details>

## Classification on ImageNet-1K

### Models
- \* denotes the results with distillation.
- Throughput is tested on an RTX 3080 GPU, with maximum power-of-two batch size that fits in GPU memory. Pretrained weights and training logs will be released soon.

| Model | Top-1 | Params | FLOPs | Throughput | Ckpt | Log |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ACMNet-T | 76.8 | 7.4M | 0.9G | 6827 | [T]() | [T]() |
| ACMNet-S | 78.9 | 12.5M | 1.8G | 4378  | [S]() | [S]() |
| ACMNet-B | 80.7 | 20.3M | 3.1G | 3245  | [B]() | [B]() |

## ImageNet  

### Prerequisites
```bash
git clone https://github.com/Notabey/ACMNet.git
# `uv` virtual environment is recommended. 
uv sync
```

### Data preparation

Download and extract ImageNet train and val images from http://image-net.org/. The training and validation data are expected to be in the `train` folder and `val` folder respectively:
```
|-- /path/to/imagenet/
    |-- train
      |-- n01440764
      |-- n01443537
      |-- ...
    |-- val
      |-- n01440764
      |-- n01443537
      |-- ...
```

### Training
Our models are trained using AMP with bfloat16 precision and a total batch size of 2048. To train ACMNet-T on an 4-GPU machine:
```bash
python -m torch.distributed.launch --nproc_per_node=4 --master_port 12345 --use_env main.py --model acmnet_t --data-path /path/to/imagenet --dist-eval --amp --batch-size 512
# For training with distillation, please add `--distillation-type hard`
```

### Testing 
```bash
python main.py --eval --model acmnet_t --resume ./pretrain/acmnet_t.pth --data-path path/to/imagenet
```

## Downstream Tasks
[Object Detection and Instance Segmentation](detection/README.md)<br>

## Acknowledgement

Classification (ImageNet) code base is partly built with [EfficientViT](https://github.com/microsoft/Cream/tree/main/EfficientViT), and [LSNet](https://github.com/THU-MIG/lsnet). 

The detection and segmentation pipeline is from [MMCV](https://github.com/open-mmlab/mmcv) ([MMDetection](https://github.com/open-mmlab/mmdetection) and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation)). 

Thanks for the great implementations! 