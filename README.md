
---

# HCF: High-resolution Contrastive Framework

This is the official PyTorch implementation of our paper:

> **High-resolution Contrastive Framework for Generalizable AI-generated Image Detection**
> Wenfei Wei, Dongpeng Hou, Shu Yin, Han Wang, Chao Gao, Xianghua Li, Yang Liu
> *2026 IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP 2026)*




## 📄 Requirements

Install the environment as follows:

```python
# create conda environment
conda create -n HCF -y python=3.9
conda activate HCF
# install pytorch 
pip install torch torchvision
# install other dependencies
pip install -r requirements.txt

```

## 📊 Getting the data

We follow the single-generator training paradigm (training on ProGAN). Please download the datasets from the respective sources below:

|  | Paper | Url |
| --- | --- | --- |
| Train Set | [CNNDetection (ProGAN)](https://github.com/PeterWang512/CNNDetection) | [Link](https://cmu.app.box.com/s/4syr4womrggfin0tsfhxohaec5dh6n48) |
| Test Set 1 (GANs) | [CNNDetection CVPR2020](https://github.com/PeterWang512/CNNDetection) | [Link](https://cmu.app.box.com/s/4syr4womrggfin0tsfhxohaec5dh6n48/folder/129187348352) |
| Test Set 2 (DMs) | [GenImage NeurIPS2023](https://github.com/GenImage-Dataset/GenImage) | [Link](https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS) |
| Test Set 3 (GPT) | [GPT-ImgEval](https://github.com/PicoTrex/GPT-ImgEval) | [Link](https://huggingface.co/datasets/Yejy53/GPT-ImgEval) |

```