# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os, pdb
import math
from typing import Iterable, Optional

import torch
import torch.distributed as dist
from timm.data import Mixup
from timm.utils import accuracy, ModelEma

import utils
from utils import adjust_learning_rate
from scipy.special import softmax
from sklearn.metrics import (
    average_precision_score, 
    accuracy_score
)
import numpy as np


def train_one_epoch(model: torch.nn.Module, ce_criterion: torch.nn.Module, cl_criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None, 
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    update_freq = args.update_freq
    use_amp = args.use_amp
    optimizer.zero_grad()

    # 损失权重
    ce_weight = 1.0 
    cl_weight = 0.1  

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq=10, header=header)):
        # print(f"Epoch {epoch} training {data_iter_step} / {len(data_loader)}")
        if data_iter_step % update_freq == 0:
            adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bsz = targets.shape[0]

        # 将两个视角的图像拼接在一起
        samples = torch.cat([samples[:, 0], samples[:, 1]], dim=0)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs, features = model(samples)
                ce_loss = ce_criterion(outputs, targets.repeat(2))
                f1, f2 = torch.split(features, [bsz, bsz], dim=0)
                features_cl = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
                cl_loss = cl_criterion(features_cl, targets)
                loss = ce_weight * ce_loss + cl_weight * cl_loss
        else: 
            outputs, features = model(samples)
            ce_loss = ce_criterion(outputs, targets.repeat(2))
            f1, f2 = torch.split(features, [bsz, bsz], dim=0)
            features_cl = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
            cl_loss = cl_criterion(features_cl, targets)
            loss = ce_weight * ce_loss + cl_weight * cl_loss

        loss_value = loss.item()
        ce_loss_value = ce_loss.item()
        cl_loss_value = cl_loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            assert math.isfinite(loss_value)

        if use_amp:
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss /= update_freq
            grad_norm = loss_scaler(loss, optimizer, clip_grad=max_norm,
                                    parameters=model.parameters(), create_graph=is_second_order,
                                    update_grad=(data_iter_step + 1) % update_freq == 0)
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
        else: # full precision
            loss /= update_freq
            loss.backward()
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.step()
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
        
        torch.cuda.synchronize()

        if mixup_fn is None:
            class_acc = (outputs.max(-1)[-1] == targets.repeat(2)).float().mean()
        else:
            class_acc = None

        metric_logger.update(loss=loss_value)
        metric_logger.update(ce_loss=ce_loss_value)
        metric_logger.update(cl_loss=cl_loss_value)
        metric_logger.update(class_acc=class_acc)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])
        
        metric_logger.update(lr=max_lr)
        metric_logger.update(min_lr=min_lr)
        weight_decay_value = None
        for group in optimizer.param_groups:
            if group["weight_decay"] > 0:
                weight_decay_value = group["weight_decay"]
        metric_logger.update(weight_decay=weight_decay_value)
        if use_amp:
            metric_logger.update(grad_norm=grad_norm)
        if log_writer is not None:
            log_writer.update(loss=loss_value, head="loss")
            log_writer.update(ce_loss=ce_loss_value, head="loss")
            log_writer.update(cl_loss=cl_loss_value, head="loss")
            log_writer.update(class_acc=class_acc, head="loss")
            log_writer.update(lr=max_lr, head="opt")
            log_writer.update(min_lr=min_lr, head="opt")
            log_writer.update(weight_decay=weight_decay_value, head="opt")
            if use_amp:
                log_writer.update(grad_norm=grad_norm, head="opt")
            log_writer.set_step()
    
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, val=None, use_amp=False):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    model.eval()

    for index, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
        images = batch[0]
        target = batch[-1]

        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if use_amp:
            with torch.cuda.amp.autocast():
                outputs, features = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs['logits']
                loss = criterion(outputs, target)
        else:
            outputs, features = model(images) #[bs, num_cls]
            if isinstance(outputs, dict):
                outputs = outputs['logits']
            
            loss = criterion(outputs, target)
        
        if index == 0:
            predictions = outputs
            labels = target
        else:
            predictions = torch.cat((predictions, outputs), 0)
            labels = torch.cat((labels, target), 0)

        torch.cuda.synchronize()

        acc1, _ = [acc / 100 for acc in accuracy(outputs, target, topk=(1, 2))]

        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.2%} loss {losses.global_avg:.4f}'
          .format(top1=metric_logger.acc1, losses=metric_logger.loss))

    output_all = predictions
    labels_all = labels


    y_pred = softmax(output_all.detach().cpu().numpy(), axis=1)[:, 1]
    y_true = labels_all.detach().cpu().numpy()
    y_true = y_true.astype(int)
    
    acc = accuracy_score(y_true, y_pred > 0.5)
    ap = average_precision_score(y_true, y_pred)
    
    class_0_indices = (y_true == 0)
    class_1_indices = (y_true == 1)
    
    class_0_acc = accuracy_score(y_true[class_0_indices], (y_pred > 0.5)[class_0_indices]) if np.any(class_0_indices) else 0
    class_1_acc = accuracy_score(y_true[class_1_indices], (y_pred > 0.5)[class_1_indices]) if np.any(class_1_indices) else 0
    
    result_dict = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    result_dict.update({
        'acc1': acc,  
        'overall_acc': acc,  
        'acc_class_0': class_0_acc,  
        'acc_class_1': class_1_acc,  
        'ap': ap,  
    })
    return result_dict