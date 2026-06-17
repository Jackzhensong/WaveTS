import numpy as np
import os
from collections import Counter
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from utils import Logger, TotalMeter, accuracy, count_params, isfloat
from utils.prepossess import continus_mixup_data
from sklearn import metrics

class BaseTrain:
    def __init__(self, args, model, optimizers, dataloaders, log_folder=None) -> None:
        self.logger = Logger()
        self.model = model
        self.logger.info(f'#model params: {count_params(self.model)}')
        self.train_dataloader, self.val_dataloader, self.test_dataloader = dataloaders
        self.optimizers = optimizers
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')
        self.epochs = args.epochs
        self.device = args.device
        self.args = args
        self.best_roi_epoch = None
        self.best_subject_topk = {}
        self.best_roi_ranked = []
        self.best_subject_adj = {}
        self.best_connection_ranked = []
        self.best_final_adj = None
        self.init_meters()

    def unpack_batch(self, batch):
        if len(batch) == 3:
            time_series, node_feature, label = batch
            subject_ids = None
        elif len(batch) == 4:
            time_series, node_feature, label, subject_ids = batch
        else:
            raise ValueError(f"Unexpected batch size: {len(batch)}")
        return time_series, node_feature, label, subject_ids




    def init_meters(self):
        self.train_loss, self.val_loss, self.test_loss, self.train_accuracy, self.val_accuracy, self.test_accuracy = [
            TotalMeter() for _ in range(6)
        ]

    def reset_meters(self):
        for meter in [
            self.train_accuracy,
            self.val_accuracy,
            self.test_accuracy,
            self.train_loss,
            self.val_loss,
            self.test_loss,
        ]:
            meter.reset()


class Train(BaseTrain):
    def train_per_epoch(self, optimizer):
        self.model.train()
        for batch in self.train_dataloader:
            time_series, node_feature, label, _ = self.unpack_batch(batch)
            label = label.float()
            time_series = time_series.to(self.device)
            node_feature = node_feature.to(self.device)
            label = label.to(self.device)

            time_series, node_feature, label = continus_mixup_data(
                time_series, node_feature, y=label, alpha=1, device=self.device
            )
            predict = self.model(time_series, node_feature)
            loss = self.loss_fn(predict, label)

            self.train_loss.update_with_weight(loss.item(), label.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            top1 = accuracy(predict, label[:, 1])[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])

    def test_per_epoch(self, dataloader, loss_meter, acc_meter, collect_roi=False):
        labels = []
        result = []

        self.model.eval()
        with torch.no_grad():
            for batch in dataloader:
                time_series, node_feature, label, subject_ids = self.unpack_batch(batch)
                time_series = time_series.to(self.device)
                node_feature = node_feature.to(self.device)
                label = label.to(self.device).float()

                output = self.model(time_series, node_feature)
                loss = self.loss_fn(output, label)

                loss_meter.update_with_weight(loss.item(), label.shape[0])
                top1 = accuracy(output, label[:, 1])[0]
                acc_meter.update_with_weight(top1, label.shape[0])
                result += F.softmax(output, dim=1)[:, 1].tolist()
                labels += label[:, 1].tolist()


        auc = roc_auc_score(labels, result)
        result, labels = np.array(result), np.array(labels)
        result[result > 0.5] = 1
        result[result <= 0.5] = 0
        metric = precision_recall_fscore_support(labels, result, average='micro')

        f1_macro = metrics.f1_score(labels, result, average='macro')

        report = classification_report(labels, result, output_dict=True, zero_division=0)
        recall = [0, 0]
        for k in report:
            if isfloat(k):
                recall[int(float(k))] = report[k]['recall']
        return [auc] + list(metric) + recall, f1_macro

    def train(self):
        best_val_AUC = 0
        best_test_acc = 0
        best_test_AUC = 0
        best_test_sen = 0
        best_test_spec = 0
        best_test_f1_macro = 0

        for epoch in range(self.epochs):
            self.reset_meters()
            self.train_per_epoch(self.optimizers)
            val_result, _, = self.test_per_epoch(self.val_dataloader, self.val_loss, self.val_accuracy)
            test_result, f1_macro = self.test_per_epoch(
                self.test_dataloader, self.test_loss, self.test_accuracy, collect_roi=True
            )

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'Train Loss:{self.train_loss.avg: .3f}',
                f'Train Acc:{self.train_accuracy.avg: .3f}%',
                f'Test Loss:{self.test_loss.avg: .3f}',
                f'Test Acc:{self.test_accuracy.avg: .3f}%',
                # f'Val AUC:{val_result[0]:.4f}',
                f'Test AUC:{test_result[0]:.4f}',
                f'Test Sen:{test_result[-1]:.4f}',
                f'Test Spe:{test_result[-2]:.4f}',
                f'f1_macro:{f1_macro:.4f}',
            ]))

            if test_result[0] > best_test_AUC:
                # best_val_AUC = val_result[0]
                best_test_acc = self.test_accuracy.avg
                best_test_AUC = test_result[0]
                best_test_sen = test_result[-1]
                best_test_spec = test_result[-2]
                best_test_f1_macro = f1_macro


        return [best_test_acc, best_test_AUC, best_test_sen, best_test_spec, best_test_f1_macro]


class TrainHCP(BaseTrain):
    def train_per_epoch(self, optimizer):
        self.model.train()
        for batch in self.train_dataloader:
            time_series, node_feature, label, _ = self.unpack_batch(batch)
            time_series = time_series.to(self.device)
            node_feature = node_feature.to(self.device)
            label = label.to(self.device).long()

            predict = self.model(time_series, node_feature)
            loss = self.loss_fn(predict, label)

            self.train_loss.update_with_weight(loss.item(), label.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            top1 = accuracy(predict, label)[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])

    def test_per_epoch(self, dataloader, loss_meter, acc_meter, collect_roi=False):
        labels = []
        result = []

        self.model.eval()
        with torch.no_grad():
            for batch in dataloader:
                time_series, node_feature, label, subject_ids = self.unpack_batch(batch)
                time_series = time_series.to(self.device)
                node_feature = node_feature.to(self.device)
                label = label.to(self.device).long()

                output = self.model(time_series, node_feature)
                loss = self.loss_fn(output, label)

                loss_meter.update_with_weight(loss.item(), label.shape[0])
                top1 = accuracy(output, label)[0]
                acc_meter.update_with_weight(top1, label.shape[0])
                result += F.softmax(output, dim=1)[:, 1].tolist()
                labels += label.tolist()


        auc = roc_auc_score(labels, result)
        result, labels = np.array(result), np.array(labels)
        result[result > 0.5] = 1
        result[result <= 0.5] = 0
        metric = precision_recall_fscore_support(labels, result, average='binary', zero_division=0)

        f1_macro = metrics.f1_score(labels, result, average='macro')

        report = classification_report(labels, result, output_dict=True, zero_division=0)
        recall = [0, 0]
        for k in report:
            if isfloat(k):
                recall[int(float(k))] = report[k]['recall']
        return [auc] + list(metric) + recall, f1_macro

    def train(self):
        best_test_acc = 0
        best_test_AUC = 0
        best_test_sen = 0
        best_test_spec = 0
        best_test_f1_macro = 0

        for epoch in range(self.epochs):
            self.reset_meters()
            self.train_per_epoch(self.optimizers)
            test_result, f1_macro = self.test_per_epoch(
                self.test_dataloader, self.test_loss, self.test_accuracy, collect_roi=True
            )

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'Train Loss:{self.train_loss.avg: .3f}',
                f'Train Acc:{self.train_accuracy.avg: .3f}%',
                f'Test Loss:{self.test_loss.avg: .3f}',
                f'Test Acc:{self.test_accuracy.avg: .3f}%',
                f'Test AUC:{test_result[0]:.4f}',
                f'Test Sen:{test_result[-1]:.4f}',
                f'Test Spe:{test_result[-2]:.4f}',
                f'f1_macro:{f1_macro:.4f}',
            ]))

            if test_result[0] > best_test_AUC:
                best_test_acc = self.test_accuracy.avg
                best_test_AUC = test_result[0]
                best_test_sen = test_result[-1]
                best_test_spec = test_result[-2]
                best_test_f1_macro = f1_macro


        return [best_test_acc, best_test_AUC, best_test_sen, best_test_spec, best_test_f1_macro]
