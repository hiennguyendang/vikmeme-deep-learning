import json
import os
from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics
from clip import clip
import torch.nn.functional as F
from baseline_common.metrics import classification_metrics
try:
    from .models import CosineClassifier, LinearProjection, Adapter
except ImportError:
    from models import CosineClassifier, LinearProjection, Adapter

class MemeCLIP(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.acc = torchmetrics.Accuracy(task='multiclass', num_classes = cfg.num_classes)
        self.auroc = torchmetrics.AUROC(task='multiclass', num_classes = cfg.num_classes)
        self.prec = torchmetrics.Precision(task='multiclass', num_classes = cfg.num_classes, average='weighted')
        self.rec = torchmetrics.Recall(task='multiclass', num_classes = cfg.num_classes, average='weighted')
        self.f1 = torchmetrics.F1Score(task='multiclass', num_classes = cfg.num_classes, average='weighted')
        self._train_optimization_loss_sum = 0.0
        self._train_sample_count = 0
        self._validation_targets = []
        self._validation_scores = []
        self._validation_loss_sum = 0.0
        self._validation_sample_count = 0
        self._epoch_train_metrics = None
        self._history = []

        clip_model = None
        if getattr(self.cfg, "initialize_head_from_text", True):
            # Initialize text prototypes on CPU; the frozen encoder is not kept
            # in the trainable model and should not take scarce CUDA memory.
            clip_model, _ = clip.load(
                self.cfg.clip_variant,
                device="cpu",
                jit=False,
                download_root=os.environ.get("VIHARME_CLIP_CACHE_DIR"),
            )
            clip_model.float()

        pre_output_input_dim = self.cfg.map_dim
        pre_output_layers = [nn.Dropout(p=cfg.drop_probs[1])]
        output_input_dim = pre_output_input_dim

        self.classifier = CosineClassifier(
            feat_dim=output_input_dim,
            num_classes=cfg.num_classes,
            dtype=torch.float32,
            scale=getattr(cfg, "scale", 30),
        )
        if clip_model is not None:
            self.init_head_text_feat(clip_model)
            del clip_model
        else:
            nn.init.normal_(self.classifier.weight, std=0.02)
        self.img_adapter = Adapter(self.cfg.map_dim, 4)
        self.text_adapter = Adapter(self.cfg.map_dim, 4)
        for name, param in self.classifier.named_parameters():
            param.requires_grad_(True)

        self.image_map = LinearProjection(self.cfg.unmapped_dim, self.cfg.map_dim,
                                          self.cfg.num_mapping_layers, self.cfg.drop_probs)
        self.text_map = LinearProjection(self.cfg.unmapped_dim, self.cfg.map_dim,
                                         self.cfg.num_mapping_layers, self.cfg.drop_probs)
        
        self.soft = nn.Softmax(dim=1)
            
        if self.cfg.num_pre_output_layers >= 1:
            pre_output_layers.extend(
                [nn.Linear(pre_output_input_dim, self.cfg.map_dim), nn.ReLU(), nn.Dropout(p=cfg.drop_probs[2])])
            output_input_dim = self.cfg.map_dim

        for _ in range(1, self.cfg.num_pre_output_layers):
            pre_output_layers.extend(
                [nn.Linear(self.cfg.map_dim, self.cfg.map_dim), nn.ReLU(), nn.Dropout(p=cfg.drop_probs[2])])

        self.pre_output = nn.Sequential(*pre_output_layers)
        class_weights = getattr(self.cfg, "class_weights", None)
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss(weight=class_weights, reduction="mean")

    def forward(self, batch):
        image_embeds = batch["image_features"]
        text_embeds = batch["text_features"]
        image_projection = self.image_map(image_embeds)
        txt_projection = self.text_map(text_embeds)
        image_features = self.img_adapter(image_projection)
        text_features = self.text_adapter(txt_projection)
        ratio = self.cfg.ratio
        text_features = ratio * text_features + (1 - ratio) * txt_projection
        image_features = ratio * image_features + (1 - ratio) * image_projection
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        features = torch.mul(image_features, text_features)
        return self.classifier(self.pre_output(features)).squeeze(dim=1)
    
    def init_head_text_feat(self, clip_model):

        print("Initialize head with text features")
        template = "a photo of a {}."
        prompts = [template.format(c.replace("_", " ")) for c in self.cfg.class_names]
        prompts = clip.tokenize(prompts, context_length=77, truncate=True)
        with torch.inference_mode():
            text_features = clip_model.encode_text(prompts)
        text_features = F.normalize(text_features, dim=-1)
        text_features = text_features @ clip_model.visual.proj.t()
        text_features = F.normalize(text_features, dim=-1)
        self.classifier.apply_weight(text_features)

    def common_step(self, batch):

        logits = self(batch)
        preds = logits.argmax(dim=1)

        output = {}
        output['loss'] = self.cross_entropy_loss(logits, batch['labels'])
        output['accuracy'] = self.acc(preds, batch['labels'])
        output['auroc'] = self.auroc(torch.softmax(logits, dim=-1), batch['labels'])
        output['precision'] = self.prec(preds, batch['labels'])
        output['recall'] = self.rec(preds, batch['labels'])
        output['f1'] = self.f1(preds, batch['labels'])
        output["logits"] = logits
        output["predictions"] = preds
        output["harmful_scores"] = torch.softmax(logits.float(), dim=-1)[:, 1]

        return output
    
    def training_step(self, batch, batch_idx):
        output = self.common_step(batch)
        total_loss = output['loss']
        batch_size = int(batch['labels'].shape[0])
        self._train_optimization_loss_sum += float(total_loss.detach().item()) * batch_size
        self._train_sample_count += batch_size

        return total_loss

    def validation_step(self, batch, batch_idx):
        output = self.common_step(batch)
        total_loss = output['loss']
        batch_size = int(batch['labels'].shape[0])
        self._validation_targets.extend(batch['labels'].detach().cpu().tolist())
        self._validation_scores.extend(output['harmful_scores'].detach().cpu().tolist())
        comparable_loss = F.cross_entropy(output['logits'].float(), batch['labels'])
        self._validation_loss_sum += float(comparable_loss.detach().item()) * batch_size
        self._validation_sample_count += batch_size
        return total_loss

    def test_step(self, batch, batch_idx):

        output = self.common_step(batch)
        self.log(f'test/accuracy', output['accuracy'])
        self.log(f'test/auroc', output['auroc'])
        self.log(f'test/precision', output['precision'])
        self.log(f'test/recall', output['recall'])
        self.log(f'test/f1', output['f1'])

        return output

    def on_train_epoch_end(self):
        train_eval_loader = getattr(self, "train_eval_loader", None)
        if train_eval_loader is not None:
            metrics = self._evaluate_loader(train_eval_loader)
            metrics['optimization_loss'] = (
                self._train_optimization_loss_sum / max(1, self._train_sample_count)
            )
            self._epoch_train_metrics = metrics
            self._log_epoch_metrics('train', metrics)
        self._train_optimization_loss_sum = 0.0
        self._train_sample_count = 0
        self.acc.reset()
        self.auroc.reset()
        self.prec.reset()
        self.rec.reset()
        self.f1.reset()

    def on_validation_epoch_end(self):
        if not self._validation_targets:
            return
        metrics = classification_metrics(self._validation_targets, self._validation_scores)
        metrics['loss'] = self._validation_loss_sum / max(1, self._validation_sample_count)
        if not getattr(self.trainer, 'sanity_checking', False):
            self._log_epoch_metrics('val', metrics)
            self._history.append(
                {
                    'epoch': int(self.current_epoch) + 1,
                    'train': self._epoch_train_metrics,
                    'dev': metrics,
                }
            )
            self._write_training_history()
        self._validation_targets.clear()
        self._validation_scores.clear()
        self._validation_loss_sum = 0.0
        self._validation_sample_count = 0
        self.acc.reset()
        self.auroc.reset()
        self.prec.reset()
        self.rec.reset()
        self.f1.reset()

    def on_test_epoch_end(self):
        self.acc.reset()
        self.auroc.reset()
        self.prec.reset()
        self.rec.reset()
        self.f1.reset()

    def _log_epoch_metrics(self, split, metrics):
        for key in (
            'loss', 'optimization_loss', 'accuracy', 'harmless_f1', 'harmful_precision', 'harmful_recall',
            'harmful_f1', 'macro_f1', 'weighted_f1', 'balanced_accuracy',
            'harmful_roc_auc', 'harmful_pr_auc',
        ):
            value = metrics.get(key)
            if value is not None:
                self.log(
                    f'{split}/{key}',
                    torch.tensor(float(value), device=self.device),
                    on_step=False,
                    on_epoch=True,
                    prog_bar=(key in {'loss', 'harmful_f1'}),
                )

    @torch.inference_mode()
    def _evaluate_loader(self, loader):
        was_training = self.training
        self.eval()
        targets, scores = [], []
        loss_sum, sample_count = 0.0, 0
        try:
            for batch in loader:
                labels = batch['labels'].to(self.device, non_blocking=True)
                model_batch = {
                    key: value.to(self.device, non_blocking=True)
                    for key, value in batch.items()
                    if torch.is_tensor(value) and key != 'labels'
                }
                logits = self(model_batch)
                loss = F.cross_entropy(logits.float(), labels)
                probabilities = torch.softmax(logits.float(), dim=-1)[:, 1]
                targets.extend(labels.cpu().tolist())
                scores.extend(probabilities.cpu().tolist())
                loss_sum += float(loss.item()) * labels.size(0)
                sample_count += labels.size(0)
        finally:
            if was_training:
                self.train()
        metrics = classification_metrics(targets, scores)
        metrics['loss'] = loss_sum / max(1, sample_count)
        return metrics

    def _write_training_history(self):
        path = Path(self.cfg.output_dir) / 'training_history.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(
            json.dumps(self._history, ensure_ascii=False, indent=2, allow_nan=False),
            encoding='utf-8',
        )
        temporary.replace(path)

    def configure_optimizers(self):
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim <= 1 or name.endswith('.bias'):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        param_groups = []
        if decay:
            param_groups.append({"params": decay, "weight_decay": self.cfg.weight_decay})
        if no_decay:
            param_groups.append({"params": no_decay, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(param_groups, lr=self.cfg.lr)

        return optimizer

def create_model(cfg):
    model = MemeCLIP(cfg)
    return model

