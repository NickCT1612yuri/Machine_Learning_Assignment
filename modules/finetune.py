"""Supervised fine-tuning with validation-only checkpoint selection."""
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import joblib
import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .evaluation import scores
from .models import seed_everything
from .config import BGE_REVISION


def _revision(model_id):
    """Pin the BGE checkpoint used in the report; other model ids use their latest revision."""
    return BGE_REVISION if model_id == 'BAAI/bge-small-en-v1.5' else None


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class IntentTransformer(nn.Module):
    def __init__(self, model_id, n_classes, config=None, normalize_cls=False):
        super().__init__()
        self.encoder = AutoModel.from_config(config) if config is not None else AutoModel.from_pretrained(model_id, revision=_revision(model_id))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, n_classes)
        self.normalize_cls = normalize_cls

    def forward(self, batch):
        cls = self.encoder(**batch).last_hidden_state[:, 0]
        if self.normalize_cls:
            cls = nn.functional.normalize(cls,dim=1)
        return self.classifier(self.dropout(cls))


def predict(model, encoded, dev, batch_size=64):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(encoded['input_ids']), batch_size):
            batch = {k: v[start:start + batch_size].to(dev) for k, v in encoded.items()}
            chunks.append(model(batch).softmax(1).cpu().numpy())
    return np.concatenate(chunks)


def train_candidate(corpus, directory, model_id, lr, epochs=10, batch_size=32,
                    max_len=64, seed=42, patience=3, initial_head=None):
    """Persist the validation-selected checkpoint and epoch history."""
    directory = Path(directory)
    if epochs < 1 or batch_size < 1 or max_len < 2 or lr <= 0 or patience < 1:
        raise ValueError('Epochs, batch size, learning rate and patience must be positive; max_len >= 2')
    directory.mkdir(parents=True, exist_ok=True)
    settings = dict(model_id=model_id, lr=lr, epochs=epochs, batch_size=batch_size,
                    max_len=max_len, seed=seed, patience=patience)
    if initial_head is not None:
        settings.update(normalize_cls=True,initial_head=str(initial_head),
                        initial_head_sha256=hashlib.sha256(Path(initial_head).read_bytes()).hexdigest())
    result_path = directory / 'selection.json'
    fingerprint=corpus.training_fingerprint()
    fingerprint_path=directory/'data_fingerprint.json'
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text())
        except json.JSONDecodeError:
            result = {}
        recorded=result.get('data_fingerprint')
        if recorded is None and fingerprint_path.exists():
            recorded=json.loads(fingerprint_path.read_text())['sha256']
        if result.get('settings')==settings and recorded==fingerprint:
            return result
        print('Retraining candidate after settings or data changed:',directory,flush=True)
        result_path.unlink()
    fingerprint_path.write_text(json.dumps(dict(sha256=fingerprint),indent=2))
    seed_everything(seed)
    dev = _device()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=_revision(model_id))
    encoded = {s: tokenizer(corpus.text[s], truncation=True, max_length=max_len,
                            padding='max_length', return_tensors='pt') for s in ('fit', 'val')}
    model = IntentTransformer(model_id, len(corpus.labels),normalize_cls=initial_head is not None).to(dev)
    if initial_head is not None:
        head=joblib.load(initial_head)
        scaler=None
        if hasattr(head,'steps'):
            scaler,head=head.steps[0][1],head.steps[-1][1]
        np.testing.assert_array_equal(head.classes_,np.arange(len(corpus.labels)))
        weights=head.coef_.copy()
        bias=head.intercept_.copy()
        if scaler is not None:
            weights=weights/scaler.scale_
            bias=bias-weights@scaler.mean_
        if len(head.classes_) == 2 and weights.shape[0] == 1:
            # The logit difference preserves sklearn binary probabilities.
            weights=np.concatenate((-weights/2,weights/2),axis=0)
            bias=np.concatenate((-bias/2,bias/2))
        with torch.no_grad():
            model.classifier.weight.copy_(torch.as_tensor(weights,dtype=torch.float32,device=dev))
            model.classifier.bias.copy_(torch.as_tensor(bias,dtype=torch.float32,device=dev))
    labels = torch.tensor(corpus.y['fit'])
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': lr},
        {'params': model.classifier.parameters(), 'lr': lr * 5},
    ], weight_decay=0.01)
    steps = (len(labels) + batch_size - 1) // batch_size
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps * epochs), steps * epochs)
    generator = torch.Generator().manual_seed(seed)
    history, best_key, stale = [], (-1.0, -1.0), 0
    started = time.perf_counter()
    best_epoch = 0
    initial_validation=None
    if initial_head is not None:
        initial_probability=predict(model,encoded['val'],dev)
        initial_validation=scores(corpus.y['val'],initial_probability.argmax(1),initial_probability)
        print('Warm-start initial validation:',initial_validation,flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        order = torch.randperm(len(labels), generator=generator)
        for step, idx in enumerate(order.split(batch_size), 1):
            batch = {k: v[idx].to(dev) for k, v in encoded['fit'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(batch), labels[idx].to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
            if step % 50 == 0:
                print(f'{directory.name} epoch {epoch} step {step}/{steps}, elapsed {time.perf_counter()-started:.0f}s', flush=True)
        prob = predict(model, encoded['val'], dev)
        metrics = scores(corpus.y['val'], prob.argmax(1), prob)
        row = dict(epoch=epoch, train_loss=total/len(labels), seconds=time.perf_counter()-started, **metrics)
        history.append(row)
        pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
        print(directory.name, row, flush=True)
        key = (metrics['accuracy'], metrics['f1_macro'])
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            checkpoint = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(checkpoint, directory / 'best.tmp.pt')
            (directory / 'best.tmp.pt').replace(directory / 'best.pt')
            np.save(directory / 'val_proba.npy', prob)
        else:
            stale += 1
        if stale >= patience:
            break
    tokenizer.save_pretrained(directory / 'tokenizer')
    model.encoder.config.save_pretrained(directory / 'encoder_config')
    result = dict(settings=settings, best_epoch=best_epoch, validation_accuracy=best_key[0],
                  validation_f1=best_key[1], seconds=time.perf_counter()-started, device=str(dev),
                  initial_validation=initial_validation,data_fingerprint=fingerprint)
    result_path.write_text(json.dumps(result, indent=2))
    return result


def evaluate_candidate(corpus, directory):
    """Load the validation-selected checkpoint for held-out evaluation."""
    directory = Path(directory)
    result = json.loads((directory / 'selection.json').read_text())
    settings = result['settings']
    dev = _device()
    tokenizer = AutoTokenizer.from_pretrained(directory / 'tokenizer')
    config_directory = directory / 'encoder_config'
    if not config_directory.exists():
        config = AutoConfig.from_pretrained(settings['model_id'],revision=_revision(settings['model_id']))
        config.save_pretrained(config_directory)
    model = IntentTransformer(settings['model_id'], len(corpus.labels), AutoConfig.from_pretrained(config_directory),
                              normalize_cls=settings.get('normalize_cls',False))
    model.load_state_dict(torch.load(directory / 'best.pt', map_location='cpu', weights_only=True))
    model.to(dev)
    validation_tokens=tokenizer(corpus.text['val'],truncation=True,max_length=settings['max_len'],
                                padding='max_length',return_tensors='pt')
    restored_validation=predict(model,validation_tokens,dev)
    recorded_validation=np.load(directory/'val_proba.npy')
    difference=float(np.max(np.abs(restored_validation-recorded_validation)))
    if difference>1e-3:
        raise RuntimeError('Restored neural checkpoint does not reproduce its saved validation probabilities')
    verification=dict(max_abs_probability_difference=difference,
                      restored_validation=scores(corpus.y['val'],restored_validation.argmax(1),restored_validation),
                      recorded_accuracy=result['validation_accuracy'])
    encoded = tokenizer(corpus.text['test'], truncation=True, max_length=settings['max_len'],
                        padding='max_length', return_tensors='pt')
    started=time.perf_counter()
    test_probability=predict(model,encoded,dev)
    verification['test_forward_seconds']=time.perf_counter()-started
    (directory/'checkpoint_check.json').write_text(json.dumps(verification,indent=2))
    return test_probability
