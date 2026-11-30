"""Fine-tuning of the CODE-AE shared encoder, with optional class weighting.

DERIVED FROM CODE-AE `fine_tuning.py`.
"""

import os
from collections import defaultdict
from itertools import chain

import torch
import torch.nn as nn

from .upstream import (
    EncoderDecoder,
    MLP,
    evaluate_target_classification_epoch,
    model_save_check,
    predict_target_classification,
)

from .class_weighting import WeightedBCEWithLogitsLoss


class _PairsOnly:
    """Expose a `(x, y, w)` dataloader as `(x, y)` for upstream evaluation code."""

    def __init__(self, dataloader):
        self._dataloader = dataloader

    def __iter__(self):
        for batch in self._dataloader:
            yield batch[0], batch[1]

    def __len__(self):
        return len(self._dataloader)


def _for_evaluation(dataloader):
    """Wrap only if the loader actually carries weights."""
    dataset = getattr(dataloader, "dataset", None)
    if dataset is not None and len(dataset) > 0 and len(dataset[0]) > 2:
        return _PairsOnly(dataloader)
    return dataloader


def classification_train_step(model, batch, loss_fn, device, optimizer, history,
                              scheduler=None, clip=None):
    """One optimisation step. Identical to upstream except for the weight tensor."""
    model.zero_grad()
    model.train()

    x = batch[0].to(device)
    y = batch[1].to(device)
    # [study] a third element, when present, holds per-sample loss weights
    sample_weights = batch[2].to(device) if len(batch) > 2 else None

    loss = loss_fn(model(x), y.double().unsqueeze(1), sample_weights=sample_weights)

    optimizer.zero_grad()
    loss.backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    history['bce'].append(loss.cpu().detach().item())
    return history


def fine_tune_encoder(encoder, train_dataloader, val_dataloader, seed, task_save_folder,
                      test_dataloader=None, metric_name='auroc', normalize_flag=False,
                      break_flag=False, test_df=None, **kwargs):
    """Attach a classifier head to `encoder` and fine-tune it on cell-line labels.

    Accepts `(x, y)` or `(x, y, w)` training batches; see module docstring.
    """
    target_decoder = MLP(input_dim=kwargs['latent_dim'],
                         output_dim=1,
                         hidden_dims=kwargs['classifier_hidden_dims']).to(kwargs['device'])
    target_classifier = EncoderDecoder(
        encoder=encoder, decoder=target_decoder,
        normalize_flag=normalize_flag).to(kwargs['device'])

    # [study] reduces to nn.BCEWithLogitsLoss when sample_weights is None
    classification_loss = WeightedBCEWithLogitsLoss()

    train_history = defaultdict(list)
    eval_train_history = defaultdict(list)
    eval_val_history = defaultdict(list)
    eval_test_history = defaultdict(list)

    eval_train_dataloader = _for_evaluation(train_dataloader)  # [study]

    encoder_module_indices = [i for i in range(len(list(encoder.modules())))
                              if str(list(encoder.modules())[i]).startswith('Linear')]

    reset_count = 1
    lr = kwargs['lr']
    checkpoint_path = os.path.join(task_save_folder, f'target_classifier_{seed}.pt')

    target_classification_params = [target_classifier.decoder.parameters()]
    optimizer = torch.optim.AdamW(chain(*target_classification_params), lr=lr)

    for epoch in range(kwargs['train_num_epochs']):
        if epoch % 50 == 0:
            print(f'Fine tuning epoch {epoch}')

        for batch in train_dataloader:
            train_history = classification_train_step(
                model=target_classifier, batch=batch, loss_fn=classification_loss,
                device=kwargs['device'], optimizer=optimizer, history=train_history)

        eval_train_history = evaluate_target_classification_epoch(
            classifier=target_classifier, dataloader=eval_train_dataloader,
            device=kwargs['device'], history=eval_train_history)
        eval_val_history = evaluate_target_classification_epoch(
            classifier=target_classifier, dataloader=val_dataloader,
            device=kwargs['device'], history=eval_val_history)

        if test_dataloader is not None:
            eval_test_history = evaluate_target_classification_epoch(
                classifier=target_classifier, dataloader=test_dataloader,
                device=kwargs['device'], history=eval_test_history)

        save_flag, stop_flag = model_save_check(
            history=eval_val_history, metric_name=metric_name,
            tolerance_count=10, reset_count=reset_count)

        if save_flag:
            torch.save(target_classifier.state_dict(), checkpoint_path)

        if stop_flag:
            try:
                # Unfreeze one more encoder layer and decay the learning rate.
                ind = encoder_module_indices.pop()
                print(f'Unfreezing {epoch}')
                target_classifier.load_state_dict(torch.load(checkpoint_path))
                target_classification_params.append(
                    list(target_classifier.encoder.modules())[ind].parameters())
                lr = lr * kwargs['decay_coefficient']
                optimizer = torch.optim.AdamW(chain(*target_classification_params), lr=lr)
                reset_count += 1
            except IndexError:
                break

    target_classifier.load_state_dict(torch.load(checkpoint_path))

    if test_df is not None:
        predict_target_classification(
            classifier=target_classifier, test_df=test_df, device=kwargs['device'])

    return target_classifier, (train_history, eval_train_history,
                               eval_val_history, eval_test_history)
