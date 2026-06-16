"""
Nation-wise and nation-balanced training variants.
  # Nation-balanced: standard folds but balance sampling across nations per epoch
"""

import argparse
import copy
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from torch_geometric.loader import NeighborLoader

from src.models.transformers import TransformerGNN, TransformerOnly

FOLD_K = 5

# Nations used for balanced sampling (top-18 by count)
BALANCED_NATIONS = [
    'US', 'CN', 'JP', 'GB', 'DE',
    'IT', 'IN', 'BR', 'FR', 'CA',
    'AU', 'ES', 'KR', 'IR', 'RU',
    'NL', 'TR', 'PL',
]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def get_optimizer_params(model, model_type, base_lr, layer_decay=1.0):
    if model_type in ['TransformerGNN', 'TFonly']:
        param_groups = []
        num_layers = model.n_layers
        layer_lrs = [base_lr * (layer_decay ** (num_layers - i)) for i in range(num_layers + 1)]

        assigned_names = set()

        def take(pred):
            picked = [(n, p) for n, p in model.named_parameters()
                      if p.requires_grad and n not in assigned_names and pred(n)]
            for n, _ in picked:
                assigned_names.add(n)
            return [p for _, p in picked]

        param_groups.append({'params': take(lambda n: 'token' in n), 'lr': layer_lrs[0]})

        for i in range(num_layers):
            param_groups.append({
                'params': take(lambda n, i=i: f'encoder.layers.{i}.' in n),
                'lr': layer_lrs[i + 1],
            })

        param_groups.append({'params': take(lambda n: True), 'lr': base_lr})

        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        grouped = sum(sum(p.numel() for p in g['params']) for g in param_groups)
        assert total == grouped, (
            f'Ungrouped parameters! missing {total - grouped} elements.'
        )
        return param_groups
    else:
        return [{'params': model.parameters(), 'lr': base_lr}]


def create_model(model_type, vocab_size, max_len, hidden_dim, n_layers):
    attn_heads = 12 if hidden_dim > 192 else 6
    if model_type == 'TransformerGNN':
        model = TransformerGNN(
            vocab_size=vocab_size, max_len=max_len, hidden=hidden_dim,
            n_layers=n_layers, attn_heads=attn_heads,
            root_weight=True, root_weight_concated=True,
            weighted_graph=False,
        )
    elif model_type == 'TFonly':
        model = TransformerOnly(
            vocab_size=vocab_size, max_len=max_len, hidden=hidden_dim,
            n_layers=n_layers, attn_heads=attn_heads,
        )
    else:
        raise ValueError(f'Unknown model type: {model_type}')
    return model


def uses_graph(model_type):
    return model_type == 'TransformerGNN'

# ---------------------------------------------------------------------------
# Nation-balanced: per-epoch equal sampling across nations, then ISNS
# ---------------------------------------------------------------------------

def train_one_fold_nation_balanced(
        model, model_type, researcherData,
        train_mask, test_mask,
        device, args):
    """
    Same training loop as train_one_fold, but each epoch first balances the
    training pool by sampling min_nat_size examples from each nation, then
    applies ISNS undersampling on the resulting balanced pool.

    Returns:best_model_state_dict, test_logits, metrics dict
    """
    graph = uses_graph(model_type)
    batch_size = args.batch_size
    num_neighbors = args.num_neighbors
    max_epochs = args.max_epochs
    lr = args.lr_base * batch_size / 128
    warmup_epochs = max_epochs // 10

    test_loader = NeighborLoader(
        researcherData, batch_size=batch_size, num_neighbors=[-1],
        shuffle=False, input_nodes=test_mask,
        weight_attr='edge_attr',
    )

    model = model.to(device)
    model.finetune_mode()
    model.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        get_optimizer_params(model, model_type, lr, layer_decay=1.0),
        lr=lr, betas=(0.9, 0.999), weight_decay=0.01,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0).to(device))

    if warmup_epochs > 0:
        sched1 = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1 / max(warmup_epochs, 1), end_factor=1, total_iters=warmup_epochs)
        sched2 = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1, end_factor=0, total_iters=max_epochs - warmup_epochs)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [sched1, sched2], [warmup_epochs])
    else:
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1, end_factor=0, total_iters=max_epochs)

    # Pre-compute per-nation train indices (constant across epochs)
    nation_tensor = researcherData.nation_tensor
    valid_nations = []
    nation_train_indices = {}
    for nat in BALANCED_NATIONS:
        nat_code = researcherData.affil_nation_categories.index(nat) if nat in researcherData.affil_nation_categories else -1
        nat_mask = train_mask & (nation_tensor == nat_code)
        idxs = torch.where(nat_mask)[0]
        if idxs.numel() > 0:
            valid_nations.append(nat)
            nation_train_indices[nat] = idxs

    if not valid_nations:
        raise RuntimeError('No valid nations found in training mask.')

    for epoch in range(max_epochs):
        # Step 1: Nation-balanced sampling — find min size, then subsample each
        min_size = min(idxs.numel() for idxs in nation_train_indices.values())

        sampled_indices = []
        for nat in valid_nations:
            idxs = nation_train_indices[nat]
            if idxs.numel() <= min_size:
                sampled_indices.append(idxs)
            else:
                sampled_indices.append(idxs[torch.randperm(idxs.numel())[:min_size]])
        sampled_indices = torch.cat(sampled_indices)

        balanced_mask = torch.zeros(len(researcherData.y), dtype=torch.bool)
        balanced_mask[sampled_indices] = True

        # Step 2: ISNS undersampling on the balanced pool
        pos_samples = balanced_mask & researcherData.y
        neg_samples = balanced_mask & ~researcherData.y
        pos_neg_ratio = math.sqrt(pos_samples.sum().item() / max(neg_samples.sum().item(), 1))

        if pos_neg_ratio > 1:
            num_pos = int(pos_samples.sum().item() / pos_neg_ratio)
            num_neg = neg_samples.sum().item()
        else:
            num_pos = pos_samples.sum().item()
            num_neg = int(neg_samples.sum().item() * pos_neg_ratio)

        selected_pos = torch.where(pos_samples)[0][torch.randperm(pos_samples.sum())[:num_pos]]
        selected_neg = torch.where(neg_samples)[0][torch.randperm(neg_samples.sum())[:num_neg]]
        undersampled_mask = torch.zeros(len(researcherData.y), dtype=torch.bool)
        undersampled_mask[torch.cat([selected_pos, selected_neg])] = True

        train_loader = NeighborLoader(
            researcherData, batch_size=batch_size, num_neighbors=[num_neighbors],
            shuffle=True, input_nodes=undersampled_mask,
            weight_attr='edge_attr',
        )

        model.train()
        train_loss = 0
        for batch in train_loader:
            x = batch.x.to(device).to(torch.int32)
            y = batch.y[:batch.batch_size].to(device).float()
            optimizer.zero_grad()
            if graph:
                output = model(x, batch.edge_index.to(device))[:batch.batch_size]
            else:
                output = model(x)[:batch.batch_size]
            loss = criterion(output[:, 0], y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        test_pos = researcherData.y[test_mask]
        test_pred = torch.zeros(test_mask.sum(), dtype=torch.float32)
        count = 0
        test_loss = 0
        with torch.no_grad():
            for batch in test_loader:
                x = batch.x.to(device).to(torch.int32)
                y = batch.y[:batch.batch_size].to(device).float()
                if graph:
                    output = model(x, batch.edge_index.to(device))[:batch.batch_size]
                else:
                    output = model(x)[:batch.batch_size]
                output = output[:, 0]
                test_loss += criterion(output, y).item()
                test_pred[count:count + batch.batch_size] = output.sigmoid().cpu()
                count += batch.batch_size
        test_loss /= len(test_loader)

        precision, recall, thresholds = precision_recall_curve(test_pos.numpy(), test_pred.numpy())
        f1 = np.divide(2 * precision * recall, precision + recall,
                       out=np.zeros_like(precision), where=(precision + recall) != 0)
        f1_optimal = f1.max()
        threshold_optimal = thresholds[f1.argmax()] if len(thresholds) > 0 else 0.5
        auroc = roc_auc_score(test_pos.numpy(), test_pred.numpy())
        auprc = average_precision_score(test_pos.numpy(), test_pred.numpy())
        metrics = {
            'f1': float(f1_optimal), 'threshold': float(threshold_optimal),
            'auroc': float(auroc), 'auprc': float(auprc), 'epoch': epoch,
            'nations': valid_nations, 'min_nat_size': int(min_size),
        }

        print(f'  Epoch {epoch:3d} | train_loss={train_loss:.4f} | test_loss={test_loss:.4f} | '
              f'F1={f1_optimal:.4f} | AUROC={auroc:.4f} | AUPRC={auprc:.4f} '
              f'| balanced_pool={undersampled_mask.sum().item()} '
              f'(min_nat={min_size}, nations={len(valid_nations)})')

        scheduler.step()

    model.eval()
    final_logits = torch.zeros(test_mask.sum(), dtype=torch.float32)
    count = 0
    with torch.no_grad():
        for batch in test_loader:
            x = batch.x.to(device).to(torch.int32)
            if graph:
                output = model(x, batch.edge_index.to(device))[:batch.batch_size]
            else:
                output = model(x)[:batch.batch_size]
            final_logits[count:count + batch.batch_size] = output[:, 0].cpu()
            count += batch.batch_size

    return model.state_dict(), final_logits, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Nation-balanced training variants')
    parser.add_argument('--model', type=str, required=True,
                        choices=['TransformerGNN', 'TFonly'])
    parser.add_argument('--fold', type=int, required=True, choices=[1, 2, 3, 4, 5],
                        help='Fold number (1-5)')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--year-target', type=int, default=2021)
    parser.add_argument('--time-window', type=int, default=3)

    # Model hyperparameters
    parser.add_argument('--hidden-dim', type=int, default=768)
    parser.add_argument('--n-layers', type=int, default=1)
    parser.add_argument('--max-len', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr-base', type=float, default=1e-5)
    parser.add_argument('--max-epochs', type=int, default=20)
    parser.add_argument('--num-neighbors', type=int, default=16)

    # Paths
    parser.add_argument('--data-dir', type=str, default='./results/dataset')
    parser.add_argument('--output-dir', type=str, default='./results')
    parser.add_argument('--postfix', type=str, default='')

    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Model: {args.model}, Fold: {args.fold}, Seed: {args.seed}')

    # Output directories
    preds_dir = os.path.join(args.output_dir, 'preds')
    models_dir = os.path.join(args.output_dir, 'models')
    metrics_dir = os.path.join(args.output_dir, 'metrics')
    for d in [preds_dir, models_dir, metrics_dir]:
        os.makedirs(d, exist_ok=True)

    # Load data
    year_start = args.year_target - args.time_window
    year_end = args.year_target - 1
    file_name = f'{year_start}-{year_end}>>{args.year_target}.pt'
    data_file = os.path.join(args.data_dir, file_name)
    if not os.path.exists(data_file):
        print(f'ERROR: Data file not found: {data_file}')
        raise FileNotFoundError(data_file)
    print(f'Loading data from {data_file}...')
    researcherData = torch.load(data_file)
    vocab_size = len(researcherData.topic_dict) + 2

    k = FOLD_K
    input_indices = torch.where(researcherData.input_mask)[0]
    n_total = len(input_indices)
    fold_size = n_total // k

    set_seed(args.seed)
    perm = torch.randperm(n_total)
    shuffled_indices = input_indices[perm]

    fold_idx = args.fold - 1
    if fold_idx < k - 1:
        test_indices = shuffled_indices[fold_idx * fold_size:(fold_idx + 1) * fold_size]
        train_indices = torch.cat([shuffled_indices[:fold_idx * fold_size],
                                    shuffled_indices[(fold_idx + 1) * fold_size:]])
    else:
        test_indices = shuffled_indices[fold_idx * fold_size:]
        train_indices = shuffled_indices[:fold_idx * fold_size]

    train_mask = torch.zeros(len(researcherData.y), dtype=torch.bool)
    test_mask = torch.zeros(len(researcherData.y), dtype=torch.bool)
    train_mask[train_indices] = True
    test_mask[test_indices] = True

    print(f'Fold {args.fold}: train={train_mask.sum().item()}, test={test_mask.sum().item()}')
    print(f'  Positive rate (train): {(train_mask & researcherData.y).sum().item() / train_mask.sum().item():.4f}')
    print(f'  Positive rate (test):  {(test_mask & researcherData.y).sum().item() / test_mask.sum().item():.4f}')

    print(f'\n{"="*60}')
    print(f'Training: {args.model}, nat-balanced, fold={args.fold}, seed={args.seed}')
    print(f'{"="*60}')

    set_seed(args.seed)
    model = create_model(args.model, vocab_size,
                            max_len=args.max_len, hidden_dim=args.hidden_dim, n_layers=args.n_layers)
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    model_state_dict, logits, metrics = train_one_fold_nation_balanced(
        model, args.model, researcherData,
        train_mask, test_mask,
        device, args,
    )

    print(f'\nMetrics: F1={metrics["f1"]:.4f}, AUROC={metrics["auroc"]:.4f}, '
          f'AUPRC={metrics["auprc"]:.4f} (epoch {metrics["epoch"]})')

    tag = f'{args.postfix}-natbal_fold{args.fold}'

    torch.save(model_state_dict, os.path.join(models_dir, f'{tag}.pt'))
    torch.save(logits, os.path.join(preds_dir, f'{tag}_logits.pt'))

    metrics_path = os.path.join(metrics_dir, f'{tag}.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'Model:       {os.path.join(models_dir, tag + ".pt")}')
    print(f'Predictions: {os.path.join(preds_dir, tag + "_logits.pt")}')
    print(f'Metrics:     {metrics_path}')


if __name__ == '__main__':
    main()
