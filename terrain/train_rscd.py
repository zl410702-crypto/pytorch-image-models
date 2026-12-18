"""Run the three-model RSCD benchmark from the root of the timm checkout.

    python -m terrain.train_rscd --data /path/to/RSCD --output /path/to/run --modes head full

Run with --smoke first to check cached weights, data loading, AMP, and one epoch
on a few images per class. Its artifacts go under OUTPUT/smoke. Rerun the same
full command to resume from the latest completed epoch.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from timm.data import resolve_model_data_config
from timm.models import create_model, resolve_model_input_args
from timm.scheduler.cosine_lr import CosineLRScheduler
from timm.utils import random_seed


# Modules used by each model's forward_head(). ViT-Small uses CLS token pooling.
HEAD_MODULES = {
    'resnet50.a1_in1k': ('global_pool', 'fc'),
    'mobilenetv3_large_100.ra_in1k': ('global_pool', 'conv_head', 'norm_head', 'act2', 'flatten', 'classifier'),
    'vit_small_patch16_224.augreg_in1k': ('fc_norm', 'head_drop', 'head'),
}
MODELS = tuple(HEAD_MODULES)
SPLITS = ('train', 'vali_20k', 'test_50k')
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
NUM_CLASSES = 27
IMAGE_SIZE = 240
EFFECTIVE_BATCH = 64
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.05
WARMUP_FRACTION = 0.05
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='RSCD directory with the three original splits')
    parser.add_argument('--output', type=Path, required=True, help='directory for checkpoints and results')
    parser.add_argument(
        '--modes', nargs='+', choices=('head', 'full'), default=['full'],
        help='head trains all forward_head parameters; full fine-tunes the entire model',
    )
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--micro-batch', type=int, default=32, help='batch before gradient accumulation')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--smoke', action='store_true', help='check train/validation only on a few images per class')
    args = parser.parse_args()
    if len(args.modes) != len(set(args.modes)):
        parser.error('--modes cannot contain duplicates')
    if args.epochs < 1 or args.workers < 0:
        parser.error('--epochs must be positive and --workers must be non-negative')
    if args.micro_batch < 1 or EFFECTIVE_BATCH % args.micro_batch:
        parser.error(f'--micro-batch must be a positive divisor of {EFFECTIVE_BATCH}')
    return args


def scan_split(root: Path, split: str) -> list[tuple[Path, str]]:
    directory = root / split
    if not directory.is_dir():
        raise ValueError(f'Missing RSCD split: {directory}')
    paths = directory.glob('*/*') if split == 'train' else directory.iterdir()
    samples = []
    for path in sorted(p for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS):
        _, separator, label = path.stem.partition('-')
        if not separator or not label:
            raise ValueError(f'Missing class in filename: {path}')
        label = label.replace('-', '_')
        if split == 'train' and label != path.parent.name.replace('-', '_'):
            raise ValueError(f'Class directory and filename disagree: {path}')
        samples.append((path, label))
    return samples


def load_splits(root: Path, smoke: bool) -> tuple[dict, list[str], dict]:
    splits = {}
    signatures = {}
    labels = []
    for split in SPLITS[:2] if smoke else SPLITS:
        rows = scan_split(root, split)
        counts = Counter(label for _, label in rows)
        if split == 'train':
            labels = sorted(counts)
            if len(labels) != NUM_CLASSES:
                raise ValueError(f'Expected {NUM_CLASSES} training classes, found {len(labels)}')
        elif counts.keys() != set(labels):
            raise ValueError(
                f'{split} class mismatch. Missing: {sorted(set(labels) - counts.keys())}; '
                f'extra: {sorted(counts.keys() - set(labels))}'
            )

        digest = hashlib.sha256()
        for path, _ in rows:
            digest.update(bytes(path.relative_to(root)) + b'\0')
        signatures[split] = {'counts': dict(counts), 'paths_sha256': digest.hexdigest()}
        print(f'{split}: {len(rows):,} images across {len(counts)} classes', flush=True)

        if smoke:
            # Use enough examples to exercise gradient accumulation and a partial group.
            budget = Counter({label: 3 if split == 'train' else 1 for label in labels})
            subset = []
            for path, label in rows:
                if budget[label]:
                    subset.append((path, label))
                    budget[label] -= 1
            rows = subset
        splits[split] = rows
    return splits, labels, signatures


class RscdDataset(Dataset):
    def __init__(self, rows: list, labels: list[str], transform: transforms.Compose):
        self.rows = rows
        self.class_to_index = {label: index for index, label in enumerate(labels)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.rows[index]
        try:
            with Image.open(path) as image:
                tensor = self.transform(image.convert('RGB'))
        except OSError as exc:
            raise OSError(f'Could not read RSCD image: {path}') from exc
        return tensor, self.class_to_index[label]


def build_model(name: str, pretrained: bool) -> nn.Module:
    model_args = resolve_model_input_args(name, {'img_size': IMAGE_SIZE}, num_classes=NUM_CLASSES)
    return create_model(pretrained=pretrained, **model_args)


def build_loader(rows: list, labels: list[str], model: nn.Module, args: argparse.Namespace, train: bool) -> DataLoader:
    cfg = resolve_model_data_config(model)
    steps = [transforms.CenterCrop(IMAGE_SIZE)]
    if train:
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend([transforms.ToTensor(), transforms.Normalize(cfg['mean'], cfg['std'])])
    return DataLoader(
        RscdDataset(rows, labels, transforms.Compose(steps)),
        batch_size=args.micro_batch,
        shuffle=train,
        num_workers=args.workers,
        pin_memory=args.device == 'cuda',
        generator=torch.Generator(),
    )


def train_epoch(
        model: nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        scheduler: CosineLRScheduler,
        device: torch.device,
        epoch: int,
        head_modules: tuple[str, ...],
) -> dict:
    model.train()
    if head_modules:
        # Keep the root in train mode for head dropout that uses model.training.
        # Every backbone child stays in eval so its buffers are frozen too.
        for name, module in model.named_children():
            module.train(name in head_modules)
    amp = device.type == 'cuda'
    accumulation = EFFECTIVE_BATCH // loader.batch_size
    loss_sum = torch.zeros((), device=device)
    steps_per_epoch = math.ceil(len(loader) / accumulation)
    skipped_updates = 0
    optimizer.zero_grad(set_to_none=True)

    for index, (images, targets) in enumerate(loader):
        group, offset = divmod(index, accumulation)
        group_samples = min(EFFECTIVE_BATCH, len(loader.dataset) - group * EFFECTIVE_BATCH)
        images = images.to(device, non_blocking=amp)
        targets = targets.to(device, non_blocking=amp)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            batch_loss = nn.functional.cross_entropy(model(images), targets, reduction='sum')
        loss_sum += batch_loss.detach()
        scaler.scale(batch_loss / group_samples).backward()

        if offset == accumulation - 1 or index + 1 == len(loader):
            scheduler.step_update((epoch - 1) * steps_per_epoch + group)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += scaler.get_scale() < scale_before
            optimizer.zero_grad(set_to_none=True)
            if (group + 1) % 500 == 0:
                print(f'Epoch {epoch}: {group + 1:,}/{steps_per_epoch:,} steps', flush=True)

    loss = loss_sum.item() / len(loader.dataset)
    if not math.isfinite(loss) or skipped_updates == steps_per_epoch:
        raise RuntimeError(
            f'Epoch {epoch} failed: loss={loss}, AMP skipped {skipped_updates}/{steps_per_epoch} updates'
        )
    return {'loss': loss, 'amp_skipped_updates': skipped_updates}


def classification_metrics(confusion: torch.Tensor, labels: list[str]) -> dict:
    true_positives = confusion.diag()
    support = confusion.sum(1)
    predicted = confusion.sum(0)
    recall = true_positives / support.clamp_min(1)
    f1 = 2 * true_positives / (support + predicted).clamp_min(1)
    return {
        'macro_f1': f1.mean().item(),
        'top1': (true_positives.sum() / support.sum()).item(),
        'per_class': {
            label: {'recall': recall[index].item(), 'support': support[index].item()}
            for index, label in enumerate(labels)
        },
        'confusion_matrix': confusion.tolist(),
    }


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, labels: list[str], device: torch.device) -> dict:
    model.eval()
    classes = len(labels)
    counts = torch.zeros(classes * classes, dtype=torch.int64, device=device)
    amp = device.type == 'cuda'
    for images, targets in loader:
        images = images.to(device, non_blocking=amp)
        targets = targets.to(device, non_blocking=amp)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite logits during evaluation')
        indices = targets * classes + logits.argmax(dim=1)
        counts += torch.bincount(indices, minlength=counts.numel())
    return classification_metrics(counts.reshape(classes, classes).cpu(), labels)


def write_json(path: Path, value: dict) -> None:
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    pending.replace(path)


def save_epoch(path: Path, state: dict) -> None:
    pending = path.with_suffix('.tmp')
    torch.save(state, pending)
    pending.replace(path)


def score(metrics: dict) -> tuple[float, float]:
    return metrics['macro_f1'], metrics['top1']


def train_model(
        name: str,
        mode: str,
        splits: dict,
        labels: list[str],
        args: argparse.Namespace,
        device: torch.device,
) -> dict:
    directory = args.output / mode / name
    directory.mkdir(parents=True, exist_ok=True)
    last_path = directory / 'last.pt'
    epochs = 1 if args.smoke else args.epochs
    state = torch.load(last_path, map_location='cpu', weights_only=True) if last_path.exists() else None
    if state and len(state['metadata']['history']) == epochs:
        return state['metadata']

    random_seed(SEED)
    model = build_model(name, pretrained=state is None).to(device)
    head_modules = HEAD_MODULES[name] if mode == 'head' else ()
    if head_modules:
        model.requires_grad_(False)
        for module_name in head_modules:
            model.get_submodule(module_name).requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_params = sum(parameter.numel() for parameter in trainable)
    print(f'Training {name} [{mode}], {trainable_params:,} trainable parameters', flush=True)
    train_loader = build_loader(splits['train'], labels, model, args, train=True)
    val_loader = build_loader(splits['vali_20k'], labels, model, args, train=False)
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = epochs * math.ceil(len(train_loader) / (EFFECTIVE_BATCH // args.micro_batch))
    warmup_steps = round(total_steps * WARMUP_FRACTION)
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=total_steps - warmup_steps,
        warmup_t=warmup_steps,
        warmup_lr_init=LEARNING_RATE / 100,
        warmup_prefix=True,
        t_in_epochs=False,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    metadata = {
        'model': name,
        'mode': mode,
        'trainable_params': trainable_params,
        'history': [],
        'best_epoch': None,
        'validation': None,
        'training_seconds': 0.0,
        'peak_allocated_gib': None,
    }
    if state:
        metadata = state['metadata']
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        del state

    for epoch in range(len(metadata['history']) + 1, epochs + 1):
        random_seed(SEED + epoch)
        train_loader.generator.manual_seed(SEED + epoch)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        training = train_epoch(model, train_loader, optimizer, scaler, scheduler, device, epoch, head_modules)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device) / 1024**3
            metadata['peak_allocated_gib'] = max(metadata['peak_allocated_gib'] or 0, peak)
        metadata['training_seconds'] += time.monotonic() - started

        metrics = evaluate(model, val_loader, labels, device)
        metadata['history'].append({
            'epoch': epoch,
            **training,
            'macro_f1': metrics['macro_f1'],
            'top1': metrics['top1'],
        })
        previous_best = metadata['best_epoch']
        is_best = metadata['validation'] is None or score(metrics) > score(metadata['validation'])
        if is_best:
            metadata['validation'] = metrics
            metadata['best_epoch'] = epoch
            # Publish the checkpoint before committing its epoch to last.pt.
            save_epoch(directory / f'best-{epoch}.pt', {'model': model.state_dict(), 'labels': labels})
        save_epoch(last_path, {
            'metadata': metadata,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(),
        })
        if is_best and previous_best is not None:
            (directory / f'best-{previous_best}.pt').unlink(missing_ok=True)
        print(
            f'{name} [{mode}] epoch {epoch}/{epochs} loss={training["loss"]:.4f} '
            f'val_macro_f1={metrics["macro_f1"]:.4f} val_top1={metrics["top1"]:.4f} '
            f'amp_skipped={training["amp_skipped_updates"]}',
            flush=True,
        )
    return metadata


def test_model(
        result: dict,
        rows: list,
        labels: list[str],
        args: argparse.Namespace,
        device: torch.device,
) -> dict:
    name = result['model']
    directory = args.output / result['mode'] / name
    path = directory / 'result.json'
    if path.exists():
        return json.loads(path.read_text())

    model = build_model(name, pretrained=False).to(device)
    checkpoint = directory / f'best-{result["best_epoch"]}.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state['model'])
    del state
    loader = build_loader(rows, labels, model, args, train=False)
    result = {**result, 'labels': labels, 'test': evaluate(model, loader, labels, device)}
    write_json(path, result)
    return result


def report(results: list[dict], output: Path) -> None:
    ranked = sorted(results, key=lambda result: score(result['validation']), reverse=True)
    rows = []
    mode_ranks = Counter()
    for rank, result in enumerate(ranked, 1):
        test = result.get('test', {})
        mode = result['mode']
        mode_ranks[mode] += 1
        rows.append({
            'validation_rank': rank,
            'mode_rank': mode_ranks[mode],
            'mode': mode,
            'model': result['model'],
            'trainable_params': result['trainable_params'],
            'best_epoch': result['best_epoch'],
            'val_macro_f1': result['validation']['macro_f1'],
            'val_top1': result['validation']['top1'],
            'test_macro_f1': test.get('macro_f1'),
            'test_top1': test.get('top1'),
            'train_minutes': round(result['training_seconds'] / 60, 2),
            'peak_allocated_gib': result['peak_allocated_gib'],
        })
    pending = output / 'summary.tmp'
    with pending.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(output / 'summary.csv')
    print(f'Validation winner: {ranked[0]["model"]} [{ranked[0]["mode"]}]', flush=True)
    for row in rows:
        if row['mode_rank'] == 1:
            print(f'{row["mode"]} winner: {row["model"]}', flush=True)
    print(f'Summary: {output / "summary.csv"}', flush=True)


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    args.data = args.data.resolve()
    if args.smoke:
        args.output /= 'smoke'
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        splits, labels, signatures = load_splits(args.data, args.smoke)
        config = {
            **{key: value for key, value in vars(args).items() if key not in {'data', 'output'}},
            'data': str(args.data),
            'models': list(MODELS),
            'image_size': IMAGE_SIZE,
            'effective_batch': EFFECTIVE_BATCH,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_fraction': WARMUP_FRACTION,
            'seed': SEED,
            'labels': labels,
            'splits': signatures,
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        config_path = args.output / 'config.json'
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError(f'Existing run uses a different configuration: {args.output}')
        else:
            write_json(config_path, config)

        results = [train_model(name, mode, splits, labels, args, device) for mode in args.modes for name in MODELS]
        if not args.smoke:
            results = [test_model(result, splits['test_50k'], labels, args, device) for result in results]
        report(results, args.output)


if __name__ == '__main__':
    run(parse_args())
