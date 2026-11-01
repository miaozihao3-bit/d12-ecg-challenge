"""MAE预训练：用完整12导ECG做掩码自编码器预训练。

输入：12通道（被掩码的导联填0）
输出：3通道VCG → 固定矩阵A投影 → 12导
损失：只在被掩码的导联上计算CC

掩码策略（混合）：
- 50%：掩码胸导V1~V6（模拟六导→12导）
- 30%：只留I导，掩码其余11导（模拟单导→12导）
- 20%：随机掩码6~11个导联
"""
import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES

HERE = os.path.dirname(__file__)


class MAEDataset(Dataset):
    """掩码自编码器数据集：输入完整12导，随机掩码后输出。"""
    def __init__(self, Y, sids, split='train', val_frac=0.2, seed=42):
        # 按被试划分
        rng = np.random.RandomState(seed)
        uniq = sorted(set(sids.tolist()))
        rng.shuffle(uniq)
        n_val = max(1, int(len(uniq) * val_frac))
        val_sids = set(uniq[:n_val])
        mask = np.array([(s in val_sids) for s in sids])
        if split == 'train':
            self.Y = Y[~mask].astype(np.float32)
        else:
            self.Y = Y[mask].astype(np.float32)
        self.rng = np.random.RandomState(seed if split == 'train' else seed + 100)
        print(f"MAE {split}: {len(self.Y)} 段")

    def __len__(self):
        return len(self.Y)

    def _random_mask(self):
        """生成掩码：返回可见导联的索引列表。"""
        r = self.rng.rand()
        if r < 0.5:
            # 掩码胸导V1~V6（索引6-11），可见肢体导0-5
            visible = list(range(6))
        elif r < 0.8:
            # 只留I导（索引0），掩码其余11导
            visible = [0]
        else:
            # 随机掩码6~11个导联
            n_mask = self.rng.randint(6, 12)
            all_leads = list(range(12))
            self.rng.shuffle(all_leads)
            visible = sorted(all_leads[12 - n_mask:])
        return visible

    def __getitem__(self, idx):
        y = self.Y[idx]  # (12, 5000) mV尺度
        visible = self._random_mask()
        # 输入：12通道，被掩码的位置填0
        x = np.zeros_like(y)
        x[visible] = y[visible]
        # 掩码标记：1=被掩码（需要重建），0=可见
        mask = np.ones(12, dtype=np.float32)
        mask[visible] = 0.0
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)


def masked_cc_loss(pred, true, mask):
    """全部12导CC损失，掩码导联权重×2。
    既学保留可见导联，又重点学推断缺失导联。
    pred, true: (B, 12, T)
    mask: (B, 12)，1=被掩码
    """
    B, C, T = pred.shape
    total_loss = 0.0
    total_weight = 0.0
    for b in range(B):
        for c in range(C):
            p = pred[b, c] - pred[b, c].mean()
            t = true[b, c] - true[b, c].mean()
            denom = torch.sqrt((p ** 2).sum() * (t ** 2).sum()) + 1e-8
            cc = (p * t).sum() / denom
            w = 2.0 if mask[b, c] > 0.5 else 1.0
            total_loss += w * (1.0 - cc)
            total_weight += w
    return total_loss / max(total_weight, 1)


def train_one_epoch(model, loader, optimizer, device, scaler):
    model.train()
    total_loss = 0.0
    total_cc = 0.0
    n_batches = 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            pred = model(x)
            loss = masked_cc_loss(pred, y, mask)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        # 计算全部12导的平均CC（监控，和下游评估口径一致）
        with torch.no_grad():
            B, C, T = pred.shape
            ccs = []
            for b in range(B):
                for c in range(C):
                    p = pred[b, c] - pred[b, c].mean()
                    t = y[b, c] - y[b, c].mean()
                    denom = torch.sqrt((p**2).sum() * (t**2).sum()) + 1e-8
                    ccs.append(((p*t).sum() / denom).item())
            total_cc += np.mean(ccs) if ccs else 0
        n_batches += 1
    return total_loss / n_batches, total_cc / n_batches


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_cc = 0.0
    n_batches = 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            pred = model(x)
            loss = masked_cc_loss(pred, y, mask)
        total_loss += loss.item()
        B, C, T = pred.shape
        ccs = []
        for b in range(B):
            for c in range(C):
                p = pred[b, c] - pred[b, c].mean()
                t = y[b, c] - y[b, c].mean()
                denom = torch.sqrt((p**2).sum() * (t**2).sum()) + 1e-8
                ccs.append(((p*t).sum() / denom).item())
        total_cc += np.mean(ccs) if ccs else 0
        n_batches += 1
    return total_loss / n_batches, total_cc / n_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', default='vcg_wavenet_e', choices=['vcg_wavenet_e', 'vcg_transformer'])
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--tag', default='mae1')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--downsample', type=int, default=10)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 加载完整12导数据
    d = np.load(os.path.join(HERE, 'data', 'd6_d12.npz'))
    Y = d['Y']  # (N, 12, 5000) mV尺度
    sids = d['sids']
    print(f"加载12导数据: {Y.shape}, 被试数: {len(set(sids.tolist()))}")

    train_ds = MAEDataset(Y, sids, split='train', seed=42)
    val_ds = MAEDataset(Y, sids, split='val', seed=42)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 构建模型：输入12通道
    if args.kind == 'vcg_transformer':
        model = build_model(args.kind, n_leads_in=12, downsample=args.downsample)
    else:
        model = build_model(args.kind, n_leads_in=12)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型: {args.kind} | 输入12导 | 参数: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda')

    best_val_cc = -1
    best_epoch = 0
    patience = 15
    no_improve = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_cc = train_one_epoch(model, train_loader, optimizer, device, scaler)
        val_loss, val_cc = validate(model, val_loader, device)
        scheduler.step()
        dt = time.time() - t0
        print(f"ep {ep:02d} loss={train_loss:.4f} trainCC={train_cc:.4f} | "
              f"val loss={val_loss:.4f} valCC={val_cc:.4f} ({dt:.0f}s)")

        if val_cc > best_val_cc:
            best_val_cc = val_cc
            best_epoch = ep
            no_improve = 0
            save_path = os.path.join(HERE, 'weights', f'{args.kind}_mae_{args.tag}_{args.seed}.pt')
            torch.save(model.state_dict(), save_path)
            print(f"  -> 保存最佳权重 (valCC={val_cc:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"早停 ep {ep}，最佳 epoch {best_epoch} valCC={best_val_cc:.4f}")
                break

    print(f"\nMAE预训练完成: {args.kind} | 最佳 valCC={best_val_cc:.4f} @ ep{best_epoch}")
    print(f"权重: weights/{args.kind}_mae_{args.tag}_{args.seed}.pt")


if __name__ == '__main__':
    main()
