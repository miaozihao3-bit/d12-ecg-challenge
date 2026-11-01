"""下游微调：用MAE预训练权重初始化，输入统一12通道（缺失导填0）。

单导任务：x[0]=I导，其余11导填0
六导任务：x[0:6]=肢体6导，胸导6导填0
"""
import os, sys, argparse, time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES
from train import (load_task, augment_batch, per_lead_cc_global,
                   cc_rmse_report, train_step_loss, INPUT_SCALE, LOSS_TERMS)

HERE = os.path.dirname(__file__)


def to_12channel(x, task):
    """把1/6通道输入扩展为12通道，缺失导填0。"""
    B, C_in, L = x.shape
    x12 = torch.zeros(B, 12, L, device=x.device, dtype=x.dtype)
    if task in ('watch2twelve', 'single2twelve'):
        x12[:, 0:1] = x
    else:
        x12[:, 0:6] = x
    return x12


def get_missing_mask(task, B, device):
    """返回缺失导联掩码：1=缺失（需要重建），0=可见。"""
    mask = torch.zeros(B, 12, device=device)
    if task in ('watch2twelve', 'single2twelve'):
        mask[:, 1:] = 1.0  # 除I导外都缺失
    else:
        mask[:, 6:] = 1.0  # 胸导缺失
    return mask


def masked_cc_loss(pred, true, mask):
    """只在缺失导联上计算CC损失。"""
    B, C, T = pred.shape
    total_loss = 0.0
    n_valid = 0
    for b in range(B):
        for c in range(C):
            if mask[b, c] < 0.5:
                continue
            p = pred[b, c] - pred[b, c].mean()
            t = true[b, c] - true[b, c].mean()
            denom = torch.sqrt((p**2).sum() * (t**2).sum()) + 1e-8
            cc = (p * t).sum() / denom
            total_loss += (1.0 - cc)
            n_valid += 1
    return total_loss / max(n_valid, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='six2twelve',
                        choices=['watch2twelve', 'six2twelve'])
    parser.add_argument('--kind', default='vcg_wavenet_e',
                        choices=['vcg_wavenet_e', 'vcg_transformer'])
    parser.add_argument('--pretrained', required=True)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--tag', default='ft1')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--loss', default='cc_only',
                        choices=['cc_only', 'cc_mse', 'cc_var', 'full'])
    parser.add_argument('--downsample', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--missing_only', action='store_true',
                        help='损失只算缺失导联（和MAE预训练一致）')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    LOSS_TERMS["mse"] = args.loss in ("full", "cc_mse")
    LOSS_TERMS["var"] = args.loss in ("full", "cc_var")

    Xtr, Ytr, Xva, Yva = load_task(args.task, seed=42)
    print(f"任务 {args.task} | 训练 {len(Xtr)} / 验证 {len(Xva)} | "
          f"missing_only={args.missing_only}")

    if args.kind == 'vcg_transformer':
        model = build_model(args.kind, n_leads_in=12, downsample=args.downsample)
    else:
        model = build_model(args.kind, n_leads_in=12)

    state = torch.load(args.pretrained, map_location=device, weights_only=True)
    model.load_state_dict(state)
    print(f"加载MAE预训练: {args.pretrained}")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)

    def lr_lambda(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        progress = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda')

    train_loader = DataLoader(TensorDataset(Xtr, Ytr),
                              batch_size=args.batch_size, shuffle=True)

    best_r = -1
    best_epoch = 0
    no_improve = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        total_cc = 0.0
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x = augment_batch(x, args.task)
            x12 = to_12channel(x, args.task)
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                pred = model(x12)
                if args.missing_only:
                    mask = get_missing_mask(args.task, x12.shape[0], device)
                    loss = masked_cc_loss(pred, y, mask)
                    cc = 1.0 - loss.item()
                else:
                    loss, cc = train_step_loss(pred, y)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            total_cc += cc
            n_batches += 1
        scheduler.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xva), 32):
                xb = Xva[i:i+32].to(device)
                x12 = to_12channel(xb, args.task)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    preds.append(model(x12).float().cpu())
        yp = torch.cat(preds).numpy()
        yt = Yva.numpy()
        r, ccs, rmse_m, bonus = cc_rmse_report(yp, yt, args.task)
        dt = time.time() - t0

        limb = ccs[:6].mean()
        chest = ccs[6:].mean()
        print(f"ep {ep:02d} loss={total_loss/n_batches:.4f} trainCC={total_cc/n_batches:.4f} | "
              f"val r={r:.4f} 肢体={limb:.3f} 胸导={chest:.3f} "
              f"RMSE={rmse_m:.0f}µV +{bonus:.2f} ({dt:.0f}s)")

        if r > best_r:
            best_r = r
            best_epoch = ep
            no_improve = 0
            save_path = os.path.join(HERE, 'weights',
                                     f'{args.kind}_{args.task}_{args.tag}_{args.seed}.pt')
            torch.save(model.state_dict(), save_path)
            print(f"  -> 保存最佳 (r={r:.4f})")
        else:
            no_improve += 1
            if no_improve >= 15:
                print(f"早停 ep {ep}，最佳 ep{best_epoch} r={best_r:.4f}")
                break

    print(f"\n微调完成: {args.kind} {args.task} | 最佳 r={best_r:.4f} @ ep{best_epoch}")


if __name__ == '__main__':
    main()
