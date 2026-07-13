"""Training loops for supervised and Mean Teacher experiments."""
from __future__ import annotations

from typing import Dict, Optional, Callable

import torch
from torch import nn, Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from wdcnet.engine.losses.supervised import supervised_loss
from wdcnet.engine.hooks import Hook, EarlyStoppingException
from wdcnet.engine.ema import update_ema_model
from wdcnet.engine.scheduler import cosine_ema_momentum, linear_warmup_lambda
from wdcnet.engine.mean_teacher import train_step_mean_teacher
from wdcnet.utils.checkpoint import BestModelTracker
from scripts.evaluate import evaluate_model, append_metrics_csv
from wdcnet.data.transforms.wavelet import WaveletDecomposition
from wdcnet.data.transforms.augmentations import build_weak_augment, build_strong_augment


def train_supervised(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    device: str,
    optimizer: torch.optim.Optimizer,
    out_dir: Path,
    f1_average: str,
    prepare_batch_train: Callable,
    prepare_batch_eval: Callable,
    best_metric_name: str = "val_acc",
    best_maximize: bool = True,
    label_smoothing: float = 0.0,
    epochs: int = 1,
    weak_augment_enabled: bool = False,
    hooks: Optional[list[Hook]] = None,
    prepare_batch: Optional[Callable] = None,
) -> BestModelTracker:
    if prepare_batch is not None:
        prepare_batch_train = prepare_batch_train or prepare_batch
        prepare_batch_eval = prepare_batch_eval or prepare_batch
    metrics_csv = (out_dir / "metrics.csv")
    header = ["epoch", "split", "loss", "acc", "f1", "roc_auc", "pr_auc"]

    device_t = torch.device(device)
    model.to(device_t)
    tracker = BestModelTracker(metric_name=best_metric_name, maximize=best_maximize)

    if prepare_batch is not None:
        prepare_batch_train = prepare_batch
        prepare_batch_eval = prepare_batch

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_n = 0
        pbar = tqdm(loaders["train"], desc=f"[train] epoch {epoch}", leave=False)
        for batch in pbar:
            x, y = prepare_batch_train(batch)
            if isinstance(x, dict):
                x = {k: v.to(device_t) for k, v in x.items()}
            else:
                x = x.to(device_t)
            y = y.to(device_t)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            loss = supervised_loss(logits, y, label_smoothing=float(label_smoothing))
            
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * int(y.numel())
            running_n += int(y.numel())
            if running_n > 0:
                pbar.set_postfix({"loss": f"{running_loss / running_n:.4f}"})

        train_metrics = evaluate_model(
            model,
            loaders.get("train", loaders["train"]),
            device=device,
            f1_average=f1_average,
            prepare_batch=prepare_batch_eval,
            compute_auc=True,
        )
        append_metrics_csv(metrics_csv.as_posix(), {"epoch": epoch, "split": "train", "loss": running_loss / max(1, running_n), **train_metrics}, header)
        print(f"[train] epoch={epoch}: loss={running_loss / max(1, running_n):.4f}, acc={train_metrics.get('acc', 0.0):.4f}, f1={train_metrics.get('f1', 0.0):.4f}")
        if hooks:
            for h in hooks:
                try:
                    h.on_epoch_end(epoch, {"loss": running_loss / max(1, running_n), **train_metrics})
                except EarlyStoppingException:
                    return tracker

        if "val" in loaders:
            val_metrics = evaluate_model(model, loaders["val"], device=device, f1_average=f1_average, prepare_batch=prepare_batch_eval, compute_auc=True)
            model.eval()
            v_total = 0
            v_loss = 0.0
            with torch.no_grad():
                for batch in loaders["val"]:
                    vx, vy = prepare_batch_eval(batch)
                    if isinstance(vx, dict):
                        vx = {k: v.to(device_t) for k, v in vx.items()}
                    else:
                        vx = vx.to(device_t)
                    vy = vy.to(device_t)
                    vout = model(vx)
                    vlogits = vout["logits"] if isinstance(vout, dict) else vout
                    v_loss += float(supervised_loss(vlogits, vy, label_smoothing=0.0)) * int(vy.numel())
                    v_total += int(vy.numel())
            val_loss = v_loss / max(1, v_total)

            append_metrics_csv(metrics_csv.as_posix(), {"epoch": epoch, "split": "val", "loss": val_loss, **val_metrics}, header)
            print(f"[val] epoch={epoch}: val_loss={val_loss:.4f}, val_acc={val_metrics.get('acc', 0.0):.4f}, val_f1={val_metrics.get('f1', 0.0):.4f}")
            name_l = best_metric_name.lower()
            if name_l.endswith("loss") or "loss" in name_l:
                metric_value = val_loss
            elif name_l.endswith("acc") or "acc" in name_l:
                metric_value = val_metrics.get("acc", 0.0)
            else:
                metric_value = val_metrics.get("f1", 0.0)
            tracker.update(metric_value, model, (out_dir / "best.pt").as_posix(), extra={"epoch": epoch})
            if hooks:
                for h in hooks:
                    try:
                        h.on_validation_end(epoch, {f"val_{k}": v for k, v in val_metrics.items()})
                    except EarlyStoppingException:
                        return tracker

        if "test" in loaders:
            last_epoch = epoch
            test_metrics = evaluate_model(model, loaders["test"], device=device, f1_average=f1_average, prepare_batch=prepare_batch_eval, compute_auc=True, compute_loss=True)
            test_loss = test_metrics.pop("loss", 0.0)
            append_metrics_csv(metrics_csv.as_posix(), {"epoch": last_epoch, "split": "test", "loss": test_loss, **test_metrics}, header)
            if epoch == epochs:
                print(f"[test] epoch={epoch}: test_loss={test_loss:.4f}, test_acc={test_metrics.get('acc', 0.0):.4f}, test_f1={test_metrics.get('f1', 0.0):.4f}")
    
    return tracker


def train_mean_teacher_wdselc(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    device: str,
    optimizer: torch.optim.Optimizer,
    out_dir: Path,
    f1_average: str,
    wd: WaveletDecomposition,
    mt_cfg: Dict,
    wd_selc_cfg: Optional[Dict] = None,
    epochs: Optional[int] = None,
    best_metric_name: str = "val_acc",
    best_maximize: bool = True,
    hooks: Optional[list[Hook]] = None,
    input_size: Optional[tuple] = None,
    prepare_batch_train: Optional[Callable] = None,
    prepare_batch_eval: Optional[Callable] = None,
    prepare_batch: Optional[Callable] = None,  # legacy alias; if provided, used for both
    label_smoothing: float = 0.0,
):
    # Backward compatibility: if explicit prepare fns are not given, use legacy single one for both
    if prepare_batch is not None:
        # Legacy single prepare_batch provided: use it for BOTH train & eval
        prepare_batch_train = prepare_batch
        prepare_batch_eval = prepare_batch
    # Fail fast if still missing
    if prepare_batch_train is None or prepare_batch_eval is None:
        raise TypeError("Must supply prepare_batch_train & prepare_batch_eval (or legacy prepare_batch)")
    """Mean Teacher + optional WD-SELC training loop with CSV logging."""
    from copy import deepcopy

    device_t = torch.device(device)
    
    student = model.to(device_t)
    student.eval()
    with torch.no_grad():
        try:
            dummy_size = input_size if input_size is not None else (1, 1, 224, 224)
            if not isinstance(dummy_size, (list, tuple)):
                dummy_size = (1, 1, 224, 224)
            elif len(dummy_size) == 3:
                dummy_size = (1, *dummy_size)

            use_multi = getattr(student, "use_multi_stream", False)
            if use_multi:
                dummy_input = {
                    "low": torch.randn(*dummy_size, device=device_t),
                    "raw": torch.randn(*dummy_size, device=device_t),
                    "high": torch.randn(*dummy_size, device=device_t),
                }
            else:
                dummy_input = torch.randn(*dummy_size, device=device_t)

            _ = student(dummy_input)
        except Exception as e:
            print(f"[Warning] Dummy forward for lazy init failed: {e}. Proceeding with deepcopy.")
    
    student.train()
    
    student_cpu = student.cpu()
    teacher = deepcopy(student_cpu)
    student = student_cpu.to(device_t)
    teacher = teacher.to(device_t)
    
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    epochs = int(epochs) if epochs is not None else 1
    consistency_warmup_pct = float(mt_cfg.get("consistency_warmup_pct", 0.15))
    consistency_max_weight = float(mt_cfg.get("consistency_max_weight", 1.0))
    m_min = float(mt_cfg.get("ema_momentum_min", 0.99))
    m_max = float(mt_cfg.get("ema_momentum_max", 0.999))
    _wd = wd_selc_cfg or {}
    _wd_core = _wd.get("wd_selc", _wd)
    temperature = float((_wd_core or {}).get("temperature", mt_cfg.get("temperature", mt_cfg.get("wd_selc", {}).get("temperature", 1.0))))
    lambda1 = float((_wd_core or {}).get("lambda1", mt_cfg.get("lambda1", mt_cfg.get("wd_selc", {}).get("lambda1", 1.0))))
    lambda2 = float((_wd_core or {}).get("lambda2", mt_cfg.get("lambda2", mt_cfg.get("wd_selc", {}).get("lambda2", 1.0))))
    teacher_aug_name = str(mt_cfg.get("teacher_augment", "weak")).strip().lower()
    student_aug_name = str(mt_cfg.get("student_augment", "strong")).strip().lower()

    def _resolve_aug(name: str) -> Callable[[Tensor], Tensor]:
        if name in ("", "none", "identity"):
            return lambda t: t
        if name == "weak":
            return build_weak_augment(use_crop=False)  # No crop for consistency
        if name == "strong":
            return build_strong_augment()
        raise ValueError(f"Unsupported augmentation policy '{name}'. Expected one of ['weak','strong','none'].")

    if teacher_aug_name not in ("weak", "none", "identity", ""):
        raise ValueError(
            f"teacher_augment '{teacher_aug_name}' violates Stage3 design (must be 'weak' or 'none')."
        )
    if student_aug_name not in ("strong", "weak", "none", "identity", ""):
        raise ValueError(
            f"student_augment '{student_aug_name}' is invalid. Use 'strong', 'weak', or 'none'."
        )

    weak = _resolve_aug(teacher_aug_name or "weak")
    strong = _resolve_aug(student_aug_name or "strong")

    tracker = BestModelTracker(metric_name=best_metric_name, maximize=best_maximize)
    metrics_csv = out_dir / "metrics.csv"
    header = ["epoch", "split", "loss", "acc", "f1", "roc_auc", "pr_auc", "cons"]

    total_steps = max(1, len(loaders["train"])) * max(1, epochs)
    gstep = 0

    # Backward-compatibility: if legacy prepare_batch provided, override both
    if prepare_batch is not None:
        prepare_batch_train = prepare_batch
        prepare_batch_eval = prepare_batch

    for epoch in range(1, epochs + 1):
        student.train()
        pbar = tqdm(loaders["train"], desc=f"[train-mean-teacher] epoch {epoch}", leave=False)
        running_loss = 0.0
        running_ce = 0.0
        running_cons = 0.0
        running_n = 0
        for batch in pbar:
            x_raw, y_sup = prepare_batch_train(batch)
            x_raw = x_raw.to(device_t)
            y_sup = y_sup.to(device_t)

            x_u = x_raw

            m = cosine_ema_momentum(gstep, total_steps, m_min=m_min, m_max=m_max)
            warmup_steps = max(0, int(total_steps * float(consistency_warmup_pct)))
            w_cons = linear_warmup_lambda(gstep, warmup_steps, lambda_max=consistency_max_weight)

            optimizer.zero_grad(set_to_none=True)
            loss, loss_ce_val, cons_val = train_step_mean_teacher(
                student=student,
                teacher=teacher,
                batch_sup=(x_raw, y_sup),
                device_t=device_t,
                wd=wd,
                weak_aug=weak,
                strong_aug=strong,
                ce_loss=lambda logits, target: supervised_loss(logits, target, label_smoothing=float(label_smoothing)),
                ema_momentum=m,
                consistency_weight=w_cons,
                x_u=x_u,
                lambda1=lambda1,
                lambda2=lambda2,
                temperature=temperature,
                confidence_threshold=float(mt_cfg.get("confidence_threshold", 0.0)),
            )
            loss.backward()
            optimizer.step()
            update_ema_model(teacher, student, m)
            gstep += 1

            n_items = int(y_sup.numel())
            running_n += n_items
            running_loss += float(loss.item()) * n_items
            running_ce += float(loss_ce_val) * n_items
            running_cons += float(cons_val) * n_items
            pbar.set_postfix({"loss": f"{float(loss.item()):.4f}", "ce": f"{float(loss_ce_val):.4f}", "cons": f"{float(cons_val):.4f}"})

        train_metrics = evaluate_model(
            student,
            loaders.get("train", loaders["train"]),
            device=device,
            f1_average=f1_average,
            prepare_batch=prepare_batch_eval,
            compute_auc=True,
        )
        avg_loss = running_loss / max(1, running_n)
        avg_cons = running_cons / max(1, running_n)
        append_metrics_csv(metrics_csv.as_posix(), {"epoch": epoch, "split": "train", "loss": avg_loss, **train_metrics, "cons": avg_cons}, header)
        print(f"[train] epoch={epoch}: loss={avg_loss:.4f}, acc={train_metrics.get('acc', 0.0):.4f}, f1={train_metrics.get('f1', 0.0):.4f}, cons={avg_cons:.4f}")

        if "val" in loaders:
            # Evaluate TEACHER for validation (clean eval pipeline)
            val_metrics = evaluate_model(teacher, loaders["val"], device=device, f1_average=f1_average, prepare_batch=prepare_batch_eval, compute_auc=True)
            # Compute validation loss on TEACHER
            teacher.eval()
            v_total = 0
            v_loss = 0.0
            with torch.no_grad():
                for batch in loaders["val"]:
                    vx, vy = prepare_batch_eval(batch)
                    if isinstance(vx, dict):
                        vx = {k: v.to(device_t) for k, v in vx.items()}
                    else:
                        vx = vx.to(device_t)
                    vy = vy.to(device_t)
                    vout = teacher(vx)
                    vlogits = vout["logits"] if isinstance(vout, dict) else vout
                    # Validation of mean-teacher should not apply label smoothing
                    v_loss += float(supervised_loss(vlogits, vy, label_smoothing=0.0)) * int(vy.numel())
                    v_total += int(vy.numel())
            val_loss = v_loss / max(1, v_total)
            append_metrics_csv(metrics_csv.as_posix(), {"epoch": epoch, "split": "val", "loss": val_loss, **val_metrics, "cons": avg_cons}, header)
            print(f"[train] val@{epoch}: val_loss={val_loss:.4f}, val_acc={val_metrics.get('acc', 0.0):.4f}, val_f1={val_metrics.get('f1', 0.0):.4f}")
            name_l = best_metric_name.lower()
            if name_l.endswith("loss") or "loss" in name_l:
                metric_value = val_loss
            elif name_l.endswith("acc") or "acc" in name_l:
                metric_value = val_metrics.get("acc", 0.0)
            else:
                metric_value = val_metrics.get("f1", 0.0)
            tracker.update(metric_value, teacher, (out_dir / "best.pt").as_posix(), extra={"epoch": epoch})
            if hooks:
                for h in hooks:
                    try:
                        h.on_validation_end(epoch, {f"val_{k}": v for k, v in val_metrics.items()})
                    except EarlyStoppingException:
                        return tracker

    if "test" in loaders:
        last_epoch = epoch
        test_metrics = evaluate_model(teacher, loaders["test"], device=device, f1_average=f1_average, prepare_batch=prepare_batch_eval, compute_auc=True, compute_loss=True)
        test_loss = test_metrics.pop("loss", 0.0)
        append_metrics_csv(metrics_csv.as_posix(), {"epoch": last_epoch, "split": "test", "loss": test_loss, **test_metrics, "cons": avg_cons}, header)
        print(f"[train] test@{last_epoch}: test_loss={test_loss:.4f}, test_acc={test_metrics.get('acc', 0.0):.4f}, test_f1={test_metrics.get('f1', 0.0):.4f}")
    
    return tracker
