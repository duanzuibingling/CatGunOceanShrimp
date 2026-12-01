import math
import numpy as np
PARAM_NAMES=("w1","b1","w2","b2")
DEFAULT_CFG={'lr_schedule': 'cosine', 'lr_min_ratio': 0.05, 'warmup_epochs': 2, 'stratified': True, 'stratify_by': 'bearing', 'ema_halflife': 4, 'eval_deploy': 'ema', 'deploy': 'ema'}
RAW_CFG={'lr_schedule': 'cosine', 'lr_min_ratio': 0.05, 'warmup_epochs': 2, 'stratified': True, 'stratify_by': 'bearing'}

def _shuffled_batches(model, xn, target, cfg, rng):
    """返回本轮 epoch 的 batch 索引列表。stratified=True 时按轴承等量抽。"""
    batch = model.meta["batch_size"]
    if cfg.get("stratified"):
        groups = cfg["_train_groups"]
        uniq = np.unique(groups)
        per = batch // len(uniq)
        if per < 1:
            raise ValueError("batch too small for stratified sampling")
        n_steps = len(xn) // batch
        need = per * n_steps
        streams = {}
        for g in uniq:
            members = np.where(groups == g)[0]
            seq = []
            while len(seq) < need:
                seq.extend(rng.permutation(members).tolist())
            streams[g] = seq
        return [np.asarray([streams[g][s * per:(s + 1) * per] for g in uniq]).ravel()
                for s in range(n_steps)]
    order = rng.permutation(len(xn))
    return [order[s:s + batch] for s in range(0, len(order), batch)]

def fit_variant(model, x, y, groups, epochs, lr, batch, cfg, record_each_epoch=None):
    """在 model 上继续训练 epochs 个 epoch，返回 (history, ema_params, swa_params)。

    history 每项记录：epoch / step / train_loss / raw 验证 / ema 验证（若启用）。
    record_each_epoch: 可选的额外回调 fn(model, epoch_idx, ema_params) -> dict
    """
    xn = model.normalized(x)
    target = (y - model.meta["target_mean"]) / model.meta["target_scale"]
    batch = int(batch)
    model.meta["batch_size"] = batch
    cfg = dict(cfg)
    if cfg.get("stratified"):
        mode = cfg.get("stratify_by", "bearing")
        if mode == "bearing":
            cfg["_train_groups"] = groups
        elif mode == "rul":
            qs = np.quantile(y, [0.25, 0.5, 0.75])
            cfg["_train_groups"] = np.asarray([str(int(b)) for b in np.digitize(y, qs)])
            cfg["stratified"] = True
        elif mode == "bearing_rul":
            qs = np.quantile(y, [0.5])
            br = np.digitize(y, qs)
            cfg["_train_groups"] = np.asarray([f"{g}_{b}" for g, b in zip(groups, br)])
        else:
            raise ValueError(f"unknown stratify_by {mode}")
    clip = float(cfg.get("clip_norm", 5.0))
    huber = cfg.get("huber_delta")
    ema_decay = cfg.get("ema_decay")
    if cfg.get("ema_halflife"):
        steps_per_epoch = max(1, len(xn) // batch)
        ema_decay = 0.5 ** (1.0 / (float(cfg["ema_halflife"]) * steps_per_epoch))
    cfg["_ema_decay_effective"] = ema_decay
    sched = cfg.get("lr_schedule", "const")
    lr_min_ratio = float(cfg.get("lr_min_ratio", 0.0))
    warmup = int(cfg.get("warmup_epochs", 0) or 0)
    ema = {k: v.copy() for k, v in model.params.items()}
    ema_full = {"first": {k: v.copy() for k, v in model.first.items()},
                "second": {k: v.copy() for k, v in model.second.items()}}
    swa_buf = []
    snapshots = []
    hist = []
    for ep in range(epochs):
        # ---- 轮内 lr 调度（按 epoch 粒度，官方粒度是整轮，这里做轮内衰减）----
        if sched == "cosine":
            mult = lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * ep / max(epochs, 1)))
        elif sched == "linear":
            mult = 1 - (1 - lr_min_ratio) * ep / max(epochs - 1, 1)
        else:
            mult = 1.0
        if warmup and ep < warmup:
            mult *= (ep + 1) / warmup
        model.meta["learning_rate"] = float(lr) * mult
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
        batches = _shuffled_batches(model, xn, target, cfg, rng)
        loss_sum = 0.0
        for indices in batches:
            b, t = xn[indices], target[indices]
            hidden, logits = model.forward(b)
            error = logits[:, 0] - t
            if huber:
                d = float(huber)
                abs_e = np.abs(error)
                quad = np.minimum(abs_e, d)
                loss_sum += float(np.sum(quad ** 2 + 2 * d * np.maximum(abs_e - d, 0)))
                delta = np.where(abs_e <= d, 2 * error, 2 * d * np.sign(error))
            else:
                loss_sum += float(np.sum(error ** 2))
                delta = 2 * error
            delta = (delta / len(indices))[:, None]
            grads = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            hd = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
            grads.update(w1=b.T @ hd, b1=hd.sum(axis=0))
            norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if not math.isfinite(norm):
                raise ValueError("nonfinite gradient")
            model.meta["steps"] += 1
            for name in PARAM_NAMES:
                g = grads[name]
                g *= min(1.0, clip / max(norm, 1e-12))
                model.first[name] = .9 * model.first[name] + .1 * g
                model.second[name] = .999 * model.second[name] + .001 * g ** 2
                m1 = model.first[name] / (1 - .9 ** model.meta["steps"])
                m2 = model.second[name] / (1 - .999 ** model.meta["steps"])
                model.params[name] -= model.meta["learning_rate"] * m1 / (np.sqrt(m2) + 1e-8)
                if ema_decay:
                    ema[name] = ema_decay * ema[name] + (1 - ema_decay) * model.params[name]
                    if cfg.get("ema_full"):
                        ema_full["first"][name] = ema_decay * ema_full["first"][name] + (1 - ema_decay) * model.first[name]
                        ema_full["second"][name] = ema_decay * ema_full["second"][name] + (1 - ema_decay) * model.second[name]
            if not all(np.all(np.isfinite(p)) for p in model.params.values()):
                raise ValueError("nonfinite model state")
        model.meta["epochs"] += 1
        swa_buf.append({k: v.copy() for k, v in model.params.items()})
        rec = {"epoch": model.meta["epochs"], "step": model.meta["steps"],
               "train_loss": loss_sum / len(xn), "lr": model.meta["learning_rate"]}
        dep = None
        if cfg.get("eval_deploy") == "swa":
            k = int(cfg.get("swa_epochs", 3))
            use = swa_buf[-k:]
            dep = {name: np.mean([p[name] for p in use], axis=0) for name in PARAM_NAMES}
        elif cfg.get("eval_deploy") == "ema":
            dep = ema
        if record_each_epoch is not None:
            rec.update(record_each_epoch(model, ep, ema, dep))
        hist.append(rec)
        if cfg.get("snapshots"):
            snapshots.append({"raw": {k: v.copy() for k, v in model.params.items()},
                              "ema": {k: v.copy() for k, v in ema.items()}})
    model.validate()
    swa = None
    if cfg.get("deploy") == "swa":
        k = int(cfg.get("swa_epochs", 3))
        use = swa_buf[-k:]
        swa = {name: np.mean([p[name] for p in use], axis=0) for name in PARAM_NAMES}
    return {"hist": hist, "ema": ema, "swa": swa, "snapshots": snapshots, "ema_full": ema_full}

def build_cfg(deploy="ema", halflife=4):
    """deploy='raw' 时直接部署原始权重（不适合再用 EMA 的短轮配置）；'ema' 时用轮内 EMA。"""
    if deploy == "raw":
        return dict(RAW_CFG)
    return dict(DEFAULT_CFG, ema_halflife=halflife)
