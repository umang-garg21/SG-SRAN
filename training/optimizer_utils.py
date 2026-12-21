import torch


def _param_groups(model, cfg):
    """One group by default. With cfg.router_lr_mult != 1, OCRP router weights (names containing
    'ocrp.router') get their own group at lr * router_lr_mult; everything else keeps cfg.lr."""
    mult = float(getattr(cfg, "router_lr_mult", 1.0) or 1.0)
    if mult == 1.0:
        return model.parameters()
    router, rest = [], []
    for name, p in model.named_parameters():
        (router if "ocrp.router" in name else rest).append(p)
    if not router:
        raise ValueError("router_lr_mult set but no parameters named '*ocrp.router*' were found")
    print(f"router_lr_mult={mult}: {sum(p.numel() for p in router):,} router params at lr*{mult}")
    return [{"params": rest}, {"params": router, "lr": float(cfg["lr"]) * mult}]


def build_optimizer(model, cfg):
    opt_cfg = cfg["optimizer"]
    params = _param_groups(model, cfg)
    if opt_cfg["type"].lower() == "adamw":
        return torch.optim.AdamW(
            params,
            lr=cfg["lr"],
            weight_decay=getattr(opt_cfg, "weight_decay", 0),
        )
    elif opt_cfg["type"].lower() == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"])
    else:
        raise ValueError(f"Unknown optimizer: {opt_cfg['type']}")
