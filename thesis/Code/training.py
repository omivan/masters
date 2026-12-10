EPOCHS     = 100
BATCH_SIZE = 32
LR         = 1e-3


def run_epoch(model, loader, criterion, optimizer, device):
    """One pass over the training set with synthetic mixtures (polymix)."""
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x, y = polymix(x, y)                     # half of the batch gets a second source
        loss = criterion(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def train_model(train_x, train_y, seed, device):
    """Train one model on all 6705 IRMAS clips; returns the trained model."""
    set_seed(seed)
    loader = GPULoader(train_x, train_y, batch_size=BATCH_SIZE, shuffle=True)
    model     = InstrumentCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()           # independent sigmoid per class
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5)

    for epoch in range(1, EPOCHS + 1):
        loss = run_epoch(model, loader, criterion, optimizer, device)
        scheduler.step()
        print(f"seed {seed}  epoch {epoch:3d}  loss {loss:.4f}  "
              f"lr {optimizer.param_groups[0]['lr']:.1e}")

    torch.save({"model_cls": "InstrumentCNN", "seed": seed,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
               CKPT_DIR / f"model_seed{seed}.pt")
    return model


if __name__ == "__main__":
    device = get_device()
    paths, labels = scan_training_dir(TRAIN_ROOT)
    train_x = preload_mels(paths, device)        # [6705, 1, 128, 130] on the GPU
    train_y = torch.from_numpy(np.stack(labels)).float().to(device)
    for seed in range(5):                        # five independent runs
        train_model(train_x, train_y, seed, device)
