class InstrumentCNN(nn.Module):
    """
    Final model: log-mel + delta + delta-delta input (3 x 128 x 130),
    first layer LogFreqPonsConv, three conv blocks with max pooling,
    a fourth block with average pooling and a two-layer classifier.
    """

    IN_CHANNELS = 3

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.block1 = nn.Sequential(
            LogFreqPonsConv(self.IN_CHANNELS, 32),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
        )                                                   # -> [32, 64, 65]
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
        )                                                   # -> [64, 32, 32]
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
        )                                                   # -> [128, 16, 16]
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Dropout2d(0.25),
        )                                                   # -> [256, 2, 2]
        self.classifier = nn.Sequential(
            nn.Flatten(),                                   # 256 * 2 * 2 = 1024
            nn.Linear(1024, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),                    # logits, one per class
        )

    @staticmethod
    def _delta(x: torch.Tensor) -> torch.Tensor:
        """Central difference along time, edges replicated."""
        xp = F.pad(x, (1, 1, 0, 0), mode="replicate")
        return (xp[:, :, :, 2:] - xp[:, :, :, :-2]) * 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 1, 128, 130] log-mel -> [B, num_classes] logits."""
        delta  = self._delta(x)
        delta2 = self._delta(delta)
        x = torch.cat([x, delta, delta2], dim=1)            # [B, 3, 128, 130]
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.classifier(x)
