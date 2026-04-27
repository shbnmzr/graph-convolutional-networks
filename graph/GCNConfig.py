from dataclasses import dataclass

@dataclass
class GCNConfig:
    filepath: str
    hidden_dim: int=16
    dropout: float=0.5
    lr: float=0.01
    weight_decay: float=5e-4
    epochs: int=200
