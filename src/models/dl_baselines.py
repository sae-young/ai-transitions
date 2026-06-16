import torch
import torch.nn as nn
import math
from torch_geometric.nn import SAGEConv

class LSTMonly(nn.Module):
    """LSTM encoder for topic sequences (no graph)."""

    def __init__(self, vocab_size, max_len, hidden=768, n_layers=2, dropout=0.1, pooling='cls'):
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.vocab_size = vocab_size
        self.pooling = pooling

        self.token = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=hidden, hidden_size=hidden // 2,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=True
        )
        self.norm = nn.LayerNorm(hidden)
        self.linear_FT = nn.Linear(hidden, vocab_size)
        self.mode = 'finetune'
        self.reset_parameters()

    def reset_parameters(self):
        self.token.reset_parameters()
        self.linear_FT.reset_parameters()
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def finetune_mode(self):
        self.mode = 'finetune'

    def embedding_mode(self):
        self.mode = 'embedding'

    def forward(self, x):  # x: [batch, seq]
        mask = (x <= 0)
        lengths = (~mask).sum(dim=1).clamp(min=1)

        x = self.token(x)  # [batch, seq, hidden]
        # pack padded sequences for efficiency
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        output, (h_n, _) = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=x.size(1))
        output = self.norm(output)

        if self.pooling == 'cls':
            # Use first token representation (analogous to [CLS])
            pooled = output[:, 0, :]
        else:
            output = output.masked_fill(mask.unsqueeze(-1), 0)
            pooled = output.sum(dim=1) / lengths.unsqueeze(-1).float()

        if self.mode == 'embedding':
            return pooled
        return self.linear_FT(pooled)


class LSTMGNN(nn.Module):
    """LSTM encoder + GraphSAGE for co-authorship network."""

    def __init__(self, vocab_size, max_len, hidden=768, n_layers=2, dropout=0.1,
                 pooling='cls', root_weight=True, root_weight_concated=True):
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.vocab_size = vocab_size
        self.pooling = pooling
        self.root_weight = root_weight
        self.root_weight_concated = root_weight_concated

        self.token = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=hidden, hidden_size=hidden // 2,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=True
        )
        self.norm = nn.LayerNorm(hidden)

        self.GNN = SAGEConv(hidden, hidden, aggr='mean', root_weight=False)
        self.lin_self_node = nn.Linear(hidden, hidden, bias=False)
        self.relu = nn.ReLU()

        if root_weight and root_weight_concated:
            self.linear_FT = nn.Linear(hidden * 2, vocab_size)
        else:
            self.linear_FT = nn.Linear(hidden, vocab_size)

        self.mode = 'finetune'
        self.reset_parameters()

    def reset_parameters(self):
        self.token.reset_parameters()
        self.linear_FT.reset_parameters()
        self.GNN.reset_parameters()
        self.lin_self_node.reset_parameters()
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def finetune_mode(self):
        self.mode = 'finetune'

    def forward(self, x, edge_index, edge_weight=None):
        mask = (x <= 0)
        lengths = (~mask).sum(dim=1).clamp(min=1)

        x = self.token(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        output, (h_n, _) = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=x.size(1))
        output = self.norm(output)

        if self.pooling == 'cls':
            x = output[:, 0, :]
        else:
            output = output.masked_fill(mask.unsqueeze(-1), 0)
            x = output.sum(dim=1) / lengths.unsqueeze(-1).float()

        # GNN aggregation
        x_neighbor = self.GNN(x, edge_index)
        if self.root_weight:
            if self.root_weight_concated:
                x = torch.cat([self.lin_self_node(x), x_neighbor], dim=-1)
            else:
                x = self.lin_self_node(x) + x_neighbor
        else:
            x = x_neighbor

        return self.linear_FT(self.relu(x))


class GNNonly(nn.Module):
    def __init__(self, vocab_size, max_len, hidden=768, n_layers=2, dropout=0.1,
                 root_weight=True, root_weight_concated=True):
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers  # number of GNN layers
        self.vocab_size = vocab_size
        self.pooling = 'cls'  # dummy for compatibility
        self.root_weight = root_weight
        self.root_weight_concated = root_weight_concated

        # Project topic frequency vector to hidden dim
        # vocab_size includes PAD(0) and CLS tokens, actual topics = vocab_size - 2
        self.input_proj = nn.Linear(vocab_size, hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.input_dropout = nn.Dropout(dropout)

        # GNN layers
        self.gnn_layers = nn.ModuleList()
        self.gnn_norms = nn.ModuleList()
        for _ in range(n_layers):
            self.gnn_layers.append(SAGEConv(hidden, hidden, aggr='mean', root_weight=True))
            self.gnn_norms.append(nn.LayerNorm(hidden))

        self.relu = nn.ReLU()
        self.linear_FT = nn.Linear(hidden, vocab_size)

        self.mode = 'finetune'
        self.reset_parameters()

    def reset_parameters(self):
        self.input_proj.reset_parameters()
        self.linear_FT.reset_parameters()
        for gnn in self.gnn_layers:
            gnn.reset_parameters()

    def finetune_mode(self):
        self.mode = 'finetune'

    def embedding_mode(self):
        self.mode = 'embedding'

    def _seq_to_freq(self, x):
        """Convert topic sequence [batch, seq] to frequency vector [batch, vocab_size]."""
        batch_size = x.size(0)
        freq = torch.zeros(batch_size, self.vocab_size, device=x.device)
        # Exclude PAD (0) and CLS tokens
        valid = (x > 0) & (x < self.vocab_size - 1)
        for i in range(batch_size):
            topics = x[i][valid[i]]
            if len(topics) > 0:
                freq[i].scatter_add_(0, topics.long(), torch.ones_like(topics, dtype=torch.float32))
                freq[i] = freq[i] / freq[i].sum()  # normalize
        return freq

    def forward(self, x, edge_index, edge_weight=None):
        # Convert sequences to frequency vectors
        freq = self._seq_to_freq(x)

        # Project to hidden dim
        x = self.input_proj(freq)
        x = self.input_norm(x)
        x = self.input_dropout(x)
        x = self.relu(x)

        # GNN layers
        for gnn, norm in zip(self.gnn_layers, self.gnn_norms):
            x_res = x
            x = gnn(x, edge_index)
            x = norm(x)
            x = self.relu(x) + x_res  # residual connection

        if self.mode == 'embedding':
            return x
        return self.linear_FT(x)
