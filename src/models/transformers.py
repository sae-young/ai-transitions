import torch
import torch.nn as nn
import math
from torch_geometric.nn import SAGEConv

from typing import Tuple, Union
from torch import Tensor
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import Adj, OptPairTensor, Size
from torch_geometric.typing import Adj, OptPairTensor, OptTensor, Size


class WeightedSAGEConv(MessagePassing):
    # modified from PyG SAGEConv & GraphConv
    # weighted aggregation graph convolutional layer
    ## for inductive & weighted aggregation
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        aggr: str = "mean",
        bias: bool = True,
        **kwargs,
    ):
        super().__init__(aggr, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)

        self.lin_rel = Linear(in_channels[0], out_channels, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_rel.reset_parameters()

    def forward(self, x: Union[Tensor, OptPairTensor], edge_index: Adj,
                edge_weight: OptTensor = None, size: Size = None) -> Tensor:
        if isinstance(x, Tensor):
            x = (x, x)

        # propagate_type: (x: OptPairTensor, edge_weight: OptTensor)
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight,
                             size=size)
        out = self.lin_rel(out)
        return out

    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j

    # def message_and_aggregate(self, edge_index: Adj, x: OptPairTensor, edge_weight: OptTensor) -> Tensor:
    #     if not torch.jit.is_scripting() and isinstance(edge_index, EdgeIndex):
    #         return edge_index.matmul(
    #             other=x[0],
    #             input_value=edge_weight,
    #             reduce=self.aggr,
    #             transpose=True,
    #         )
    #     return spmm(edge_index, x[0], reduce=self.aggr)

class TransformerGNN(nn.Module):
    """
    Transformer model : implemented based on BERT architecture.
    GNN model
    - SAGEConv (GraphSAGE): Inductive Representation Learning on Large Graphs.
    - WeightedSAGEConv: weighted aggregation graph convolutional layer
    """

    def __init__(self, vocab_size, max_len, hidden=768, n_layers=12, attn_heads=12, dropout=0.1,
                 pooling = 'cls', root_weight = True, root_weight_concated = True, weighted_graph = False):
        """
        :param vocab_size: vocab_size of total words
        :param hidden: model hidden size
        :param n_layers: numbers of Transformer blocks(layers)
        :param attn_heads: number of attention heads
        :param dropout: dropout rate
        :param root_weight: flag to indicate if weighted node is considered to SAGEConv output
        :param root_weight_concated: flag to indicate if root weight is concatenated/added to SAGEConv output
        :param weighted_graph: flag to indicate if edege_weight is used
        """

        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.attn_heads = attn_heads
        self.feed_forward_hidden = hidden * 4
        self.vocab_size = vocab_size
        assert pooling in ['cls', 'mean']
        self.pooling = pooling
        self.root_weight = root_weight
        self.root_weight_concated = root_weight_concated
        self.weighted_graph = weighted_graph
        
        self.token = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.position = PositionalEmbedding(d_model=hidden, max_len=max_len) # time encoder로 대체??? # 
        self.emb_dropout = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(d_model = hidden, nhead = attn_heads, 
                                                   dim_feedforward = hidden * 4, dropout = dropout,
                                                   batch_first=True, activation = 'gelu')
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers = n_layers)

        self.norm = nn.LayerNorm(hidden,elementwise_affine=False)

        self.mode = 'finetune'
        # Mask reconstruction for pretrain
        self.linear_PT = nn.Linear(self.hidden, self.vocab_size)
        self.softmax = nn.LogSoftmax(dim=-1)

         # Next timestep prediction for finetune
        if self.weighted_graph:
            self.GNN = WeightedSAGEConv(hidden, hidden, aggr='mean')
        else:
            self.GNN = SAGEConv(hidden, hidden, aggr='mean', root_weight = False)
        
        self.lin_self_node = nn.Linear(hidden, hidden, bias=False)
        self.relu = nn.ReLU()

        if self.root_weight and self.root_weight_concated:
            self.linear_FT = nn.Linear(self.hidden*2, self.vocab_size)    
        else:
            self.linear_FT = nn.Linear(self.hidden, self.vocab_size)

        self.reset_parameters()

    def reset_parameters(self):
        self.token.reset_parameters()
        for encoder_layer in self.encoder.layers:
            encoder_layer.self_attn._reset_parameters()
            encoder_layer.linear1.reset_parameters()
            encoder_layer.linear2.reset_parameters()
        self.linear_PT.reset_parameters()
        self.linear_FT.reset_parameters()
        self.GNN.reset_parameters()
        self.lin_self_node.reset_parameters()
        
    def pretrain_mode(self):
        self.mode = 'pretrain'

    def finetune_mode(self):
        self.mode = 'finetune'

    def embedding_mode(self):
        self.mode = 'embedding'

    def embedding_transformer_only_mode(self):
        self.mode = 'embedding_transformer_only'

    def forward(self, x, edge_index, edge_weight=None): # x: [batch, seq] / edge_index: [2, E]
        assert self.mode in ['pretrain', 'finetune', 'embedding', 'embedding_transformer_only']
        assert self.pooling in ['cls', 'mean']
        if self.weighted_graph:
            assert edge_weight is not None
        # attention masking for padded token
        mask = (x <= 0) # [batch, seq]

       # sequecen length 기준으로 분리
        seq_lens = (~mask).sum(dim=1) # [batch]
        short_seqs = seq_lens <= 16 # [batch]
        mid_seqs = (seq_lens > 16) & (seq_lens <= 32) # [batch]
        long_seqs = seq_lens > 32 # [batch]

        encoded_outputs = torch.zeros(x.size(0), x.size(1), self.hidden, device=x.device) # [batch, hidden]

        for seq_maxlen, seqs in [(16, short_seqs), (32, mid_seqs), (x.size(1), long_seqs)]:
            if seqs.any():
                x_seq = x[seqs, :seq_maxlen]
                mask_seq = mask[seqs, :seq_maxlen] # [batch, seq_maxlen]

                x_seq = self.token(x_seq) + self.position(x_seq) # [batch, seq, hidden]
                x_seq = self.emb_dropout(x_seq)
                x_seq = self.encoder(x_seq, src_key_padding_mask = mask_seq)
                x_seq = self.norm(x_seq)

                encoded_outputs[seqs, :seq_maxlen] = x_seq

        x = encoded_outputs # [batch, seq, hidden]

        # x = self.token(x) + self.position(x) # [batch, seq, hidden]
        # x = self.emb_dropout(x)
        # x = self.encoder(x, src_key_padding_mask = mask)
        # x = self.norm(x)

        if self.mode == 'pretrain':
            return self.softmax(self.linear_PT(x))
        else:
            if self.pooling == 'mean':
                # padding token 제외하고 평균
                x = x.masked_fill(mask.unsqueeze(-1), 0) # [batch, seq, hidden]
                x = x.sum(dim=1) / (~mask).sum(dim=1).unsqueeze(-1) # [batch, hidden]
            elif self.pooling == 'cls':
                x = x[:, 0, :] # extract [CLS] token [batch, hidden]

            if self.mode == 'embedding_transformer_only':
                return x
            else:
                if self.weighted_graph:
                    x_neighbor = self.GNN(x, edge_index, edge_weight=edge_weight)
                else:
                    x_neighbor = self.GNN(x, edge_index) # [batch, hidden]
                if self.root_weight:
                    if self.root_weight_concated:
                        x = torch.cat([self.lin_self_node(x), x_neighbor], dim=-1)
                    else:
                        x = self.lin_self_node(x) + x_neighbor # [batch, hidden]
                else:
                    x = x_neighbor # [batch, hidden]

                if self.mode == 'embedding':
                    return x 
                elif self.mode == 'finetune':
                    return self.linear_FT(self.relu(x)) # [batch, vocab_size]
                

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

class TransformerOnly(nn.Module):
    def __init__(self, vocab_size, max_len, hidden=768, n_layers=12, attn_heads=12, dropout=0.1,
                 pooling = 'cls'):
        """
        :param vocab_size: vocab_size of total words
        :param hidden: model hidden size
        :param n_layers: numbers of Transformer blocks(layers)
        :param attn_heads: number of attention heads
        :param dropout: dropout rate
        """

        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.attn_heads = attn_heads
        self.feed_forward_hidden = hidden * 4
        self.vocab_size = vocab_size
        assert pooling in ['cls', 'mean']
        self.pooling = pooling

        self.token = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.position = PositionalEmbedding(d_model=hidden, max_len=max_len) # time encoder로 대체??? # 
        self.emb_dropout = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(d_model = hidden, nhead = attn_heads, 
                                                   dim_feedforward = hidden * 4, dropout = dropout,
                                                   batch_first=True, activation = 'gelu')
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers = n_layers)

        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)

        self.mode = 'finetune'
        # Mask reconstruction for pretrain
        self.linear_PT = nn.Linear(self.hidden, self.vocab_size)
        self.softmax = nn.LogSoftmax(dim=-1)

        # Next timestep prediction for finetune
        self.linear_FT = nn.Linear(self.hidden, self.vocab_size)

        self.reset_parameters()

    def reset_parameters(self):
        self.token.reset_parameters()
        for encoder_layer in self.encoder.layers:
            encoder_layer.self_attn._reset_parameters()
            encoder_layer.linear1.reset_parameters()
            encoder_layer.linear2.reset_parameters()
        self.linear_PT.reset_parameters()
        self.linear_FT.reset_parameters()

    def pretrain_mode(self):
        self.mode = 'pretrain'

    def finetune_mode(self):
        self.mode = 'finetune'

    def embedding_mode(self):
        self.mode = 'embedding'

    def forward(self, x): # x: [batch, seq]
        assert self.mode in ['pretrain', 'finetune', 'embedding']
        assert self.pooling in ['cls', 'mean']
        # attention masking for padded token
        mask = (x <= 0) # [batch, seq]

       # sequecen length 기준으로 분리
        seq_lens = (~mask).sum(dim=1) # [batch]
        short_seqs = seq_lens <= 16 # [batch]
        mid_seqs = (seq_lens > 16) & (seq_lens <= 32) # [batch]
        long_seqs = seq_lens > 32 # [batch]

        encoded_outputs = torch.zeros(x.size(0), x.size(1), self.hidden, device=x.device) # [batch, hidden]

        for seq_maxlen, seqs in [(16, short_seqs), (32, mid_seqs), (x.size(1), long_seqs)]:
            if seqs.any():
                x_seq = x[seqs, :seq_maxlen]
                mask_seq = mask[seqs, :seq_maxlen] # [batch, seq_maxlen]

                x_seq = self.token(x_seq) + self.position(x_seq) # [batch, seq, hidden]
                x_seq = self.emb_dropout(x_seq)
                x_seq = self.encoder(x_seq, src_key_padding_mask = mask_seq)
                x_seq = self.norm(x_seq)

                encoded_outputs[seqs, :seq_maxlen] = x_seq

        x = encoded_outputs # [batch, seq, hidden]

        if self.mode == 'pretrain':
            return self.softmax(self.linear_PT(x))
        else:
            if self.pooling == 'mean':
                # padding token 제외하고 평균
                x = x.masked_fill(mask.unsqueeze(-1), 0)
                x = x.sum(dim=1) / (~mask).sum(dim=1).unsqueeze(-1)
            elif self.pooling == 'cls':
                x = x[:, 0, :] # extract [CLS] token

            if self.mode == 'finetune':
                return self.linear_FT(x)
            elif self.mode == 'embedding':
                return x