import torch
import torch.nn as nn
import torch.nn.functional as F


class SeqGRUPointAE(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, latent_dim=64, num_layers=1):
        super().__init__()
        self.enc = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.dec_in = nn.Linear(latent_dim, hidden_dim)
        self.dec = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, lengths):
        packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, s = self.enc(packed)
        z = self.to_latent(s[-1])
        return z

    def forward(self, x, lengths):
        z = self.encode(x, lengths)
        h0 = self.dec_in(z).unsqueeze(0).repeat(self.dec.num_layers, 1, 1)
        y, _ = self.dec(x, h0)
        o = self.out(y)
        return o, z


class SeqLSTMPointAE(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, latent_dim=64, num_layers=1):
        super().__init__()
        self.enc = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.dec_in = nn.Linear(latent_dim, hidden_dim)
        self.dec = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, lengths):
        packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (s, _) = self.enc(packed)
        z = self.to_latent(s[-1])
        return z

    def forward(self, x, lengths):
        z = self.encode(x, lengths)
        h0 = self.dec_in(z).unsqueeze(0).repeat(self.dec.num_layers, 1, 1)
        c0 = torch.zeros_like(h0)
        y, _ = self.dec(x, (h0, c0))
        o = self.out(y)
        return o, z


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        L = x.size(1)
        x = x + self.pe[:L].unsqueeze(0)
        return x


class TransformerPointAE(nn.Module):
    def __init__(self, input_dim=2, d_model=64, nhead=4, num_layers=2, latent_dim=64):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.to_latent = nn.Linear(d_model, latent_dim)
        self.mem_proj = nn.Linear(latent_dim, d_model)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, input_dim)

    def encode(self, x, lengths):
        h = self.in_proj(x)
        h = self.pos_enc(h)
        mask = torch.arange(h.size(1), device=h.device)[None, :] >= lengths[:, None]
        e = self.encoder(h, src_key_padding_mask=mask)
        z = e.masked_fill(mask.unsqueeze(-1), 0.0).sum(dim=1) / torch.clamp((~mask).sum(dim=1).float().unsqueeze(-1), min=1.0)
        z = self.to_latent(z)
        return z

    def forward(self, x, lengths):
        z = self.encode(x, lengths)
        mem = self.mem_proj(z).unsqueeze(1)
        tgt = self.in_proj(x)
        tgt = self.pos_enc(tgt)
        mask = torch.arange(tgt.size(1), device=tgt.device)[None, :] >= lengths[:, None]
        d = self.decoder(tgt, mem, tgt_key_padding_mask=mask)
        o = self.out(d)
        return o, z

