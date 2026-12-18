import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class NeRFmodel(nn.Module):
    def __init__(self, embed_pos_L, embed_direction_L, include_input_in_pe=True):
        super(NeRFmodel, self).__init__()
        self.embed_pos_L = embed_pos_L
        self.embed_direction_L = embed_direction_L
        self.include_input_in_pe = include_input_in_pe

        #############################
        # network initialization
        #############################
        base_dim = 3 if include_input_in_pe else 0
        pos_enc_dim  = base_dim + 3 * 2 * embed_pos_L        # 63 for L=10 with identity term
        dir_enc_dim  = base_dim + 3 * 2 * embed_direction_L  # 27 for L=4 with identity term

        self.fc1 = nn.Linear(pos_enc_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256 + pos_enc_dim, 256)
        self.fc6 = nn.Linear(256, 256)
        self.fc7 = nn.Linear(256, 256)
        self.fc8 = nn.Linear(256, 256)

        self.sigma = nn.Linear(256, 1)
        self.feature = nn.Linear(256, 256)
        self.dir_embed = nn.Linear(256 + dir_enc_dim, 128)
        self.color = nn.Linear(128, 3)

    def position_encoding(self, x, L):
        #############################
        # Implement position encoding here
        #############################
        y = [x] if self.include_input_in_pe else []
        for i in range(L):
            y.append(torch.sin((2**i)*torch.pi*x))
            y.append(torch.cos((2**i)*torch.pi*x))

        y = torch.cat(y, -1)

        return y

    def forward(self, pos, direction):
        #############################
        # network structure
        #############################
        pos_enc = self.position_encoding(pos, self.embed_pos_L)
        dir_enc = self.position_encoding(direction, self.embed_direction_L)

        x = F.relu(self.fc1(pos_enc))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = torch.cat([pos_enc, x], -1)
        x = F.relu(self.fc5(x))
        x = F.relu(self.fc6(x))
        x = F.relu(self.fc7(x))
        x = F.relu(self.fc8(x))
        sigma = self.sigma(x)
        feature = self.feature(x)
        x = torch.cat([feature, dir_enc], -1)
        x = F.relu(self.dir_embed(x))
        color = torch.sigmoid(self.color(x))
        output = torch.cat([color, sigma], -1)
        return output
