import torch
import torch.nn as nn
import numpy as np

class Attention(nn.Module):
    def __init__(self, dim=512,head=8,dropout=0.,bias=False):
        """Initialize the Attention module.
        
        Args:
            dim (int, optional): The dimension of the embeddings. Defaults to 512.
            head (int, optional): The number of attention heads. Defaults to 8.
            dropout (float, optional): Dropout probability. Defaults to 0..
            bias (bool, optional): Whether to include bias terms. Defaults to False.
        """
        super(Attention, self).__init__()
       
        self.head=head
        self.head_dim=dim//head
        assert dim%head==0

        self.W_q = nn.Linear(dim, dim,bias=bias)
        self.W_k = nn.Linear(dim, dim,bias=bias)
        self.W_v = nn.Linear(dim, dim,bias=bias)
        self.dro=nn.Dropout(dropout)

        self.W_o = nn.Linear(dim, dim)
    def forward(self,x):
        """Forward pass of the Attention module.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, embedding_dim)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, seq_len, embedding_dim)
        """
        b,l,n=x.shape
        Q = self.W_q(x).view(b, l, self.head, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(b, l, self.head, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(b, l, self.head, self.head_dim).transpose(1, 2)    
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights=torch.sigmoid(attn_scores)
        attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.transpose(1, 2).contiguous().view(b, l, n)

        return self.W_o(self.dro(attn_output))


class MLP(nn.Module):
    def __init__(self, dim=512,expansion_factor=2,dropout=0.):
        """Initialize the Multi-Layer Perceptron module.
        
        Args:
            dim (int, optional): The dimension of the embeddings. Defaults to 512.
            expansion_factor (int, optional): The factor by which to expand the embedding dimension in the hidden layer. Defaults to 2.
            dropout (float, optional): Dropout probability. Defaults to 0..
        """
        super().__init__()

        self.net=nn.Sequential(
            nn.Linear(dim,dim*expansion_factor),
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(dim*expansion_factor,dim),
            nn.Dropout(dropout),
            nn.GELU(),
        )
    
    def forward(self,x):
        """Forward pass of the MLP module.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Output tensor
        """
        return self.net(x)

class transformer_bolck(nn.Module):
    def __init__(self, dim=512,head=8,dropout=0.,expansion_factor=2):
        """Initialize a Transformer block.
        
        Args:
            dim (int, optional): The dimension of the embeddings. Defaults to 512.
            head (int, optional): The number of attention heads. Defaults to 8.
            dropout (float, optional): Dropout probability. Defaults to 0..
            expansion_factor (int, optional): The expansion factor for the MLP layer. Defaults to 2.
        """
        super().__init__()

        self.Attn=Attention(dim,head,dropout)
        self.layer_norm1=nn.LayerNorm(dim)
        self.mlp=MLP(dim,expansion_factor,dropout)
        self.layer_norm2=nn.LayerNorm(dim)

    def forward(self,x):
        """Forward pass of the Transformer block.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Output tensor
        """
        x1=self.layer_norm1(self.Attn(x))+x
        x2=self.layer_norm2(self.mlp(x1))+x1
        return x2
    
    
class transfomer(nn.Module):
    def __init__(self, in_channels=264,dim=512,head=8,dropout=0.,expansion_factor=2,depth=2):
        """Initialize the Transformer model.
        
        Args:
            input_channels (int, optional): The number of input channels. Defaults to 264.
            embedding_dim (int, optional): The dimension of the embeddings. Defaults to 512.
            num_heads (int, optional): The number of attention heads. Defaults to 8.
            dropout (float, optional): Dropout probability. Defaults to 0..
            expansion_factor (int, optional): The expansion factor for the MLP layers. Defaults to 2.
            depth (int, optional): The number of Transformer blocks. Defaults to 2.
        """
        super().__init__()

        self.conv_encoder=nn.Conv1d(in_channels,dim,1,padding=0,dilation=1,bias=False)
        self.tarnsformer_bolck=nn.ModuleList([transformer_bolck(dim,head,dropout,expansion_factor)for _ in range(depth)])
        self.pool=nn.AdaptiveAvgPool1d(1)
        self.liner=nn.Linear(dim,2)

    def forward(self,x):
        """Forward pass of the Transformer model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_channels)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 2)
        """
        b,l,n=x.shape

        x=self.conv_encoder(x.permute(0,2,1)).permute(0,2,1)

        for layer in self.tarnsformer_bolck:
            x=layer(x)

        x=self.pool(x.permute(0,2,1)).squeeze(-1)
        x=self.liner(x)
        return x

class PipelineTransformer(transfomer):
    def __init__(self,in_channels=264,dim=512,head=8,dropout=0.,expansion_factor=2,depth=2):
        """Initialize the PipelineTransformer model.
        
        Args:
            in_channels (int, optional): The number of input channels. Defaults to 264.
            dim (int, optional): The dimension of the embeddings. Defaults to 512.
            head (int, optional): The number of attention heads. Defaults to 8.
            dropout (float, optional): Dropout probability. Defaults to 0..
            expansion_factor (int, optional): The expansion factor for the MLP layers. Defaults to 2.
            depth (int, optional): The number of Transformer blocks. Defaults to 2.
        """
        super().__init__(in_channels,dim,head,dropout,expansion_factor,depth)

        
        device_list=["cuda:0","cuda:1"]
        repeat_times = len(self.tarnsformer_bolck) // len(device_list)
        remainder = len(self.tarnsformer_bolck) % len(device_list)

        # 生成扩展后的列表
        self.a_expanded = np.repeat(device_list, repeat_times).tolist() + device_list[:remainder]
        self.pipeline_device()

    
    def pipeline_device(self):
        """Assign model modules to different devices for parallel processing."""
        self.conv_encoder=self.conv_encoder.to(self.a_expanded[0])
        for device_idx, layer in zip(self.a_expanded, range(len(self.tarnsformer_bolck))):
            self.tarnsformer_bolck[layer] = self.tarnsformer_bolck[layer].to(device_idx)


        self.liner=self.liner.to(self.a_expanded[-1])
    def forward(self,x):
        """Forward pass of the PipelineTransformer model with device pipelining.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_channels)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 2)
        """
        b,l,n=x.shape

        x=self.conv_encoder(x.permute(0,2,1)).permute(0,2,1).contiguous()

        for layer in self.tarnsformer_bolck:
            with torch.cuda.device(next(layer.parameters()).device):
                device = next(layer.parameters()).device
                x = x.to(device).contiguous() 
                x = layer(x)

        x=self.pool(x.permute(0,2,1)).squeeze(-1)
        x=self.liner(x)
        return x.to(self.a_expanded[0])


