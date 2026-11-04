import torch
import torch.nn as nn
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(vocab_size,d_model)*0.02)
    def forward(self, token_ids):
        return self.weight[token_ids]
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.eps=eps
        self.gamma=nn.Parameter(torch.ones(d_model))
    def forward(self, x):
        mean_squared=torch.mean(x**2,dim=-1, keepdim=True)
        rms=torch.sqrt(mean_squared+self.eps)
        normalized=x/rms
        return self.gamma * normalized
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, use_rope=True, qk_norm=False,sliding_window=None,n_kv_heads=None):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model=d_model
        self.n_heads=n_heads
        if n_kv_heads is None:
            n_kv_heads=n_heads
        if isinstance(n_kv_heads, bool) or not isinstance(n_kv_heads, int) or n_kv_heads < 1:
            raise ValueError("n_kv_heads must be a positive integer")
        if n_heads % n_kv_heads !=0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.n_kv_heads=n_kv_heads
        self.n_rep=n_heads//n_kv_heads
        self.head_dim=d_model//n_heads
        self.W_q=nn.Linear(d_model,d_model,bias=False)
        self.W_k=nn.Linear(d_model,n_kv_heads*self.head_dim,bias=False)
        self.W_v=nn.Linear(d_model,n_kv_heads*self.head_dim,bias=False)
        self.W_o=nn.Linear(d_model,d_model,bias=False)
        self.rope = RoPE(self.head_dim)
        self.qk_norm=qk_norm
        if qk_norm:
            self.Q_norm=RMSNorm(self.head_dim)
            self.K_norm=RMSNorm(self.head_dim)
        self.use_rope = use_rope
        if sliding_window is not None and (isinstance(sliding_window, bool) or not isinstance(sliding_window, int) or sliding_window < 1):
            raise ValueError("sliding_window must be None or a positive integer")
        self.sliding_window=sliding_window
    def forward(self,x,past_kv=None,use_cache=False):
        B,T,C=x.shape
        if past_kv is not None and not use_cache:
            raise ValueError("past_kv requires use_cache=True")
        Q=self.W_q(x)
        K=self.W_k(x)
        V=self.W_v(x)
        Q=Q.reshape(B, T, self.n_heads, self.head_dim).transpose(1,2)
        K=K.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1,2)
        V=V.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1,2)
        # Recover absolute positions from cache metadata.
        if past_kv is None:
            past_k=None
            past_v=None
            query_start=0
            key_start=0
        else:
            past_k=past_kv["k"]
            past_v=past_kv["v"]
            query_start=past_kv["next_position"]
            key_start=past_kv["start_position"]
            if past_k.shape!=past_v.shape:
                raise ValueError("K/V cache shapes differ")
            if past_k.shape[:2]!=(B,self.n_kv_heads):
                raise ValueError("Incorrect cache batch/head shape")
            if past_k.shape[3]!=self.head_dim:
                raise ValueError("Incorrect cached head dimension")
            if key_start+past_k.shape[2]!=query_start:
                raise ValueError("Inconsistent cache positions")
        if self.qk_norm:
            Q=self.Q_norm(Q)
            K=self.K_norm(K)
        if self.use_rope:
            Q=self.rope(Q,position_offset=query_start)
            K=self.rope(K,position_offset=query_start)
        if past_k is not None:
            K = torch.cat([past_k, K], dim=2)
            V = torch.cat([past_v, V], dim=2)
        key_len = K.shape[2]  
        new_cache=None
        if use_cache:
            next_position=query_start+T
            if self.sliding_window is None:
                cache_k=K
                cache_v=V
            else:
                # After this call, only the most recent W-1
                # positions are required for the next call.
                keep=min(
                    self.sliding_window-1,
                    key_len
                )
                if keep==0:
                    cache_k=K[:,:,:0,:].clone()
                    cache_v=V[:,:,:0,:].clone()
                else:
                    cache_k=K[:,:,-keep:,:].clone()
                    cache_v=V[:,:,-keep:,:].clone()
            new_cache={
                "k":cache_k,
                "v":cache_v,
                "start_position":(
                next_position-cache_k.shape[2]
                ),
                "next_position":next_position,
            }
        K_attn=K.repeat_interleave(self.n_rep, dim=1)
        V_attn=V.repeat_interleave(self.n_rep,dim=1)
        scores=(
            Q@K_attn.transpose(-2,-1)
        )/(self.head_dim**0.5)
        query_positions=(
            torch.arange(T,device=x.device)+query_start
        )
        key_positions=(
            torch.arange(key_len,device=x.device)+key_start
        )
        distance=(query_positions[:,None]-key_positions[None,:])
        blocked = distance < 0
        if self.sliding_window is not None:
            blocked = blocked | (
            distance >= self.sliding_window
        )
        document_ids = getattr(self, "_study_document_ids", None)
        if document_ids is not None:
            if use_cache:
                raise ValueError("Packed document masking is training-only; cached inference uses ordinary path")
            separated = document_ids[:, :, None] != document_ids[:, None, :]
            blocked = (blocked[None, :, :] | separated)[:, None, :, :]
        scores = scores.masked_fill(
            blocked,
            float("-inf")
        )
        attention_weights = torch.softmax(scores, dim=-1)
        attention_output = attention_weights @ V_attn

        attention_output = attention_output.transpose(
            1, 2
        ).reshape(B, T, C)

        output = self.W_o(attention_output)

        if use_cache:
            return output, new_cache

        return output

class RoPE(nn.Module):
    def __init__(self, head_dim, base=10000):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim=head_dim
        indices=torch.arange(0,head_dim, 2).float()
        inv_freq=1.0/(base ** (indices/head_dim))
        self.register_buffer("inv_freq", inv_freq)
    def forward(self, x, position_offset=0):
        B, H, T, D=x.shape
        positions=torch.arange(T, device=x.device)+position_offset
        angles = positions.reshape(T, 1) * (self.inv_freq * self.log_scale.exp() if hasattr(self, "log_scale") else self.inv_freq).reshape(1, D // 2)
        cos=torch.cos(angles)
        sin=torch.sin(angles)
        x_pairs=x.reshape(B,H,T,D//2,2)
        x1=x_pairs[...,0]
        x2=x_pairs[...,1]
        y1=x1*cos-x2*sin
        y2=x1*sin+x2*cos
        rotated=torch.stack([y1,y2],dim=-1)
        return rotated.reshape(B,H,T,D)
class SwiGLUFeedForward(nn.Module):
    def __init__(self,d_model,d_ff,bias=False):
        super().__init__()
        d_hidden=(2*d_ff)//3
        self.gate_proj=nn.Linear(d_model,d_hidden,bias=bias)
        self.up_proj=nn.Linear(d_model,d_hidden,bias=bias)
        self.down_proj=nn.Linear(d_hidden,d_model,bias=bias)
    def forward(self,x):
        gate=nn.functional.silu(self.gate_proj(x))
        up=self.up_proj(x)
        hidden=gate*up
        return self.down_proj(hidden)
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, activation="relu", bias=True):
        super().__init__()
        if activation not in ("relu", "gelu", "silu"):
            raise ValueError("activation must be relu, gelu, or silu")
        self.activation = activation
        self.fc1=nn.Linear(d_model,d_ff,bias=bias)
        self.fc2=nn.Linear(d_ff,d_model,bias=bias)
    def forward(self,x):
        x=self.fc1(x)
        if self.activation == "relu":
            x=torch.relu(x)
        elif self.activation == "gelu":
            x=torch.nn.functional.gelu(x)
        else:
            x=torch.nn.functional.silu(x)
        x=self.fc2(x)
        return x
class TransformerBlock(nn.Module):
    def __init__(self,d_model, n_heads,d_ff, use_rope=True, activation="relu", ffn_bias=None, qk_norm=False,use_ffn_norm=True,sliding_window=None,n_kv_heads=None):
        super().__init__()
        self.norm1=RMSNorm(d_model)
        self.attention=CausalSelfAttention(d_model,n_heads,use_rope,qk_norm=qk_norm,sliding_window=sliding_window,n_kv_heads=n_kv_heads)
        self.use_ffn_norm=use_ffn_norm
        if use_ffn_norm:
            self.norm2=RMSNorm(d_model)
        if activation == "swiglu":
            self.ffn=SwiGLUFeedForward(d_model,d_ff,bias=False if ffn_bias is None else ffn_bias)
        else:
            self.ffn=FeedForward(d_model,d_ff,activation,bias=True if ffn_bias is None else ffn_bias)
    def forward(self,x,past_kv=None,use_cache=False):
        if use_cache:
            attention_output, new_cache=self.attention(
                self.norm1(x), past_kv=past_kv, use_cache=True
                )
        else:
            attention_output=self.attention(self.norm1(x))
            new_cache=None
        x=x+attention_output
        x=x+self.ffn(self.norm2(x) if self.use_ffn_norm else x)
        if use_cache:
            return x,new_cache
        return x
class GPT(nn.Module):
    def __init__(self,vocab_size,d_model,n_heads,d_ff,n_layers,use_rope=True,activation="relu",ffn_bias=None,tied_embedding=False,qk_norm=False,use_ffn_norm=True,sliding_window=None,n_kv_heads=None,mtp_block_num=0,mtp_weight=0.3,use_checkpoint=False,attention_bias=False,head_bias=False,learnable_rope=False,norm_type="rms",norm_bias=False,rope_shared_log=False):
        super().__init__()
        self.embedding=TokenEmbedding(vocab_size,d_model)
        self.blocks=nn.ModuleList([TransformerBlock(d_model,n_heads,d_ff,use_rope,activation,ffn_bias,qk_norm=qk_norm,use_ffn_norm=use_ffn_norm,sliding_window=sliding_window,n_kv_heads=n_kv_heads) for _ in range(n_layers)])
        self.final_norm=RMSNorm(d_model)
        self.lm_head=nn.Linear(d_model,vocab_size,bias=False)
        if tied_embedding:
            self.lm_head.weight=self.embedding.weight
        self.mtp_block_num=mtp_block_num
        self.mtp_weight=mtp_weight
        self.use_checkpoint=use_checkpoint
        if type(mtp_block_num) is not int or mtp_block_num<0:
            raise ValueError("mtp_block_num must be a nonnegative integer!")
        if mtp_weight < 0:
            raise ValueError("mtp_weight must be nonnegative")
        # Each MTP depth has its own trainable parameters.
        self.mtp_hidden_norms = nn.ModuleList()
        self.mtp_token_norms = nn.ModuleList()

        self.mtp_hidden_proj = nn.ModuleList()
        self.mtp_token_proj = nn.ModuleList()

        self.mtp_blocks = nn.ModuleList()
        self.mtp_output_norms = nn.ModuleList()
        for _ in range(mtp_block_num):
            self.mtp_hidden_norms.append(RMSNorm(d_model))
            self.mtp_token_norms.append(RMSNorm(d_model))
            self.mtp_hidden_proj.append(
                nn.Linear(d_model,d_model,bias=False)
            )
            self.mtp_token_proj.append(
                nn.Linear(d_model,d_model,bias=False)
            )
            self.mtp_blocks.append(
                TransformerBlock(
                    d_model=d_model,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        use_rope=use_rope,
                        activation=activation,
                        ffn_bias=ffn_bias,
                        qk_norm=qk_norm,
                        use_ffn_norm=use_ffn_norm,
                        sliding_window=sliding_window,
                        n_kv_heads=n_kv_heads,
                    )
            )
            self.mtp_output_norms.append(RMSNorm(d_model))

        # Apply optional component variants after constructing the legacy layout.
        # Defaults leave parameter names, RNG consumption and behavior unchanged.
        if norm_type not in ("rms", "layer"):
            raise ValueError("norm_type must be rms or layer")
        def configure(parent):
            for name, child in list(parent.named_children()):
                if isinstance(child, RMSNorm) and norm_type == "layer":
                    setattr(parent, name, nn.LayerNorm(child.gamma.numel(), eps=child.eps,
                                                     elementwise_affine=True, bias=norm_bias))
                else:
                    configure(child)
            if isinstance(parent, CausalSelfAttention) and attention_bias:
                for name in ("W_q", "W_k", "W_v", "W_o"):
                    linear = getattr(parent, name)
                    linear.bias = nn.Parameter(torch.zeros(linear.out_features))
            if isinstance(parent, RoPE) and learnable_rope:
                frequency = parent.inv_freq.clone()
                del parent.inv_freq
                parent.register_parameter("inv_freq", nn.Parameter(frequency))
        configure(self)
        if rope_shared_log:
            if learnable_rope:
                raise ValueError("shared log RoPE and direct frequency learning are mutually exclusive")
            shared = None
            for module in self.modules():
                if isinstance(module, RoPE):
                    if shared is None:
                        shared = nn.Parameter(torch.zeros_like(module.inv_freq))
                    module.register_parameter("log_scale", shared)
        if head_bias:
            self.lm_head.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self,token_ids,past_key_values=None,use_cache=False,return_mtp=False,full_tokens=None):
        x=self.embedding(token_ids)
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key)values requires use_cache=True")
        if past_key_values is None:
            past_key_values=[None]*len(self.blocks)
        if len(past_key_values) != len(self.blocks):
            raise ValueError("Incorrect number of layer caches")
        new_key_values=[]
        for block,layer_cache in zip(self.blocks, past_key_values):
           if use_cache:
            x, new_cache=block(
                x,
                past_kv=layer_cache,
                use_cache=True
            )
            new_key_values.append(new_cache)
           else:
               x=block(x)
        x=self.final_norm(x)
        main_logits=self.lm_head(x)
        if not return_mtp:
            if use_cache:
                return main_logits,new_key_values
            return main_logits
        if use_cache:
            raise NotImplementedError(
                "Chunked cached MTP forward is not implemented."
            )
        if self.mtp_block_num == 0:
            return main_logits, []
        if full_tokens is None:
            raise ValueError(
                "full_tokens must contain the input sequence "
                "and its next-token target"
            )
        B,T=token_ids.shape
        if full_tokens.shape != (B,T+1):
            raise ValueError(
                "full_tokens must have shape (B, T+1)"
            )
        if not torch.equal(full_tokens[:, :-1], token_ids):
            raise ValueError(
                "full_tokens[:,:-1] must match toekn_ids"
            )
        if T <= self.mtp_block_num:
            raise ValueError(
                "Not enough positions for MTP depth"
            )
        mtp_logits=[]
        h=x
        for i in range(self.mtp_block_num):
            depth=i+1
            h=h[:,:-1,:]
            next_ids=full_tokens[:,depth:-1]
            token_embedding = self.embedding(next_ids)
            assert h.shape==token_embedding.shape
            fused=(self.mtp_hidden_proj[i](
                self.mtp_hidden_norms[i](h)
            )
            +
            self.mtp_token_proj[i](
                self.mtp_token_norms[i](token_embedding)
            )
        )
            block=self.mtp_blocks[i]
            if self.use_checkpoint and self.training:
                from torch.utils.checkpoint import checkpoint
                h=checkpoint(
                    block,
                    fused,
                    use_reentrant=False,
                )
            else:
                h=block(fused)
            depth_logits=self.lm_head(self.mtp_output_norms[i](h))
            mtp_logits.append(depth_logits)
        return main_logits, mtp_logits

        



