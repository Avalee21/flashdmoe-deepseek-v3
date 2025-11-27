"""
reference_components.py - ACTUAL DeepSeek-V3 from transformers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Activation Functions
# ============================================================================

ACT2FN = {
    "silu": nn.SiLU(),
    "swish": nn.SiLU(),
    "gelu": nn.GELU(),
    "relu": nn.ReLU(),
}

# ============================================================================
# MLP Expert
# ============================================================================

class DeepseekV3MLP(nn.Module):
    """Single MLP expert with gated activation"""
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.moe_intermediate_size if intermediate_size is None else intermediate_size
        )
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# ============================================================================
# Router
# ============================================================================

class DeepseekV3TopkRouter(nn.Module):
    """Top-K router - returns logits only"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_routed_experts = config.n_routed_experts
        
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, config.hidden_size)))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts))
        self.reset_parameters()
    
    def reset_parameters(self):
        import math
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        router_logits = F.linear(
            hidden_states.type(torch.float32), 
            self.weight.type(torch.float32)
        )
        return router_logits


# ============================================================================
# Naive MoE (ORIGINAL VERSION - inherits from ModuleList)
# ============================================================================

class DeepseekV3NaiveMoe(nn.ModuleList):
    """
    ModuleList of experts.
    EXACT copy from transformers - no modifications!
    """
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts  # Note: using n_routed_experts
        for _ in range(self.num_experts):
            self.append(DeepseekV3MLP(config, intermediate_size=config.moe_intermediate_size))
    
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        top_k_index: torch.Tensor, 
        top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch_size * sequence_length, hidden_dim)
            top_k_index: (batch_size * sequence_length, top_k)
            top_k_weights: (batch_size * sequence_length, top_k)
        Returns:
            (batch_size * sequence_length, hidden_dim)
        """
        final_hidden_states = torch.zeros_like(hidden_states)
        
        # Create one-hot mask: [num_experts, top_k, num_tokens]
        expert_mask = torch.nn.functional.one_hot(
            top_k_index, num_classes=self.num_experts
        ).permute(2, 1, 0)
        
        # Find which experts have at least one token assigned
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        
        # Process each expert that has tokens
        for expert_idx in expert_hit:
            # Find which tokens are assigned to this expert
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
            
            # Get the tokens for this expert
            current_state = hidden_states[None, top_x].reshape(-1, hidden_states.shape[-1])
            
            # Process through expert and apply routing weights
            current_hidden_states = (
                self[expert_idx](current_state) * top_k_weights[top_x, idx, None]
            )
            
            # Accumulate results
            final_hidden_states.index_add_(
                0, top_x, current_hidden_states.to(hidden_states.dtype)
            )
        
        return final_hidden_states


# ============================================================================
# MoE Layer
# ============================================================================

class DeepseekV3MoE(nn.Module):
    """
    Complete MoE layer - ORIGINAL VERSION
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Router
        self.gate = DeepseekV3TopkRouter(config)
        
        # Routed experts (sparse)
        self.experts = DeepseekV3NaiveMoe(config)
        
        # Shared expert (dense, always activated)
        self.shared_experts = DeepseekV3MLP(
            config=config, 
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )
        
        # Routing parameters
        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok

    def route_tokens_to_experts(self, router_logits):
        """
        DeepSeek's group-based routing strategy.
        """
        # Apply sigmoid to logits
        router_logits = router_logits.sigmoid()
        
        # Add correction bias for load balancing
        router_logits_for_choice = router_logits + self.gate.e_score_correction_bias
        
        # Reshape to groups: [num_tokens, n_group, experts_per_group]
        experts_per_group = self.n_routed_experts // self.n_group
        group_logits = router_logits_for_choice.view(-1, self.n_group, experts_per_group)
        
        # For each group, get top-2 expert scores and sum them
        group_scores = group_logits.topk(2, dim=-1)[0].sum(dim=-1)  # [num_tokens, n_group]
        
        # Select top groups
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        
        # Create mask for selected groups
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        
        # Expand mask to expert level
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, experts_per_group)
            .reshape(-1, self.n_routed_experts)
        )
        
        # Mask out experts from non-selected groups
        scores_for_choice = router_logits_for_choice.masked_fill(~score_mask.bool(), 0.0)
        
        # Select top-k experts
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        
        # Get weights from original router logits
        topk_weights = router_logits.gather(1, topk_indices)
        
        # Normalize weights if specified
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        
        # Apply routing scaling factor
        topk_weights = topk_weights * self.routed_scaling_factor
        
        return topk_indices, topk_weights

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size]
        Returns:
            output: [batch, seq_len, hidden_size]
        """
        residuals = hidden_states
        orig_shape = hidden_states.shape
        
        # Get router logits
        router_logits = self.gate(hidden_states)
        
        # Route tokens to experts
        topk_indices, topk_weights = self.route_tokens_to_experts(router_logits)
        
        # Flatten for expert processing
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        
        # Process through routed experts
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights)
        
        # Reshape back
        hidden_states = hidden_states.view(*orig_shape)
        
        # Add shared expert output
        hidden_states = hidden_states + self.shared_experts(residuals)
        
        return hidden_states


# ============================================================================
# Config
# ============================================================================

class DeepseekV3Config:
    """Minimal configuration for test generation"""
    def __init__(
        self,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=256,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=8,
        topk_group=4,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        hidden_act="silu",
    ):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.hidden_act = hidden_act


# ============================================================================
# Test
# ============================================================================

if __name__ == "__main__":
    print("Testing DeepSeek-V3 MoE components...")
    
    config = DeepseekV3Config(
        hidden_size=128,
        moe_intermediate_size=256,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=8,
        topk_group=4,
    )
    
    # Test full MoE
    moe = DeepseekV3MoE(config)
    hidden = torch.randn(2, 4, 128)
    
    with torch.no_grad():
        out = moe(hidden)
    
    print(f"✓ Input: {hidden.shape}")
    print(f"✓ Output: {out.shape}")
    print(f"✓ All components working!")