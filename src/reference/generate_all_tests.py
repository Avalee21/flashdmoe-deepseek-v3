
import torch
import os
import json
from datetime import datetime
from reference_components import DeepseekV3Config, DeepseekV3MoE, DeepseekV3MLP, DeepseekV3TopkRouter

# Seeds for reproducibility
WEIGHT_SEED = 42
INPUT_SEED = 123

# Helper functions
def save_array(filename, arr, shape_str):
    """Save float array to text file"""
    with open(filename, 'w') as f:
        f.write(f"{shape_str}\n")
        for val in arr.flatten():
            f.write(f"{val:.8f}\n")

def save_int_array(filename, arr, shape_str):
    """Save integer array to text file"""
    with open(filename, 'w') as f:
        f.write(f"{shape_str}\n")
        for val in arr.flatten():
            f.write(f"{val}\n")

def save_moe_with_intermediates(test_dir, config, batch_size, seq_len, test_name=""):
    """
    Generate MoE test WITH intermediate outputs for debugging
    This is the core function used by all MoE test cases
    """
    os.makedirs(test_dir, exist_ok=True)
    
    num_tokens = batch_size * seq_len
    
    if test_name:
        print(f"\n  Test: {test_name}")
    print(f"  Tokens: {num_tokens}")
    print(f"  Experts: {config.n_routed_experts}")
    print(f"  Top-K: {config.num_experts_per_tok}")
    
    # Create model
    torch.manual_seed(WEIGHT_SEED)
    moe = DeepseekV3MoE(config)
    moe = moe.float()
    
    # Generate input
    torch.manual_seed(INPUT_SEED)
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    hidden_flat = hidden_states.reshape(num_tokens, config.hidden_size)
    
    # ========================================================================
    # STEP 1: Save Input
    # ========================================================================
    save_array(f'{test_dir}/input.txt', hidden_flat.numpy(), 
               f"{num_tokens} {config.hidden_size}")
    
    with torch.no_grad():
        # ====================================================================
        # STEP 2: Router Logits
        # ====================================================================
        router_logits = moe.gate(hidden_states)
        save_array(f'{test_dir}/router_logits.txt', router_logits.numpy(),
                   f"{num_tokens} {config.n_routed_experts}")
        
        # ====================================================================
        # STEP 3: Routing (Top-K Selection)
        # ====================================================================
        topk_indices, topk_weights = moe.route_tokens_to_experts(router_logits)
        save_int_array(f'{test_dir}/topk_indices.txt', topk_indices.numpy(),
                       f"{num_tokens} {config.num_experts_per_tok}")
        save_array(f'{test_dir}/topk_weights.txt', topk_weights.numpy(),
                   f"{num_tokens} {config.num_experts_per_tok}")
        
        # ====================================================================
        # STEP 4: Process Through Routed Experts (with intermediate outputs)
        # ====================================================================
        expert_mask = torch.nn.functional.one_hot(
            topk_indices, num_classes=config.n_routed_experts
        ).permute(2, 1, 0)
        
        routed_output = torch.zeros_like(hidden_flat)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        
        # Save detailed outputs for first few experts on each "GPU"
        experts_to_save = [0, 1, 32, 33] if config.n_routed_experts == 64 else [0, 1]
        
        for expert_idx_tensor in expert_hit:
            expert_idx = expert_idx_tensor.item()
            
            # Find which tokens go to this expert
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
            
            # Get tokens for this expert
            expert_input = hidden_flat[top_x]
            
            # Process through expert
            expert_output = moe.experts[expert_idx](expert_input)
            
            # Apply routing weights
            weighted_output = expert_output * topk_weights[top_x, idx, None]
            
            # Save detailed outputs for specific experts
            if expert_idx in experts_to_save:
                save_int_array(f'{test_dir}/expert_{expert_idx}_token_indices.txt',
                              top_x.numpy(), f"{len(top_x)} 1")
                save_array(f'{test_dir}/expert_{expert_idx}_input.txt',
                          expert_input.numpy(), f"{len(top_x)} {config.hidden_size}")
                save_array(f'{test_dir}/expert_{expert_idx}_output.txt',
                          expert_output.numpy(), f"{len(top_x)} {config.hidden_size}")
                save_array(f'{test_dir}/expert_{expert_idx}_weighted_output.txt',
                          weighted_output.numpy(), f"{len(top_x)} {config.hidden_size}")
            
            # Accumulate
            routed_output.index_add_(0, top_x, weighted_output)
        
        # ====================================================================
        # STEP 5: Save Routed Output (before shared expert)
        # ====================================================================
        save_array(f'{test_dir}/routed_output.txt', routed_output.numpy(),
                   f"{num_tokens} {config.hidden_size}")
        
        # ====================================================================
        # STEP 6: Shared Expert
        # ====================================================================
        shared_output = moe.shared_experts(hidden_states)
        shared_flat = shared_output.reshape(num_tokens, config.hidden_size)
        save_array(f'{test_dir}/shared_expert_output.txt', shared_flat.numpy(),
                   f"{num_tokens} {config.hidden_size}")
        
        # ====================================================================
        # STEP 7: Final Output
        # ====================================================================
        final_output = routed_output + shared_flat
        save_array(f'{test_dir}/output.txt', final_output.numpy(),
                   f"{num_tokens} {config.hidden_size}")
    
    # ========================================================================
    # STEP 8: Save All Weights
    # ========================================================================
    save_array(f'{test_dir}/router_weight.txt', moe.gate.weight.detach().numpy(),
               f"{config.n_routed_experts} {config.hidden_size}")
    
    for i in range(config.n_routed_experts):
        expert = moe.experts[i]
        save_array(f'{test_dir}/expert_{i}_gate_proj.txt',
                   expert.gate_proj.weight.detach().numpy(),
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'{test_dir}/expert_{i}_up_proj.txt',
                   expert.up_proj.weight.detach().numpy(),
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'{test_dir}/expert_{i}_down_proj.txt',
                   expert.down_proj.weight.detach().numpy(),
                   f"{config.hidden_size} {config.moe_intermediate_size}")
    
    shared = moe.shared_experts
    shared_inter = config.moe_intermediate_size * config.n_shared_experts
    save_array(f'{test_dir}/shared_gate_proj.txt',
               shared.gate_proj.weight.detach().numpy(),
               f"{shared_inter} {config.hidden_size}")
    save_array(f'{test_dir}/shared_up_proj.txt',
               shared.up_proj.weight.detach().numpy(),
               f"{shared_inter} {config.hidden_size}")
    save_array(f'{test_dir}/shared_down_proj.txt',
               shared.down_proj.weight.detach().numpy(),
               f"{config.hidden_size} {shared_inter}")
    
    # ========================================================================
    # STEP 9: Save Config
    # ========================================================================
    with open(f'{test_dir}/config.txt', 'w') as f:
        f.write(f"{num_tokens} {config.hidden_size} {config.moe_intermediate_size} ")
        f.write(f"{config.n_routed_experts} {config.num_experts_per_tok}\n")
        f.write(f"{config.n_group} {config.topk_group}\n")
    
    print(f"  ✓ Generated with intermediate outputs")
    return final_output


# ============================================================================
# Test Case Generators
# ============================================================================

def generate_moe_small():
    """Small MoE test - 8 tokens, 16 experts"""
    print("\n1. Generating Small MoE test (quick validation)...")
    
    config = DeepseekV3Config(
        hidden_size=128,
        moe_intermediate_size=256,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=4,
        topk_group=2,
    )
    
    return save_moe_with_intermediates(
        'tests/moe_small', config, 
        batch_size=2, seq_len=4,
        test_name="Small MoE (16 experts, 8 tokens)"
    )

def generate_moe_medium():
    """Medium MoE test - 4K tokens, 64 experts"""
    print("\n2. Generating Medium MoE test (debugging scale)...")
    
    config = DeepseekV3Config(
        hidden_size=256,
        moe_intermediate_size=512,
        n_routed_experts=64,
        n_shared_experts=1,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=4,
    )
    
    return save_moe_with_intermediates(
        'tests/moe_medium', config,
        batch_size=64, seq_len=64,
        test_name="Medium MoE (64 experts, 4K tokens)"
    )

def generate_moe_large():
    """Large MoE test - 32K tokens, 64 experts"""
    print("\n3. Generating Large MoE test (realistic scale)...")
    
    config = DeepseekV3Config(
        hidden_size=256,
        moe_intermediate_size=512,
        n_routed_experts=64,
        n_shared_experts=1,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=4,
    )
    
    return save_moe_with_intermediates(
        'tests/moe_large', config,
        batch_size=512, seq_len=64,
        test_name="Large MoE (64 experts, 32K tokens)"
    )

def generate_moe_xlarge():
    """Extra Large MoE test - 524K tokens, 64 experts"""
    print("\n4. Generating XLarge MoE test (performance benchmark)...")
    
    config = DeepseekV3Config(
        hidden_size=256,
        moe_intermediate_size=512,
        n_routed_experts=64,
        n_shared_experts=1,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=4,
    )
    
    # For XLarge, we don't save intermediate outputs (too large)
    # Just input, output, and weights
    print("  Tokens: 524288")
    print("  Experts: 64")
    print("  Note: Intermediate outputs skipped (too large)")
    
    os.makedirs('tests/moe_xlarge', exist_ok=True)
    
    torch.manual_seed(WEIGHT_SEED)
    moe = DeepseekV3MoE(config)
    moe = moe.float()
    
    torch.manual_seed(INPUT_SEED)
    batch_size, seq_len = 512, 1024
    num_tokens = batch_size * seq_len
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    with torch.no_grad():
        output = moe(hidden_states)
    
    # Save only essential files (input, output, weights)
    save_array('tests/moe_xlarge/input.txt', 
               hidden_states.reshape(num_tokens, config.hidden_size).numpy(),
               f"{num_tokens} {config.hidden_size}")
    save_array('tests/moe_xlarge/output.txt',
               output.reshape(num_tokens, config.hidden_size).numpy(),
               f"{num_tokens} {config.hidden_size}")
    
    # Save weights
    save_array('tests/moe_xlarge/router_weight.txt', moe.gate.weight.detach().numpy(),
               f"{config.n_routed_experts} {config.hidden_size}")
    
    for i in range(config.n_routed_experts):
        expert = moe.experts[i]
        save_array(f'tests/moe_xlarge/expert_{i}_gate_proj.txt',
                   expert.gate_proj.weight.detach().numpy(),
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'tests/moe_xlarge/expert_{i}_up_proj.txt',
                   expert.up_proj.weight.detach().numpy(),
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'tests/moe_xlarge/expert_{i}_down_proj.txt',
                   expert.down_proj.weight.detach().numpy(),
                   f"{config.hidden_size} {config.moe_intermediate_size}")
    
    shared = moe.shared_experts
    shared_inter = config.moe_intermediate_size * config.n_shared_experts
    save_array('tests/moe_xlarge/shared_gate_proj.txt',
               shared.gate_proj.weight.detach().numpy(),
               f"{shared_inter} {config.hidden_size}")
    save_array('tests/moe_xlarge/shared_up_proj.txt',
               shared.up_proj.weight.detach().numpy(),
               f"{shared_inter} {config.hidden_size}")
    save_array('tests/moe_xlarge/shared_down_proj.txt',
               shared.down_proj.weight.detach().numpy(),
               f"{config.hidden_size} {shared_inter}")
    
    with open('tests/moe_xlarge/config.txt', 'w') as f:
        f.write(f"{num_tokens} {config.hidden_size} {config.moe_intermediate_size} ")
        f.write(f"{config.n_routed_experts} {config.num_experts_per_tok}\n")
        f.write(f"{config.n_group} {config.topk_group}\n")
    
    print("  ✓ Generated (basic files only)")
    return output


def main():
    print("="*70)
    print("DeepSeek-V3 MoE Complete Test Suite")
    print("All test cases include intermediate outputs for debugging!")
    print("="*70)
    
    # generate_moe_small()      # 8 tokens - quick validation
    # generate_moe_medium()     # 4K tokens - debugging scale
    # generate_moe_large()      # 32K tokens - realistic scale
    generate_moe_xlarge()     # 524K tokens - performance benchmark
    
    print("\n" + "="*70)
    print("All tests generated successfully!")
    print("="*70)
    print("\nTest cases (all with intermediate outputs for debugging):")
    print("  tests/moe_small/   -     8 tokens, 16 experts (quick validation)")
    print("  tests/moe_medium/  -   4K tokens, 64 experts (debugging)")
    print("  tests/moe_large/   -  32K tokens, 64 experts (realistic)")
    print("  tests/moe_xlarge/  - 524K tokens, 64 experts (performance)")
    
if __name__ == "__main__":
    main()
