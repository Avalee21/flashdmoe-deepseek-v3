"""
generate_tests_v2.py - Enhanced test generation for DeepSeek-V3 MoE
Saves all arrays as 2D for C++ compatibility
"""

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

def save_metadata(test_dir, config_dict, notes=""):
    """Save comprehensive test metadata"""
    metadata = {
        'generated_at': datetime.now().isoformat(),
        'torch_version': torch.__version__,
        'config': config_dict,
        'weight_seed': WEIGHT_SEED,
        'input_seed': INPUT_SEED,
        'deterministic': True,
        'notes': notes
    }
    
    with open(f'{test_dir}/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

# Basic Component Tests
def generate_mlp_test():
    """Test single MLP expert"""
    print("\n1. Generating MLP Expert test...")
    os.makedirs('tests/mlp', exist_ok=True)
    
    config = DeepseekV3Config(
        hidden_size=128,
        moe_intermediate_size=256,
    )
    
    torch.manual_seed(WEIGHT_SEED)
    mlp = DeepseekV3MLP(config)
    
    torch.manual_seed(INPUT_SEED)
    num_tokens = 8
    x = torch.randn(num_tokens, config.hidden_size)
    
    with torch.no_grad():
        out = mlp(x)
    
    save_array('tests/mlp/input.txt', x.numpy(), f"{num_tokens} {config.hidden_size}")
    save_array('tests/mlp/gate_proj.txt', mlp.gate_proj.weight.detach().numpy(), 
               f"{config.moe_intermediate_size} {config.hidden_size}")
    save_array('tests/mlp/up_proj.txt', mlp.up_proj.weight.detach().numpy(), 
               f"{config.moe_intermediate_size} {config.hidden_size}")
    save_array('tests/mlp/down_proj.txt', mlp.down_proj.weight.detach().numpy(), 
               f"{config.hidden_size} {config.moe_intermediate_size}")
    save_array('tests/mlp/output.txt', out.numpy(), f"{num_tokens} {config.hidden_size}")
    
    with open('tests/mlp/config.txt', 'w') as f:
        f.write(f"{num_tokens} {config.hidden_size} {config.moe_intermediate_size}\n")
    
    print("  ✓ MLP test generated")
    return out

def generate_router_test():
    """Test router with intermediate outputs"""
    print("\n2. Generating Router test...")
    os.makedirs('tests/router', exist_ok=True)
    
    config = DeepseekV3Config(
        hidden_size=128,
        n_routed_experts=64,
        num_experts_per_tok=6,
    )
    
    torch.manual_seed(WEIGHT_SEED)
    router = DeepseekV3TopkRouter(config)
    
    torch.manual_seed(INPUT_SEED)
    batch_size, seq_len = 2, 4
    num_tokens = batch_size * seq_len
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    with torch.no_grad():
        router_logits = router(hidden_states)
    
    # Save as 2D
    save_array('tests/router/input.txt', 
               hidden_states.reshape(num_tokens, config.hidden_size).numpy(), 
               f"{num_tokens} {config.hidden_size}")
    save_array('tests/router/weight.txt', router.weight.detach().numpy(), 
               f"{config.n_routed_experts} {config.hidden_size}")
    save_array('tests/router/logits.txt', router_logits.numpy(), 
               f"{num_tokens} {config.n_routed_experts}")
    
    with open('tests/router/config.txt', 'w') as f:
        f.write(f"{num_tokens} {config.hidden_size} {config.n_routed_experts}\n")
        f.write(f"{config.num_experts_per_tok} {config.n_group} {config.topk_group}\n")
    
    print("  ✓ Router test generated")
    return router_logits

def generate_routing_test():
    """Test full routing logic with group-based selection"""
    print("\n3. Generating Routing test...")
    os.makedirs('tests/routing', exist_ok=True)
    
    config = DeepseekV3Config(
        hidden_size=128,
        n_routed_experts=64,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=4,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )
    
    torch.manual_seed(WEIGHT_SEED)
    moe = DeepseekV3MoE(config)
    
    torch.manual_seed(INPUT_SEED)
    batch_size, seq_len = 2, 4
    num_tokens = batch_size * seq_len
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    with torch.no_grad():
        router_logits = moe.gate(hidden_states)
        topk_indices, topk_weights = moe.route_tokens_to_experts(router_logits)
    
    # Save as 2D
    save_array('tests/routing/input.txt', 
               hidden_states.reshape(num_tokens, config.hidden_size).numpy(), 
               f"{num_tokens} {config.hidden_size}")
    save_array('tests/routing/router_logits.txt', router_logits.numpy(), 
               f"{num_tokens} {config.n_routed_experts}")
    save_int_array('tests/routing/topk_indices.txt', topk_indices.numpy(), 
                   f"{num_tokens} {config.num_experts_per_tok}")
    save_array('tests/routing/topk_weights.txt', topk_weights.numpy(), 
               f"{num_tokens} {config.num_experts_per_tok}")
    
    with open('tests/routing/config.txt', 'w') as f:
        f.write(f"{num_tokens} {config.hidden_size} {config.n_routed_experts} {config.num_experts_per_tok}\n")
        f.write(f"{config.num_experts_per_tok} {config.n_group} {config.topk_group}\n")
    
    print("  ✓ Routing test generated")
    return topk_indices, topk_weights

def generate_moe_small():
    """Small MoE test for basic validation"""
    print("\n4. Generating Small MoE test...")
    os.makedirs('tests/moe_small', exist_ok=True)
    
    config = DeepseekV3Config(
        hidden_size=128,
        moe_intermediate_size=256,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=4,
        topk_group=2,
    )
    
    torch.manual_seed(WEIGHT_SEED)
    moe = DeepseekV3MoE(config)
    
    torch.manual_seed(INPUT_SEED)
    batch_size, seq_len = 2, 4
    num_tokens = batch_size * seq_len
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    with torch.no_grad():
        output = moe(hidden_states)
    
    # Save as 2D
    save_array('tests/moe_small/input.txt', 
               hidden_states.reshape(num_tokens, config.hidden_size).numpy(), 
               f"{num_tokens} {config.hidden_size}")
    save_array('tests/moe_small/output.txt', 
               output.reshape(num_tokens, config.hidden_size).numpy(), 
               f"{num_tokens} {config.hidden_size}")
    
    # Save router weights
    save_array('tests/moe_small/router_weight.txt', moe.gate.weight.detach().numpy(), 
               f"{config.n_routed_experts} {config.hidden_size}")
    
    # Save all routed experts
    for i in range(config.n_routed_experts):
        expert = moe.experts[i]
        save_array(f'tests/moe_small/expert_{i}_gate_proj.txt', 
                   expert.gate_proj.weight.detach().numpy(), 
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'tests/moe_small/expert_{i}_up_proj.txt', 
                   expert.up_proj.weight.detach().numpy(), 
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'tests/moe_small/expert_{i}_down_proj.txt', 
                   expert.down_proj.weight.detach().numpy(), 
                   f"{config.hidden_size} {config.moe_intermediate_size}")
    
    # Save shared expert
    shared = moe.shared_experts
    shared_inter = config.moe_intermediate_size * config.n_shared_experts
    save_array('tests/moe_small/shared_gate_proj.txt', 
               shared.gate_proj.weight.detach().numpy(), 
               f"{shared_inter} {config.hidden_size}")
    save_array('tests/moe_small/shared_up_proj.txt', 
               shared.up_proj.weight.detach().numpy(), 
               f"{shared_inter} {config.hidden_size}")
    save_array('tests/moe_small/shared_down_proj.txt', 
               shared.down_proj.weight.detach().numpy(), 
               f"{config.hidden_size} {shared_inter}")
    
    # Save config - simplified format for C++
    with open('tests/moe_small/config.txt', 'w') as f:
        f.write(f"{num_tokens} {config.hidden_size} {config.moe_intermediate_size} ")
        f.write(f"{config.n_routed_experts} {config.num_experts_per_tok}\n")
        f.write(f"{config.n_group} {config.topk_group}\n")
    
    print("  ✓ Small MoE test generated")
    return output

def generate_moe_large():
    """Large MoE test for performance benchmarking"""
    print("\n5. Generating Large MoE test...")
    os.makedirs('tests/moe_large', exist_ok=True)

    torch.set_default_dtype(torch.float32)
    torch.set_default_device('cpu')
    
    config = DeepseekV3Config(
        hidden_size=256,
        moe_intermediate_size=512,
        n_routed_experts=64,
        n_shared_experts=1,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=4,
    )
    
    torch.manual_seed(WEIGHT_SEED)
    moe = DeepseekV3MoE(config)
    moe = moe.float()
    
    torch.manual_seed(INPUT_SEED)
    batch_size, seq_len = 512, 1024
    num_tokens = batch_size * seq_len
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    print(f"  Config: {config.n_routed_experts} experts, {config.num_experts_per_tok} per token")
    print(f"  Tokens: {num_tokens}")
    
    with torch.no_grad():
        output = moe(hidden_states)
    
    # Save as 2D - FLATTENED!
    save_array('tests/moe_large/input.txt', 
               hidden_states.reshape(num_tokens, config.hidden_size).numpy(), 
               f"{num_tokens} {config.hidden_size}")
    save_array('tests/moe_large/output.txt', 
               output.reshape(num_tokens, config.hidden_size).numpy(), 
               f"{num_tokens} {config.hidden_size}")
    
    save_array('tests/moe_large/router_weight.txt', moe.gate.weight.detach().numpy(), 
               f"{config.n_routed_experts} {config.hidden_size}")
    
    # Save all experts
    for i in range(config.n_routed_experts):
        expert = moe.experts[i]
        save_array(f'tests/moe_large/expert_{i}_gate_proj.txt', 
                   expert.gate_proj.weight.detach().numpy(), 
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'tests/moe_large/expert_{i}_up_proj.txt', 
                   expert.up_proj.weight.detach().numpy(), 
                   f"{config.moe_intermediate_size} {config.hidden_size}")
        save_array(f'tests/moe_large/expert_{i}_down_proj.txt', 
                   expert.down_proj.weight.detach().numpy(), 
                   f"{config.hidden_size} {config.moe_intermediate_size}")
    
    shared = moe.shared_experts
    shared_inter = config.moe_intermediate_size * config.n_shared_experts
    save_array('tests/moe_large/shared_gate_proj.txt', 
               shared.gate_proj.weight.detach().numpy(), 
               f"{shared_inter} {config.hidden_size}")
    save_array('tests/moe_large/shared_up_proj.txt', 
               shared.up_proj.weight.detach().numpy(), 
               f"{shared_inter} {config.hidden_size}")
    save_array('tests/moe_large/shared_down_proj.txt', 
               shared.down_proj.weight.detach().numpy(), 
               f"{config.hidden_size} {shared_inter}")
    
    # Save config - simplified format
    with open('tests/moe_large/config.txt', 'w') as f:
        f.write(f"{num_tokens} {config.hidden_size} {config.moe_intermediate_size} ")
        f.write(f"{config.n_routed_experts} {config.num_experts_per_tok}\n")
        f.write(f"{config.n_group} {config.topk_group}\n")
    
    print("  ✓ Large MoE test generated")
    return output

def generate_edge_cases():
    """Generate edge case tests"""
    print("\n6. Generating Edge Cases...")
    
    config = DeepseekV3Config(
        hidden_size=128,
        moe_intermediate_size=256,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=4,
        topk_group=2,
    )
    
    torch.manual_seed(WEIGHT_SEED)
    moe = DeepseekV3MoE(config)
    
    # Single token
    print("  6a. Single token test...")
    os.makedirs('tests/edge_single_token', exist_ok=True)
    
    torch.manual_seed(INPUT_SEED)
    hidden = torch.randn(1, 1, 128)
    
    with torch.no_grad():
        out = moe(hidden)
    
    save_array('tests/edge_single_token/input.txt', 
               hidden.reshape(1, 128).numpy(), "1 128")
    save_array('tests/edge_single_token/output.txt', 
               out.reshape(1, 128).numpy(), "1 128")
    print("    ✓ Single token test generated")
    
    # Long sequence
    print("  6b. Long sequence test...")
    os.makedirs('tests/edge_long_seq', exist_ok=True)
    
    torch.manual_seed(INPUT_SEED)
    hidden = torch.randn(1, 2048, 128)
    
    with torch.no_grad():
        out = moe(hidden)
    
    save_array('tests/edge_long_seq/input.txt', 
               hidden.reshape(2048, 128).numpy(), "2048 128")
    save_array('tests/edge_long_seq/output.txt', 
               out.reshape(2048, 128).numpy(), "2048 128")
    print("    ✓ Long sequence test generated")

def main():
    print("="*70)
    print("DeepSeek-V3 MoE Test Generation (2D arrays for C++)")
    print("="*70)
    
    generate_mlp_test()
    generate_router_test()
    generate_routing_test()
    generate_moe_small()
    generate_moe_large()
    generate_edge_cases()
    
    print("\n" + "="*70)
    print("✅ All tests generated successfully!")
    print("="*70)
    print("\nTest structure:")
    print("  tests/mlp/              - Single MLP expert")
    print("  tests/router/           - Router logits")
    print("  tests/routing/          - Full routing")
    print("  tests/moe_small/        - Small MoE (16 experts)")
    print("  tests/moe_large/        - Large MoE (64 experts)")
    print("  tests/edge_*/           - Edge cases")

if __name__ == "__main__":
    main()