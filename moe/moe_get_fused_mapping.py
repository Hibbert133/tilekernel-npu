import os
import torch
import tilelang
from tilelang import language as T
from tile_kernels.config import get_num_sms

tilelang.cache.clear_cache()

pass_configs = {
    tilelang.PassConfigKey.TIR_MERGE_STATIC_SMEM: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
}

DTYPE_INT64 = "int64"
DTYPE_INT32 = "int32"


@tilelang.jit(pass_configs=pass_configs)
def get_expert_counts_kernel(num_experts: int, num_sms: int, total_length: int, task_len_aligned: int):
    NUM_EXPERTS_CONST = (num_experts + 7) // 8 * 8
    MAX_UB_ELEMENTS_CONST = 4096

    @T.prim_func
    def expert_counts_kernel(
        topk_idx_1d: T.Tensor[(total_length + 8192,), DTYPE_INT64],
        num_experts_per_sm: T.Tensor[(num_sms, NUM_EXPERTS_CONST), DTYPE_INT32],
    ):
        with T.Kernel(num_sms, is_npu=True) as (cid, vid):
            s = cid * task_len_aligned
            next_bound = s + task_len_aligned
            e = T.Select(next_bound < total_length, next_bound, total_length)

            if s < total_length:
                copy_len = e - s

                experts_sum_ub = T.alloc_ub((NUM_EXPERTS_CONST,), DTYPE_INT32)
                T.tile.fill(experts_sum_ub, 0)
                T.set_flag("S", "V", 0)
                T.wait_flag("S", "V", 0)

                topk_ub_ping = T.alloc_ub((MAX_UB_ELEMENTS_CONST,), DTYPE_INT64)
                topk_ub_pong = T.alloc_ub((MAX_UB_ELEMENTS_CONST,), DTYPE_INT64)
                num_chunks = T.ceildiv(copy_len, MAX_UB_ELEMENTS_CONST)

                # Prologue: asynchronously load chunk 0 into ping buffer
                T.copy(
                    topk_idx_1d[s : s + MAX_UB_ELEMENTS_CONST],
                    topk_ub_ping[0 : MAX_UB_ELEMENTS_CONST],
                )

                # Steady state: main loop
                for chunk in T.serial(0, num_chunks):
                    # Hoist common scalar computations to avoid repeated evaluation in branches
                    chunk_offset = chunk * MAX_UB_ELEMENTS_CONST
                    rem_len = copy_len - chunk_offset
                    curr_size = T.Select(MAX_UB_ELEMENTS_CONST < rem_len, MAX_UB_ELEMENTS_CONST, rem_len)
                    next_start = s + chunk_offset + MAX_UB_ELEMENTS_CONST

                    if chunk % 2 == 0:
                        # Asynchronously load next chunk into idle pong buffer
                        if chunk + 1 < num_chunks:
                            T.copy(
                                topk_idx_1d[next_start : next_start + MAX_UB_ELEMENTS_CONST],
                                topk_ub_pong[0 : MAX_UB_ELEMENTS_CONST],
                            )

                        # Compute current ping buffer data
                        for i in T.serial(0, curr_size):
                            expert_idx = T.cast(topk_ub_ping[i], DTYPE_INT32)
                            if expert_idx >= 0 and expert_idx < num_experts:
                                experts_sum_ub[expert_idx] += 1

                        # Synchronize compute and next data load
                        T.set_flag("S", "V", 0)
                        T.wait_flag("S", "V", 0)
                    else:
                        # Asynchronously load next chunk into idle ping buffer
                        if chunk + 1 < num_chunks:
                            T.copy(
                                topk_idx_1d[next_start : next_start + MAX_UB_ELEMENTS_CONST],
                                topk_ub_ping[0 : MAX_UB_ELEMENTS_CONST],
                            )

                        # Compute current pong buffer data
                        for i in T.serial(0, curr_size):
                            expert_idx = T.cast(topk_ub_pong[i], DTYPE_INT32)
                            if expert_idx >= 0 and expert_idx < num_experts:
                                experts_sum_ub[expert_idx] += 1

                        T.set_flag("S", "V", 0)
                        T.wait_flag("S", "V", 0)

                # Write back results
                T.copy(
                    experts_sum_ub[0 : NUM_EXPERTS_CONST],
                    num_experts_per_sm[cid, 0 : NUM_EXPERTS_CONST],
                )

    return expert_counts_kernel


@tilelang.jit(pass_configs=pass_configs)
def get_fused_mapping_write_kernel(
    num_experts: int, num_topk: int, num_sms: int, total_length: int, task_len_aligned: int
):
    NUM_EXPERTS_CONST = (num_experts + 7) // 8 * 8
    MAX_UB_P3_SIZE = 4096

    @T.prim_func
    def mapping_write_kernel(
        topk_idx_1d: T.Tensor[(total_length + 8192,), DTYPE_INT64],
        sm_expert_offsets: T.Tensor[(num_sms, NUM_EXPERTS_CONST), DTYPE_INT32],
        token_topk_to_pos_1d: T.Tensor[(total_length + 8192,), DTYPE_INT32],
    ):
        with T.Kernel(num_sms, is_npu=True) as (cid, vid):
            s = cid * task_len_aligned
            next_bound = s + task_len_aligned
            e = T.Select(next_bound < total_length, next_bound, total_length)

            if s < total_length:
                copy_len = e - s

                my_offset_ub = T.alloc_ub((NUM_EXPERTS_CONST,), DTYPE_INT32)
                T.tile.fill(my_offset_ub, 0)

                sm_expert_offsets_ub = T.alloc_ub((NUM_EXPERTS_CONST,), DTYPE_INT32)
                T.copy(
                    sm_expert_offsets[cid, 0 : NUM_EXPERTS_CONST],
                    sm_expert_offsets_ub[0 : NUM_EXPERTS_CONST],
                )

                # Ping-pong buffers for both input and output
                topk_ub_ping = T.alloc_ub((MAX_UB_P3_SIZE,), DTYPE_INT64)
                topk_ub_pong = T.alloc_ub((MAX_UB_P3_SIZE,), DTYPE_INT64)
                out_ub_ping = T.alloc_ub((MAX_UB_P3_SIZE,), DTYPE_INT32)
                out_ub_pong = T.alloc_ub((MAX_UB_P3_SIZE,), DTYPE_INT32)

                num_chunks = T.ceildiv(copy_len, MAX_UB_P3_SIZE)

                # Prologue
                T.copy(
                    topk_idx_1d[s : s + MAX_UB_P3_SIZE],
                    topk_ub_ping[0 : MAX_UB_P3_SIZE],
                )
                T.tile.fill(out_ub_ping, -1)
                T.set_flag("S", "V", 0)
                T.wait_flag("S", "V", 0)

                for chunk in T.serial(0, num_chunks):
                    # Hoist chunk_start to simplify rem_len and next_start computations
                    chunk_start = s + chunk * MAX_UB_P3_SIZE
                    rem_len = e - chunk_start
                    curr_size = T.Select(MAX_UB_P3_SIZE < rem_len, MAX_UB_P3_SIZE, rem_len)
                    next_start = chunk_start + MAX_UB_P3_SIZE

                    if chunk % 2 == 0:
                        # 1. MTE2: load next segment into pong
                        if chunk + 1 < num_chunks:
                            T.copy(
                                topk_idx_1d[next_start : next_start + MAX_UB_P3_SIZE],
                                topk_ub_pong[0 : MAX_UB_P3_SIZE],
                            )
                            T.tile.fill(out_ub_pong, -1)

                        # 2. Vector: compute ping
                        for i in T.serial(0, curr_size):
                            e_idx = T.cast(topk_ub_ping[i], DTYPE_INT32)
                            if e_idx >= 0 and e_idx < num_experts:
                                local_target_pos = my_offset_ub[e_idx]
                                my_offset_ub[e_idx] += 1
                                out_ub_ping[i] = sm_expert_offsets_ub[e_idx] + local_target_pos

                        T.set_flag("S", "V", 0)
                        T.wait_flag("S", "V", 0)

                        # 3. MTE3: write back ping result
                        T.copy(
                            out_ub_ping[0 : MAX_UB_P3_SIZE],
                            token_topk_to_pos_1d[chunk_start : chunk_start + MAX_UB_P3_SIZE],
                        )
                    else:
                        # 1. MTE2: load next segment into ping
                        if chunk + 1 < num_chunks:
                            T.copy(
                                topk_idx_1d[next_start : next_start + MAX_UB_P3_SIZE],
                                topk_ub_ping[0 : MAX_UB_P3_SIZE],
                            )
                            T.tile.fill(out_ub_ping, -1)

                        # 2. Vector: compute pong
                        for i in T.serial(0, curr_size):
                            e_idx = T.cast(topk_ub_pong[i], DTYPE_INT32)
                            if e_idx >= 0 and e_idx < num_experts:
                                local_target_pos = my_offset_ub[e_idx]
                                my_offset_ub[e_idx] += 1
                                out_ub_pong[i] = sm_expert_offsets_ub[e_idx] + local_target_pos

                        T.set_flag("S", "V", 0)
                        T.wait_flag("S", "V", 0)

                        # 3. MTE3: write back pong result
                        T.copy(
                            out_ub_pong[0 : MAX_UB_P3_SIZE],
                            token_topk_to_pos_1d[chunk_start : chunk_start + MAX_UB_P3_SIZE],
                        )

    return mapping_write_kernel


def get_fused_mapping(
    topk_idx: torch.Tensor, num_experts: int, num_expanded_tokens: int, alignment: int, force_no_sync: bool = False
):
    num_tokens, num_topk = topk_idx.shape
    device = topk_idx.device
    num_sms = get_num_sms()

    total_length = num_tokens * num_topk
    len_per_task = (total_length + num_sms - 1) // num_sms
    task_len_aligned = (len_per_task + 7) // 8 * 8
    max_accessed = num_sms * task_len_aligned + 8192

    topk_idx_1d = topk_idx.view(-1).contiguous()
    if topk_idx_1d.numel() < max_accessed:
        topk_idx_1d = torch.nn.functional.pad(topk_idx_1d, (0, max_accessed - topk_idx_1d.numel()), value=-1)

    num_experts_aligned = (num_experts + 7) // 8 * 8
    num_experts_per_sm = torch.zeros((num_sms, num_experts_aligned), dtype=torch.int32, device=device)

    # Step 1: Compute per-SM expert histograms
    counts_k = get_expert_counts_kernel(num_experts, num_sms, total_length, task_len_aligned)
    counts_k(topk_idx_1d, num_experts_per_sm)
    torch.npu.synchronize()

    # Step 2: Compute prefix sums on CPU
    counts_cpu = num_experts_per_sm.cpu()
    total_expert_counts = counts_cpu.sum(dim=0)

    expert_start_cpu = torch.zeros((num_experts_aligned,), dtype=torch.int32)
    expert_end_cpu = torch.zeros((num_experts_aligned,), dtype=torch.int32)
    num_tokens_per_expert_cpu = torch.zeros((num_experts_aligned,), dtype=torch.int32)

    accum_off = 0
    for ex in range(num_experts):
        cnt = int(total_expert_counts[ex].item())
        alg_e = (cnt + alignment - 1) // alignment * alignment
        expert_start_cpu[ex] = accum_off
        expert_end_cpu[ex] = accum_off + alg_e
        num_tokens_per_expert_cpu[ex] = alg_e
        accum_off += alg_e

    sm_expert_offsets_cpu = torch.zeros((num_sms, num_experts_aligned), dtype=torch.int32)
    current_offsets = expert_start_cpu.clone()
    for sm in range(num_sms):
        sm_expert_offsets_cpu[sm, :] = current_offsets
        current_offsets += counts_cpu[sm, :]

    sm_expert_offsets = sm_expert_offsets_cpu.to(device)
    expert_start = expert_start_cpu.to(device)
    expert_end = expert_end_cpu.to(device)
    num_tokens_per_expert = num_tokens_per_expert_cpu.to(device)

    should_sync = False
    if num_expanded_tokens == 0 and not force_no_sync:
        should_sync = True
        num_expanded_tokens = int(accum_off)

    pos_to_expert = torch.full((num_expanded_tokens + 512,), -1, dtype=torch.int32, device=device)
    pos_to_token = torch.full((num_expanded_tokens + 512,), -1, dtype=torch.int32, device=device)
    pos_to_token_topk = torch.full((num_expanded_tokens + 512,), -1, dtype=torch.int32, device=device)
    token_topk_to_pos_1d = torch.full((max_accessed,), -1, dtype=torch.int32, device=device)

    # Step 3: Write physical mapping
    write_k = get_fused_mapping_write_kernel(
        num_experts, num_topk, num_sms, total_length, task_len_aligned
    )
    write_k(topk_idx_1d, sm_expert_offsets, token_topk_to_pos_1d)
    torch.npu.synchronize()

    # Step 4: Scatter data using PyTorch operators
    src_indices = torch.arange(total_length, dtype=torch.int32, device=device)
    valid_mask = topk_idx_1d[ : total_length] >= 0

    if valid_mask.any():
        valid_src_indices = src_indices[valid_mask]
        valid_experts = topk_idx_1d[ : total_length][valid_mask].long()

        sorted_indices = torch.argsort(valid_experts, stable=True)
        sorted_experts = valid_experts[sorted_indices]
        sorted_src_indices = valid_src_indices[sorted_indices]

        dst_positions = torch.empty_like(sorted_experts)
        for ex in range(num_experts):
            mask = (sorted_experts == ex)
            true_cnt = mask.sum().item()
            if true_cnt > 0:
                start_pos = int(expert_start_cpu[ex].item())
                dst_positions[mask] = torch.arange(
                    start_pos, start_pos + true_cnt, device=device, dtype=dst_positions.dtype
                )

        pos_to_expert[dst_positions] = sorted_experts.to(torch.int32)
        pos_to_token[dst_positions] = (sorted_src_indices // num_topk).to(torch.int32)
        pos_to_token_topk[dst_positions] = sorted_src_indices.to(torch.int32)

        inv_sort_indices = torch.argsort(sorted_indices)
        token_topk_to_pos_1d[ : total_length][valid_mask] = dst_positions[inv_sort_indices].to(torch.int32)

    token_topk_to_pos = token_topk_to_pos_1d[ : total_length].view(num_tokens, num_topk).clone()
    expert_start = expert_start[ : num_experts]
    expert_end = expert_end[ : num_experts]
    num_tokens_per_expert = num_tokens_per_expert[ : num_experts]

    num_tokens_per_expert_list = []
    if should_sync:
        num_tokens_per_expert_list = num_tokens_per_expert.tolist()
        actual_expanded_total = sum(num_tokens_per_expert_list)
        pos_to_expert = pos_to_expert[ : actual_expanded_total]
        pos_to_token = pos_to_token[ : actual_expanded_total]
        pos_to_token_topk = pos_to_token_topk[ : actual_expanded_total]
    else:
        pos_to_expert = pos_to_expert[ : num_expanded_tokens]
        pos_to_token = pos_to_token[ : num_expanded_tokens]
        pos_to_token_topk = pos_to_token_topk[ : num_expanded_tokens]

    return (
        pos_to_expert,
        pos_to_token,
        pos_to_token_topk,
        token_topk_to_pos,
        expert_start,
        expert_end,
        num_tokens_per_expert,
        num_tokens_per_expert_list,
    )
