###############################################################################
# Copyright (c) 2021-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###############################################################################

from enum import Enum

import torch


class RmsNormBwdMode(Enum):
    DEFAULT = 0
    STATIC_CASE_WIDTH_PARTITIONING = 1


class FusedRMSNorm(torch.autograd.Function):
    """
    Forward function takes two additional parameters:
    use_stages:
        use_stages=True (default) backend will use the current version of rms_norm_bwd stage1 and stage2.
        use_stages=False backend will use rms_norm_dx_bwd and rms_norm_dgamma_bwd TPC kernels.
    bwd_mode:
        Set parameter to STATIC_CASE_WIDTH_PARTITIONING in order to enable GC slicing.
    fast_math:
        If the parameter is True, fast version of ComplexGuid is expected to run.
    """

    @staticmethod
    def forward(
        ctx,
        data_in,
        gamma,
        eps,
        use_stages=True,
        bwd_mode=0,
        fast_math=False,
        residual=None,
        addOneToWeight=False,
    ):
        if fast_math:
            if residual is not None or addOneToWeight:
                raise ValueError("residual and addOneToWeight parameters are not supported in fast_math mode")
            (root_mean_square_norm, inverse_root_mean_square) = torch.ops.hpu.rms_norm_fast(data_in, gamma, eps)
        else:
            (root_mean_square_norm, inverse_root_mean_square) = torch.ops.hpu.rms_norm(
                data_in, gamma, eps, residual, addOneToWeight
            )

        has_residual = residual is not None
        if has_residual:
            ctx.save_for_backward(inverse_root_mean_square, data_in, gamma, residual)
        else:
            ctx.save_for_backward(inverse_root_mean_square, data_in, gamma)
        ctx.use_stages = use_stages
        ctx.bwd_mode = bwd_mode
        ctx.fast_math = fast_math
        ctx.has_residual = has_residual
        ctx.add_one_to_weight = addOneToWeight

        return root_mean_square_norm

    @staticmethod
    def _unbroadcast(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
        if grad.shape == target_shape:
            return grad
        ndim_diff = grad.ndim - len(target_shape)
        reduce_dims = list(range(ndim_diff))
        for i, (g_dim, t_dim) in enumerate(zip(grad.shape[ndim_diff:], target_shape)):
            if t_dim == 1 and g_dim != 1:
                reduce_dims.append(i + ndim_diff)
        if reduce_dims:
            grad = grad.sum(dim=reduce_dims, keepdim=True)
        return grad.reshape(target_shape)

    @staticmethod
    def backward(ctx, root_mean_square_norm_grad_in):
        if ctx.has_residual:
            inverse_root_mean_square, data_in, gamma, residual = ctx.saved_tensors
            # Avoid FP16 overflow (e.g. 40000 + 40000) or FP32 residual truncation by keeping
            # FP16 / mixed-dtype residual sums in FP32 (`rms_norm_backward` handles mixed dtypes).
            if data_in.dtype == torch.float16 or residual.dtype != data_in.dtype:
                bwd_data_in = data_in.float() + residual.float()
            else:
                bwd_data_in = data_in + residual
        else:
            inverse_root_mean_square, data_in, gamma = ctx.saved_tensors
            residual = None
            bwd_data_in = data_in
        if ctx.add_one_to_weight:
            # Preserve sub-ULP small gamma values (e.g. zero-centered RMSNorm) by adding 1 in FP32.
            bwd_gamma = gamma.float() + 1.0 if gamma.dtype in (torch.bfloat16, torch.float16) else gamma + 1.0
        else:
            bwd_gamma = gamma
        bwd_grad_in = root_mean_square_norm_grad_in
        # Synapse `rms_norm_ex_bwd` requires uniform dtypes for certain mixed combinations (e.g. bf16+bf16+f32);
        # promote all three inputs to FP32 whenever any input dtype differs, keeping uniform-dtype fast path zero-copy.
        if not (bwd_grad_in.dtype == bwd_data_in.dtype == bwd_gamma.dtype):
            bwd_grad_in = bwd_grad_in.float()
            bwd_data_in = bwd_data_in.float()
            bwd_gamma = bwd_gamma.float()
        use_stages = ctx.use_stages
        bwd_mode = ctx.bwd_mode

        op = torch.ops.hpu.rms_norm_fast_backward if ctx.fast_math else torch.ops.hpu.rms_norm_backward
        grad_out, grad_gamma = op(
            bwd_grad_in,
            bwd_data_in,
            bwd_gamma,
            inverse_root_mean_square,
            use_stages,
            bwd_mode,
        )

        grad_residual = None
        if ctx.has_residual and ctx.needs_input_grad[6]:
            grad_residual = FusedRMSNorm._unbroadcast(grad_out, residual.shape)
            if grad_residual.dtype != residual.dtype:
                grad_residual = grad_residual.to(residual.dtype)
        if ctx.needs_input_grad[0]:
            grad_out = FusedRMSNorm._unbroadcast(grad_out, data_in.shape)
            if grad_out.dtype != data_in.dtype:
                grad_out = grad_out.to(data_in.dtype)
        else:
            grad_out = None
        if ctx.needs_input_grad[1]:
            if grad_gamma.dtype != gamma.dtype:
                grad_gamma = grad_gamma.to(gamma.dtype)
        else:
            grad_gamma = None
        return grad_out, grad_gamma, None, None, None, None, grad_residual, None
