import torch

class TriangleSurroGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, gamma=1.0):
        out = input.ge(0.)
        L = torch.tensor([gamma])
        ctx.save_for_backward(input, L)
        return out.float()

    @staticmethod
    def backward(ctx, grad_output):
        (input, others) = ctx.saved_tensors
        gamma = others[0].item()
        grad_input = grad_output.clone()
        tmp = (1 / gamma) * (1 / gamma) * ((gamma - input.abs()).clamp(min=0))
        grad_input = grad_input * tmp
        return grad_input, None



