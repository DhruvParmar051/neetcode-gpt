import torch
import torch.nn as nn
from typing import List, Dict


class Solution:
    
    def compute_activation_stats(
        self, model: nn.Module, x: torch.Tensor
    ) -> List[Dict[str, float]]:

        stats = []
        activations = []
        hooks = []

        def hook_fn(module, inputs, output):
            activations.append(output.detach())

        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                hooks.append(layer.register_forward_hook(hook_fn))

        try:
            with torch.no_grad():
                model(x)

            for activation in activations:
                mean = activation.mean().item()
                std = activation.std().item()

                # A neuron is dead if ALL its batch outputs are <= 0
                dead_neurons = (activation <= 0).all(dim=0)
                dead_fraction = dead_neurons.float().mean().item()

                stats.append({
                    "mean": round(mean, 4),
                    "std": round(std, 4),
                    "dead_fraction": round(dead_fraction, 4)
                })

        finally:
            for hook in hooks:
                hook.remove()

        return stats

    def compute_gradient_stats(
        self, model: nn.Module, x: torch.Tensor, y: torch.Tensor
    ) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        
        model.zero_grad()

        output = model(x)
        loss = nn.MSELoss()(output,y)
        loss.backward()

        stats = []

        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                grad = layer.weight.grad

                if grad is not None:
                    stats.append({
                        'mean': round(grad.mean().item(),4),
                        'std': round(grad.std().item(),4),
                        'norm': round(grad.norm().item(),4)
                    })
        return stats

    def diagnose(
        self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]
    ) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        if any(s['dead_fraction'] > 0.5 for s in activation_stats):
            return 'dead_neurons'

        if any(s['norm'] > 1000 for s in gradient_stats):
            return 'exploding_gradients'
        
        if gradient_stats and gradient_stats[-1]['norm'] < 1e-5:
            return 'vanishing_gradients'

        if any(s['std'] < 0.1 for s in activation_stats):
            return 'vanishing_gradients'

        if any(s['std'] > 10 for s in activation_stats):
            return 'exploding_gradients'
        


        return 'healthy'