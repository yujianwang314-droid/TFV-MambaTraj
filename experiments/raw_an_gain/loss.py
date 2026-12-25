"""Original independent BoM objective with a defined zero-error subgradient."""
import torch


def cvae_loss(pred_goal, pred_traj, target, best_of_many=True, mode='independent_bom',
              trajectory_aux_weight=0.0, late_trajectory_weight=0.0):
    if mode != 'independent_bom' or trajectory_aux_weight or late_trajectory_weight:
        raise ValueError('Only the unchanged AN independent_bom objective is allowed.')
    goal = torch.linalg.vector_norm(pred_goal-target[:, -1:, :], ord=2, dim=-1)
    trajectory = torch.linalg.vector_norm(pred_traj-target[:, :, None, :], ord=2, dim=-1).sum(1)
    if best_of_many:
        # Same independent complete-path/goal winners as the original loss.
        rows = torch.arange(len(target), device=target.device)
        return goal[rows, goal.argmin(1)].mean(), trajectory[rows, trajectory.argmin(1)].mean()
    return goal.mean(), trajectory.mean()
