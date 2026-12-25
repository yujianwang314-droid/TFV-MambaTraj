import torch
import torch.nn.functional as F
import pdb

def mutual_inf_mc(x_dist):
    dist = x_dist.__class__
    H_y = dist(probs=x_dist.probs.mean(dim=0)).entropy()
    return (H_y - x_dist.entropy().mean(dim=0)).sum()

def cvae_loss(pred_goal, pred_traj, target, best_of_many=True, mode='legacy',
              trajectory_aux_weight=0.0, late_trajectory_weight=0.0):
        '''
        CVAE loss use best-of-many
        Params:
            pred_goal: (Batch, K, pred_dim)
            pred_traj: (Batch, T, K, pred_dim)
            target: (Batch, T, pred_dim)
            best_of_many: whether use best of many loss or not
        Returns:

        '''
        K = pred_goal.shape[1]
        target = target.unsqueeze(2).repeat(1, 1, K, 1)

        if mode == 'metric_aligned':
            # JAAD is represented as normalized cx,cy,w,h displacements.  The
            # benchmark converts these to box corners before computing MSE.
            # Use the same linear conversion and supervise all reported
            # horizons, while also retaining explicit center supervision.
            def corners(x):
                cx, cy, w, h = x.unbind(dim=-1)
                return torch.stack((cx - 0.5*w, cy - 0.5*h,
                                    cx + 0.5*w, cy + 0.5*h), dim=-1)

            box_sq = (corners(pred_traj) - corners(target)).square().mean(dim=-1)
            center_sq = (pred_traj[..., :2] - target[..., :2]).square().mean(dim=-1)
            horizon_losses = []
            for horizon in (15, 30, pred_traj.shape[1]):
                box_rmse = box_sq[:, :horizon].mean(dim=1).clamp_min(1e-12).sqrt()
                center_rmse = center_sq[:, :horizon].mean(dim=1).clamp_min(1e-12).sqrt()
                if best_of_many:
                    horizon_losses.append(box_rmse.min(dim=1).values)
                    horizon_losses.append(0.5 * center_rmse.min(dim=1).values)
                else:
                    horizon_losses.append(box_rmse.mean(dim=1))
                    horizon_losses.append(0.5 * center_rmse.mean(dim=1))
            # Match the approximate scale of the legacy sum-over-45 loss so
            # that the established KL annealing remains meaningful.
            loss_traj = 30.0 * torch.stack(horizon_losses, dim=0).mean()
            goal_box = (corners(pred_goal) - corners(target[:, -1])).square().mean(-1).sqrt()
            goal_center = (pred_goal[..., :2] - target[:, -1, :, :2]).square().mean(-1).sqrt()
            goal_cost = goal_box + 0.5 * goal_center
            loss_goal = (goal_cost.min(dim=1).values if best_of_many else
                         goal_cost.mean(dim=1)).mean()
            return loss_goal, loss_traj

        if mode not in {'legacy', 'trajectory_bom', 'independent_bom', 'legacy_traj_aux'}:
            raise ValueError(f'Unknown CVAE loss mode: {mode}')
    
        # select bom based on  goal_rmse
        goal_rmse = torch.sqrt(torch.sum((pred_goal - target[:, -1, :, :])**2, dim=-1))
        traj_step_rmse = torch.sqrt(torch.sum((pred_traj - target)**2, dim=-1))
        if late_trajectory_weight > 0:
            # Keep the same mean scale as the legacy sum, but transfer loss
            # mass from observed-near future steps to the 1.5s end.  The
            # winning hypothesis remains endpoint-consistent (legacy BoM).
            time = torch.linspace(-0.5, 0.5, traj_step_rmse.shape[1],
                                  device=traj_step_rmse.device,
                                  dtype=traj_step_rmse.dtype)
            weights = 1.0 + float(late_trajectory_weight) * time
            traj_step_rmse = traj_step_rmse * weights.view(1, -1, 1)
        traj_rmse = traj_step_rmse.sum(dim=1)
        if best_of_many:
            # A coherent trajectory candidate must win on the full trajectory,
            # not only by landing near the final box.  This matches the
            # benchmark's 1.5-second best-of-K selection.
            if mode == 'independent_bom':
                # Endpoint and complete-path errors need not be minimized by
                # the same hypothesis.  Selecting each term independently is
                # the standard best-of-many objective and, unlike legacy
                # BiTraP, lets a mode with a slightly worse endpoint still
                # receive trajectory supervision when it explains the path.
                goal_idx = torch.argmin(goal_rmse, dim=1)
                traj_idx = torch.argmin(traj_rmse, dim=1)
                loss_goal = goal_rmse[range(len(goal_idx)), goal_idx].mean()
                loss_traj = traj_rmse[range(len(traj_idx)), traj_idx].mean()
            else:
                selection_cost = traj_rmse if mode == 'trajectory_bom' else goal_rmse
                best_idx = torch.argmin(selection_cost, dim=1)
                loss_goal = goal_rmse[range(len(best_idx)), best_idx].mean()
                loss_traj = traj_rmse[range(len(best_idx)), best_idx].mean()
                if mode == 'legacy_traj_aux' and trajectory_aux_weight > 0:
                    # Retain the endpoint-consistent legacy objective as the
                    # primary loss, then softly supervise the best complete
                    # path.  This improves hypothesis coverage without
                    # allowing the trajectory winner to ignore its endpoint.
                    traj_idx = torch.argmin(traj_rmse, dim=1)
                    traj_aux = traj_rmse[range(len(traj_idx)), traj_idx].mean()
                    loss_traj = loss_traj + float(trajectory_aux_weight) * traj_aux
        else:
            loss_goal = goal_rmse.mean()
            loss_traj = traj_rmse.mean()
        
        return loss_goal, loss_traj
        
def bom_traj_loss(pred, target):
    '''
    pred: (B, T, K, dim)
    target: (B, T, dim)
    '''
    K = pred.shape[2]
    target = target.unsqueeze(2).repeat(1, 1, K, 1)
    traj_rmse = torch.sqrt(torch.sum((pred - target)**2, dim=-1)).sum(dim=1)
    best_idx = torch.argmin(traj_rmse, dim=1)
    loss_traj = traj_rmse[range(len(best_idx)), best_idx].mean()
    return loss_traj

def bbox_metric_surrogate(pred_traj, target):
    """Differentiable counterpart of JAAD's four bbox/center MSE reports.

    Predictions are normalized ``cx, cy, w, h`` boxes with shape [B,T,K,4].
    Like the evaluator, each horizon selects its own best hypothesis after
    averaging dimensions and time.  Square roots keep its scale compatible
    with the legacy CVAE L2 reconstruction terms.
    """
    target = target.unsqueeze(2)
    def corners(x):
        cx, cy, w, h = x.unbind(dim=-1)
        return torch.stack((cx - 0.5 * w, cy - 0.5 * h,
                            cx + 0.5 * w, cy + 0.5 * h), dim=-1)
    box_sq = (corners(pred_traj) - corners(target)).square().mean(dim=-1)
    center_sq = (pred_traj[..., :2] - target[..., :2]).square().mean(dim=-1)
    costs = []
    for horizon in (15, 30, pred_traj.shape[1]):
        costs.append(box_sq[:, :horizon].mean(dim=1).min(dim=1).values)
        costs.append(center_sq[:, :horizon].mean(dim=1).min(dim=1).values)
    costs.append(box_sq[:, -1].min(dim=1).values)
    costs.append(center_sq[:, -1].min(dim=1).values)
    return torch.stack([cost.clamp_min(1e-12).sqrt() for cost in costs]).mean()

def fol_rmse(x_true, x_pred):
    '''
    Params:
        x_pred: (batch, T, pred_dim) or (batch, T, K, pred_dim)
        x_true: (batch, T, pred_dim) or (batch, T, K, pred_dim)
    Returns:
        rmse: scalar, rmse = \sum_{i=1:batch_size}()
    '''

    L2_diff = torch.sqrt(torch.sum((x_pred - x_true)**2, dim=-1))#
    L2_diff = torch.sum(L2_diff, dim=-1).mean()

    return L2_diff
