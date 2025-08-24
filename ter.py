#!/usr/bin/env python
r"""
A simplified version of GFlowNet training on the HyperGrid environment, focusing on the core concepts.
This script implements Trajectory Balance (TB) training with minimal features to aid understanding.

Example usage:
python train_hypergrid_simple.py --ndim 2 --height 8 --epsilon 0.1

Key differences from the full version:
- Only implements TB loss
- No replay buffer
- No wandb integration
- Simpler architecture with shared trunks
- Basic command line options
"""

import argparse
from typing import cast

import torch
from tqdm import tqdm

from gfn.estimators import DiscretePolicyEstimator
from gfn.gflownet import TBGFlowNet
from gfn.gym import HyperGrid
from gfn.preprocessors import KHotPreprocessor
from gfn.samplers import Sampler
from GrowingTriangleSampler import GrowingTriangleSampler
from gfn.states import DiscreteStates
from gfn.utils.common import set_seed
from gfn.utils.modules import MLP
from gfn.utils.training import validate
import csv


def main(args):
    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    )
    env = HyperGrid(ndim=args.ndim, height=args.height, device=device, calculate_all_states=True, calculate_partition=True, R0=0.00001, R1 = 1, R2=3)

    # Setup the Environment.
    env = HyperGrid(ndim=args.ndim, height=args.height, device=device, calculate_all_states=True, calculate_partition=True, R0=args.R0, R1=args.R1, R2=args.R2)
    preprocessor = KHotPreprocessor(height=env.height, ndim=env.ndim)

    # Build the GFlowNet.
    module_PF = MLP(
        input_dim=preprocessor.output_dim,
        output_dim=env.n_actions,
    )
    module_PB = MLP(
        input_dim=preprocessor.output_dim,
        output_dim=env.n_actions - 1,
        trunk=module_PF.trunk,
    )
    pf_estimator = DiscretePolicyEstimator(
        module_PF, env.n_actions, preprocessor=preprocessor, is_backward=False
    )
    if args.sampler != "normal":
        sampler = GrowingTriangleSampler(pf_estimator,n_iterations=args.n_iterations, topological_type=args.sampler)

    pb_estimator = DiscretePolicyEstimator(
        module_PB, env.n_actions, preprocessor=preprocessor, is_backward=True
    )
    gflownet = TBGFlowNet(pf=pf_estimator, pb=pb_estimator, logZ=0.0)

    # Feed pf to the sampler.
    if args.sampler == "normal":
        sampler = Sampler(estimator=pf_estimator)
    else:
        sampler = GrowingTriangleSampler(pf_estimator,n_iterations=args.n_iterations, topological_type=args.sampler, growth_parameter=args.growth_parameter)

    # Move the gflownet to the GPU.
    gflownet = gflownet.to(device)

    # Policy parameters have their own LR. Log Z gets dedicated learning rate
    # (typically higher).
    optimizer = torch.optim.Adam(gflownet.pf_pb_parameters(), lr=args.lr)
    optimizer.add_param_group({"params": gflownet.logz_parameters(), "lr": args.lr_logz})

    validation_info = {"l1_dist": float("inf")}
    visited_terminating_states = env.states_from_batch_shape((0,))
    for it in (pbar := tqdm(range(args.n_iterations), dynamic_ncols=True)):
        trajectories = sampler.sample_trajectories(
            env,
            n=args.batch_size,
            save_logprobs=True,
            save_estimator_outputs=False,
            epsilon=args.epsilon,
        )
        visited_terminating_states.extend(
            cast(DiscreteStates, trajectories.terminating_states)
        )

        optimizer.zero_grad()
        loss = gflownet.loss(env, trajectories, recalculate_all_logprobs=False)
        loss.backward()
        optimizer.step()
        if (it + 1) % args.validation_interval == 0:
            validation_info, _ = validate(
                env,
                gflownet,
                args.validation_samples,
                visited_terminating_states,
            )
            str_info = f"Iter {it + 1}: "
            if "l1_dist" in validation_info:
                str_info += f"L1 distance={validation_info['l1_dist']:.8f} "
            if "n_modes" in validation_info:
                str_info += f"modes discovered={validation_info['n_modes']} "
            str_info += f"n terminating states {len(visited_terminating_states)}"
            print(str_info)

        pbar.set_postfix({"loss": loss.item()})
    # save configuration and l1_dist in a file
    # ... inside main, replacing the previous results.txt block:

        # save configuration and l1_dist in a CSV file
        with open("results.csv", "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            # collect all arg names and add l1_dist
            fieldnames = list(vars(args).keys()) + ["l1_dist"]
            writer.writerow(fieldnames)
            # collect arg values in the same order and append the L1 distance
            row = [getattr(args, k) for k in vars(args).keys()] + [validation_info.get("l1_dist", "N/A")]
            writer.writerow(row)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_cuda", action="store_true", help="Prevent CUDA usage")
    parser.add_argument(
        "--ndim", type=int, default=4, help="Number of dimensions in the environment"
    )
    parser.add_argument(
        "--height", type=int, default=16, help="Height of the environment"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for the estimators' modules",
    )
    parser.add_argument(
        "--lr_logz",
        type=float,
        default=1e-1,
        help="Learning rate for the logZ parameter",
    )
    parser.add_argument(
        "--n_iterations", type=int, default=1000, help="Number of iterations"
    )
    parser.add_argument(
        "--validation_interval", type=int, default=100, help="Validation interval"
    )
    parser.add_argument(
        "--validation_samples",
        type=int,
        default=100000,
        help="Number of validation samples to use to evaluate the probability mass function.",
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--epsilon", type=float, default=0.0, help="Epsilon for the sampler"
    )
    parser.add_argument("--sampler", type=str, default="normal", help="Sampler type (normal or growing_triangle)")
    parser.add_argument("--R0", type=float, default=0.00001, help="R0 parameter for the HyperGrid environment")
    parser.add_argument("--R1", type=float, default=1.0, help="R1 parameter for the HyperGrid environment")
    parser.add_argument("--R2", type=float, default=3.0, help="R2 parameter for the HyperGrid environment")
    parser.add_argument(
        "--n_trajectories",
        type=int,
        default=200000,
        help="Number of trajectories to sample for training",
    )
    parser.add_argument(
        "--growth_parameter", type=float, default=0.1, help="Growth parameter for the HyperGrid environment"
    )
    args = parser.parse_args()

    main(args)