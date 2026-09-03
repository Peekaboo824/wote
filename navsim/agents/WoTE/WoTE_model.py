from re import T
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import timm
import time
import math

from navsim.common.enums import StateSE2Index

import torchvision.models as models
import torch.nn.functional as F

import os
from datetime import datetime
from navsim.agents.WoTE.WoTE_targets import BoundingBox2DIndex
from navsim.agents.transfuser.transfuser_backbone import TransfuserBackbone
from navsim.agents.WoTE.WoTE_residual import ResidualDynamicsPredictor
from navsim.agents.WoTE.WoTE_kinematic_bev import (
    build_kinematic_future_bev,
    build_surrounding_agent_bev,
    relocate_ego_in_bev,
    relocate_ego_per_traj,
)
from typing import Any, List, Dict, Union

class ResNet34Backbone(nn.Module):
    def __init__(self, pretrained=False):
        super(ResNet34Backbone, self).__init__()
        # Load a pre-trained ResNet-34 model
        resnet = models.resnet34(pretrained=pretrained)
        # Remove the fully connected layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

    def forward(self, x):
        # Extract features from the last convolutional layer
        res = self.backbone(x)
        return res            
       
class WoTEModel(nn.Module):
    def __init__(self, 
                 config,
                ):
        super().__init__()

        # Define constants as variables
        STATUS_ENCODING_INPUT_DIM = 4 + 2 + 2
        hidden_dim = 256
        NUM_CLUSTERS = config.n_clusters if hasattr(config, 'n_clusters') else 256
        CLUSTER_CENTERS_FEATURE_DIM = 24

        TRANSFORMER_DIM_FEEDFORWARD = 512
        TRANSFORMER_NHEAD = 8
        TRANSFORMER_DROPOUT = 0.1
        TRANSFORMER_NUM_LAYERS = 2

        SCORE_HEAD_HIDDEN_DIM = 128
        SCORE_HEAD_OUTPUT_DIM = 1
        NUM_SCORE_HEADS = 5

        # transfuser backbone
        self._backbone = TransfuserBackbone(config)
        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)

        self._status_encoding = nn.Linear(STATUS_ENCODING_INPUT_DIM, config.tf_d_model)

        num_poses = config.trajectory_sampling.num_poses
        num_keyval = config.num_keyval if hasattr(config, 'num_keyval') else 64
        self.num_plan_queries = num_keyval
        self._keyval_embedding = nn.Embedding(
            num_keyval, config.tf_d_model
        )

        # Load offline trajectories and MLP for planning vb feature
        cluster_file = config.cluster_file_path
        self.trajectory_anchors = torch.nn.Parameter(
            torch.tensor(np.load(cluster_file)),
            requires_grad=False
        )

        self.mlp_planning_vb = nn.Sequential(
            nn.Linear(CLUSTER_CENTERS_FEATURE_DIM, SCORE_HEAD_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(SCORE_HEAD_HIDDEN_DIM, hidden_dim),
        )

        # Transformer Encoder for trajectory_anchors_feat
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=TRANSFORMER_NHEAD, 
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD, 
            dropout=TRANSFORMER_DROPOUT,
            batch_first=True
        )
        self.cluster_encoder = nn.TransformerEncoder(encoder_layer, num_layers=TRANSFORMER_NUM_LAYERS)
        
        # latent world model
        self.num_scenes = self.num_plan_queries + 1  # including the ego feat and action
        self.scene_position_embedding = nn.Embedding(self.num_scenes, hidden_dim)

        self.encode_ego_feat_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        wm_encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=TRANSFORMER_NHEAD, 
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD, 
            dropout=TRANSFORMER_DROPOUT,
            batch_first=True
        )
        self.latent_world_model = nn.TransformerEncoder(wm_encoder_layer, num_layers=TRANSFORMER_NUM_LAYERS)

        # reward conv net
        # input space = (K+1) BEV states concatenated along channels: with
        # K = num_fut_timestep the KiBEV branch feeds [B_t, B_{t+2}, B_{t+4}]
        # i.e. 3C = (K+1)*hidden_dim.  reward_cat_head additionally concatenates
        # the (K+1) per-step ego features with the single conv output, so its
        # input is (K+1+1)*hidden_dim.  Both scale automatically with the
        # config's num_fut_timestep -- only the number of future states changes,
        # never the reward model's heads.
        self.num_fut_timestep = config.num_fut_timestep if hasattr(config, 'num_fut_timestep') else 4
        self.reward_conv_net = RewardConvNet(input_channels=(self.num_fut_timestep+1) * hidden_dim, conv1_out_channels=hidden_dim, conv2_out_channels=hidden_dim)
        self.reward_cat_head = nn.Sequential(
            nn.Linear((self.num_fut_timestep + 1 + 1) * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # MLP head for scoring
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_dim, SCORE_HEAD_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(SCORE_HEAD_HIDDEN_DIM, SCORE_HEAD_OUTPUT_DIM),
        )
        self.sim_reward_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, SCORE_HEAD_HIDDEN_DIM),
                nn.ReLU(),
                nn.Linear(SCORE_HEAD_HIDDEN_DIM, SCORE_HEAD_OUTPUT_DIM),
            ) for _ in range(NUM_SCORE_HEADS)
        ])

        # agent
        self.use_agent_loss = config.use_agent_loss if hasattr(config, 'use_agent_loss') else True
        if self.use_agent_loss:
            self.agent_query_embedding = nn.Embedding(config.num_bounding_boxes, hidden_dim)
            self.agent_head = AgentHead(
                num_agents=config.num_bounding_boxes,
                d_ffn=config.tf_d_ffn,
                d_model=config.tf_d_model,
            )

            # KiBEV: per-agent CTRV motion head (forward speed, yaw rate)
            self.use_agent_motion = config.use_agent_motion if hasattr(config, 'use_agent_motion') else True
            if self.use_agent_motion:
                self.agent_motion_head = AgentMotionHead(
                    num_agents=config.num_bounding_boxes,
                    d_ffn=config.tf_d_ffn,
                    d_model=config.tf_d_model,
                    speed_max=config.motion_speed_max if hasattr(config, 'motion_speed_max') else 30.0,
                    speed_min=config.motion_speed_min if hasattr(config, 'motion_speed_min') else -30.0,
                    omega_max=config.motion_omega_max if hasattr(config, 'motion_omega_max') else 2.0,
                    omega_min=config.motion_omega_min if hasattr(config, 'motion_omega_min') else -2.0,
                )

            agent_tf_decoder_layer = nn.TransformerDecoderLayer(
                d_model=config.tf_d_model,
                nhead=config.tf_num_head,
                dim_feedforward=config.tf_d_ffn,
                dropout=config.tf_dropout,
                batch_first=True,
            )

            self.agent_tf_decoder = nn.TransformerDecoder(agent_tf_decoder_layer, config.tf_num_layers)

        # map
        self.use_map_loss = config.use_map_loss if hasattr(config, 'use_map_loss') else False
        if self.use_map_loss:
            self.bev_upsample_head = BEVUpsampleHead(config)
            self.bev_semantic_head = nn.Sequential(
                nn.Conv2d(
                    config.bev_features_channels,
                    config.bev_features_channels,
                    kernel_size=(3, 3),
                    stride=1,
                    padding=(1, 1),
                    bias=True,
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    config.bev_features_channels,
                    config.num_bev_classes,
                    kernel_size=(1, 1),
                    stride=1,
                    padding=0,
                    bias=True,
                ),
                nn.Upsample(
                    size=(config.lidar_resolution_height // 2, config.lidar_resolution_width),
                    mode="bilinear",
                    align_corners=False,
                ),
            )
        self._bev_upscale = nn.Conv2d(config.tf_d_model, 512, kernel_size=1)
        
        # future agent & map
        self.num_sampled_trajs = config.num_sampled_trajs if hasattr(config, 'num_sampled_trajs') else 1
        self.new_scene_bev_feature_pos_embed = nn.Embedding(self.num_plan_queries, hidden_dim)

        # KiBEV: learned residual dynamics predictor for the future BEV feature
        self.use_residual_bev = config.use_residual_bev if hasattr(config, 'use_residual_bev') else False
        self.use_planning_feedback = getattr(config, "use_planning_feedback", False)
        self.feedback_detach_agent_geometry = getattr(
            config, "feedback_detach_agent_geometry", True
        )
        self._kibev_diag = {"kin_std": [], "res_std": [], "fut_std": []}  # per-forward diagnostics
        self.future_idx = config.future_idx if hasattr(config, 'future_idx') else 11
        self.slice_indices = config.slice_indices if hasattr(config, 'slice_indices') else [3]
        self.trajectory_sampling = config.trajectory_sampling
        self.residual_predictor = ResidualDynamicsPredictor(
            in_channels=hidden_dim,
            latent_dim=config.residual_latent_dim if hasattr(config, 'residual_latent_dim') else 0,
            hidden=config.residual_hidden_dim if hasattr(config, 'residual_hidden_dim') else 256,
        )

        # offset
        offset_tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self.offset_tf_decoder = nn.TransformerDecoder(offset_tf_decoder_layer, config.tf_num_layers)
        self.offset_head = TrajectoryOffsetHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )
        self.offset_score_head = nn.Sequential(
            nn.Linear(hidden_dim, SCORE_HEAD_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(SCORE_HEAD_HIDDEN_DIM, SCORE_HEAD_OUTPUT_DIM),
        )
        self.reward_weights = config.reward_weights if hasattr(config, 'reward_weights') else [0.1, 0.5, 0.5, 1.0]  

    def encode_traj_into_ego_feat(self, ego_status_feat: torch.Tensor, init_trajectory_anchor: torch.Tensor, batch_size: int):
        """
        Encode trajectory into ego feature by processing cluster centers and concatenating features.

        Args:
            ego_status_feat (torch.Tensor): Ego status features.
            init_trajectory_anchor (torch.Tensor): Initial cluster centers.
            batch_size (int): Batch size.

        Returns:
            ego_feat_fixed_anchor_WoTE (torch.Tensor): Concatenated ego and trajectory features.
            num_traj (int): Number of trajectories.
        """
        trajectory_anchors_feat, num_traj = self._get_trajectory_anchors_feat(init_trajectory_anchor, batch_size)
        ego_feat_encoded = self._concatenate_ego_and_traj_features(ego_status_feat, trajectory_anchors_feat)
        return ego_feat_encoded, num_traj

    # def extract_trajectory_feature(self, features: Dict[str, torch.Tensor], targets=None) -> Dict[str, Any]:
    #     """
    #     Part 1: extract_trajectory_feature
    #     Perform feature extraction, trajectory center processing, optional offset prediction, etc.
    #     """
    #     results = {}

    #     # Extract input features
    #     camera_feature = features["camera_feature"]
    #     lidar_feature = features["lidar_feature"]
    #     status_feature = features["status_feature"]

    #     # Get batch size
    #     batch_size = status_feature.shape[0]

    #     # Process backbone and BEV features
    #     backbone_bev_feature, flatten_bev_feature = self._process_backbone_features(
    #         camera_feature, lidar_feature
    #     )

    #     # Get ego status features
    #     ego_status_feat = self._get_ego_status_feature(status_feature)

    #     # Get cluster center features
    #     init_trajectory_anchor = self.trajectory_anchors.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    #     ego_feat_fixed_anchor_WoTE, num_traj = self.encode_traj_into_ego_feat(ego_status_feat, init_trajectory_anchor, batch_size)

    #     # Optional offset prediction
    #     offset_dict = self._predict_offset(ego_feat_fixed_anchor_WoTE, flatten_bev_feature)
    #     results.update(offset_dict)
        
    #     # Optional losses
    #     if self.use_agent_loss:
    #         agents, agents_query = self._process_agent(batch_size, flatten_bev_feature) #flatten_bev_feature.shape torch.Size([32, 32, 256])
    #         results.update(agents)
    #     if self.use_map_loss:
    #         bev_semantic_map, upsampled_bev_feature = self._process_map(flatten_bev_feature, batch_size)
    #         results["bev_semantic_map"] = bev_semantic_map

    #     if self.is_eval:
    #         trajectory_offset = offset_dict["trajectory_offset"]
    #         trajectory_offset_rewards = offset_dict["trajectory_offset_rewards"]
    #         offseted_trajectory_anchors = init_trajectory_anchor + trajectory_offset
    #         ego_feat_for_reward_network, _ = self.encode_traj_into_ego_feat(ego_status_feat, offseted_trajectory_anchors, batch_size)
    #         # KiBEV: in eval the world model is conditioned on the refined
    #         # (offseted) trajectories, so the ego future pose comes from those.
    #         trajectories_used = offseted_trajectory_anchors
    #     else:
    #         # training
    #         ego_feat_for_reward_network = ego_feat_fixed_anchor_WoTE
    #         trajectories_used = init_trajectory_anchor

    #     # KiBEV: the ego future pose for each candidate comes directly from the
    #     # trajectory actually conditioning the world model (refined in eval,
    #     # anchor in train) - NOT from a CTRV of the ego itself.
    #     frame_interval = self.future_idx - self.slice_indices[0] - 1
    #     ego_fut_poses = trajectories_used[:, frame_interval, :3].contiguous()  # [B, num_traj, 3]

    #     # Return intermediate results for subsequent stages
    #     trajectory_outputs = {
    #         "results": results,  # May include offset_dict and other intermediate results
    #         "batch_size": batch_size,
    #         "num_traj": num_traj,
    #         "flatten_bev_feature": flatten_bev_feature,
    #         "ego_feat": ego_feat_for_reward_network,
    #         "ego_fut_poses": ego_fut_poses,
    #         # KiBEV: full per-step candidate poses [B, num_traj, num_poses, 3],
    #         # used to build the per-timestep kinematic future BEV anchor.
    #         "trajectories_used": trajectories_used,
    #     }
    #     return trajectory_outputs
    
    def extract_trajectory_feature(self, features, targets=None):
        results = {}

        camera_feature = features["camera_feature"]
        lidar_feature = features["lidar_feature"]
        status_feature = features["status_feature"]
        batch_size = status_feature.shape[0]

        _, flatten_bev_feature = self._process_backbone_features(
            camera_feature, lidar_feature
        )
        ego_status_feat = self._get_ego_status_feature(status_feature)

        init_trajectory_anchor = self.trajectory_anchors.unsqueeze(0).repeat(
            batch_size, 1, 1, 1
        )
        ego_feat_fixed_anchor_WoTE, num_traj = self.encode_traj_into_ego_feat(
            ego_status_feat, init_trajectory_anchor, batch_size
        )

        offset_dict = self._predict_offset(
            ego_feat_fixed_anchor_WoTE, flatten_bev_feature
        )
        results.update(offset_dict)

        # Always construct refined trajectories.  The ORIGINAL WoTE reward branch
        # still uses fixed anchors in training and refined anchors in evaluation.
        refined_trajectories = (
            init_trajectory_anchor + offset_dict["trajectory_offset"]
        )

        if self.use_agent_loss:
            agents, _ = self._process_agent(batch_size, flatten_bev_feature)
            results.update(agents)

        if self.use_map_loss:
            bev_semantic_map, _ = self._process_map(
                flatten_bev_feature, batch_size
            )
            results["bev_semantic_map"] = bev_semantic_map

        if self.is_eval:
            ego_feat_for_reward_network, _ = self.encode_traj_into_ego_feat(
                ego_status_feat, refined_trajectories, batch_size
            )
            trajectories_used = refined_trajectories
        else:
            # Preserve the official WoTE training path.
            ego_feat_for_reward_network = ego_feat_fixed_anchor_WoTE
            trajectories_used = init_trajectory_anchor

        frame_interval = self.future_idx - self.slice_indices[0] - 1
        ego_fut_poses = trajectories_used[:, :, frame_interval, :3].contiguous()

        return {
            "results": results,
            "batch_size": batch_size,
            "num_traj": num_traj,
            "flatten_bev_feature": flatten_bev_feature,
            "ego_feat": ego_feat_for_reward_network,
            "ego_fut_poses": ego_fut_poses,
            "trajectories_used": trajectories_used,

            # Only used by the auxiliary feedback branch.
            "ego_status_feat": ego_status_feat,
            "init_trajectory_anchors": init_trajectory_anchor,
            "refined_trajectories": refined_trajectories,
        }


    def extract_reward_feature(self, trajectory_outputs, targets) -> Dict[str, torch.Tensor]:
        # Retrieve necessary variables from the previous intermediate results
        results = trajectory_outputs["results"]
        batch_size = trajectory_outputs["batch_size"]
        num_traj = trajectory_outputs["num_traj"]
        flatten_bev_feature = trajectory_outputs["flatten_bev_feature"]
        ego_feat = trajectory_outputs["ego_feat"]
        ego_fut_poses = trajectory_outputs.get("ego_fut_poses", None)

        # Inject ego features into the BEV map
        flatten_bev_feature_multi_trajs = flatten_bev_feature.unsqueeze(1).repeat(
            1, num_traj, 1, 1
        )  # [batch_size, num_traj, H*W, C]
        flatten_bev_feature_multi_trajs = self._inject_cur_ego_into_bev(
            flatten_bev_feature_multi_trajs, ego_feat, num_traj
        )

        # Fold to [B*num_traj, num_plan_queries, C] / [B*num_traj, 1, C]
        ego_feat = ego_feat.reshape(batch_size * num_traj, 1, -1)
        flatten_bev_feature_multi_trajs = flatten_bev_feature_multi_trajs.reshape(
            batch_size * num_traj, self.num_plan_queries, -1
        )

        # KiBEV: the residual world model replaces the neural latent world model.
        # The ``forward`` path is split at the top so that, when ``use_residual_bev``
        # is set, ``self.latent_world_model`` (and ``_latent_world_model_processing``)
        # are NEVER executed.  Instead a per-timestep kinematic anchor (surrounding
        # agents via CTRV + ego relocated to the *evaluated* candidate pose) is
        # combined with a learned residual, yielding one future BEV per future step.
        # The same KiBEV future states feed BOTH the reward model (``bev_feat_list`` /
        # ``ego_feat_list``) and the future semantic decoder, so the world-model
        # output is no longer duplicated across the two consumers.
        use_residual_bev = getattr(self, "use_residual_bev", False)
        if use_residual_bev:
            ego_feat_list, bev_feat_list, combined_future_bev = self._build_kibev_future_states(
                cur_bev_p=flatten_bev_feature_multi_trajs,
                ego_feat_p=ego_feat,
                results=results,
                batch_size=batch_size,
                num_traj=num_traj,
                trajectory_outputs=trajectory_outputs,
            )
        else:
            # Legacy neural latent world-model branch (latent_world_model executes).
            num_iterations = self.num_fut_timestep
            interval = 8 // num_iterations

            fut_ego_feat = ego_feat
            ego_feat_list = [fut_ego_feat]

            fut_flatten_bev_feature_multi_trajs = flatten_bev_feature_multi_trajs
            bev_feat_list = [fut_flatten_bev_feature_multi_trajs]

            for i in range(num_iterations):
                fut_ego_feat, fut_flatten_bev_feature_multi_trajs = self._latent_world_model_processing(
                    fut_flatten_bev_feature_multi_trajs, fut_ego_feat, batch_size, num_traj
                )
                fut_flatten_bev_feature_multi_trajs = self._inject_fut_ego_into_bev(
                    fut_flatten_bev_feature_multi_trajs,
                    fut_ego_feat,
                    num_traj,
                    fut_idx=(i + 1) * interval
                )
                ego_feat_list.append(fut_ego_feat)
                bev_feat_list.append(fut_flatten_bev_feature_multi_trajs)

            combined_future_bev = bev_feat_list[-1]

        # Compute reward features (KiBEV + legacy feed the identical structure)
        reward_feature = self._compute_reward_feature(
            ego_feat_list,
            bev_feat_list,
            batch_size,
            num_traj,
        )
        results["reward_feature"] = reward_feature

        if targets is not None:
            # Prepare future BEV features: in KiBEV mode ``combined_future_bev`` is
            # the last KiBEV future state (same tensor that produced the reward's
            # ``bev_feat_list``), so future semantic supervision and trajectory
            # reward evaluation share one world-model output.
            sampled_fut_flatten_bev_feature_multi_trajs = self._sample_future_bev_feature(
                combined_future_bev,
                batch_size,
                num_traj,
                targets=targets
            )
            fut_bev_semantic_map = self._process_future_map(
                sampled_fut_flatten_bev_feature_multi_trajs,
                batch_size
            )
            results["fut_bev_semantic_map"] = fut_bev_semantic_map

        return results

    def process_trajectory_and_reward(self, features: Dict[str, torch.Tensor], targets=None) -> Dict[str, torch.Tensor]:
        trajectory_outputs = self.extract_trajectory_feature(features, targets)
        final_results = self.extract_reward_feature(trajectory_outputs, targets)
        return final_results

    def _predict_offset(self, ego_feat: torch.Tensor, flatten_bev_feature: torch.Tensor) -> torch.Tensor:
        """
        Predict the offset for the cluster centers.
        """
        offset_dict = {}
        ego_feat = ego_feat.squeeze(2)  # [batch_size, num_traj, C]
        ego_feat = self.offset_tf_decoder(ego_feat, flatten_bev_feature) # [batch_size, num_traj, C]
        trajectory_offset = self.offset_head(ego_feat)
        trajectory_offset_rewards = self.offset_score_head(ego_feat).squeeze(-1)  # [batch_size, num_traj]
        trajectory_offset_rewards = torch.softmax(trajectory_offset_rewards, dim=-1)
        offset_dict["trajectory_offset"] = trajectory_offset
        offset_dict["trajectory_offset_rewards"] = trajectory_offset_rewards
        return offset_dict

    def _process_backbone_features(self, camera_feature: torch.Tensor, lidar_feature: torch.Tensor):
        """
        Process the backbone network and extract BEV features.
        """
        _, backbone_bev_feature, _ = self._backbone(camera_feature, lidar_feature)
        bev_feature = self._bev_downscale(backbone_bev_feature).flatten(-2, -1).permute(0, 2, 1)
        flatten_bev_feature = bev_feature + self._keyval_embedding.weight[None, :, :]
        return backbone_bev_feature, flatten_bev_feature

    def _get_ego_status_feature(self, status_feature: torch.Tensor) -> torch.Tensor:
        """
        Obtain the encoded ego vehicle status features.
        """
        status_encoding = self._status_encoding(status_feature)  # [batch_size, C]
        ego_status_feat = status_encoding[:, None, :]  # [batch_size, 1, C]
        return ego_status_feat

    def _get_trajectory_anchors_feat(self, trajectory_anchors, batch_size: int):
        """
        Get the features of the cluster centers and expand them to the batch size.
        """
        num_traj = trajectory_anchors.shape[1]
        device = trajectory_anchors.device
        init_traj = trajectory_anchors.reshape(batch_size, num_traj, -1).to(device)  # [bz, num_traj, D]
        trajectory_anchors_feat = self.mlp_planning_vb(init_traj)  # [bz, num_traj, hidden_dim]
        trajectory_anchors_feat = self.cluster_encoder(trajectory_anchors_feat)  # [bz, num_traj, encoded_dim]
        return trajectory_anchors_feat, num_traj

    def _concatenate_ego_and_traj_features(self, ego_status_feat: torch.Tensor, trajectory_anchors_feat: torch.Tensor) -> torch.Tensor:
        """
        Concatenate ego features with trajectory features and encode.
        """
        # Repeat ego_status_feat to match the number of trajectories
        ego_status_feat = ego_status_feat.repeat(1, trajectory_anchors_feat.shape[1], 1)  # [batch_size, num_traj, C]
        # Concatenate
        ego_feat = torch.cat([ego_status_feat, trajectory_anchors_feat], dim=-1)  # [batch_size, num_traj, C + encoded_dim]
        # Encode
        ego_feat = self.encode_ego_feat_mlp(ego_feat)  # [batch_size, num_traj, C']
        ego_feat = ego_feat.unsqueeze(-2)  # [batch_size, num_traj, 1, C']
        return ego_feat

    def _inject_cur_ego_into_bev(self, scene_bev_feature: torch.Tensor, ego_feat: torch.Tensor, num_traj: int, h = 8, w = 8) -> torch.Tensor:
        """
        Inject the ego feature into the BEV map.
        """
        bz = scene_bev_feature.shape[0]
        scene_bev_feature = scene_bev_feature.permute(0, 1, 3, 2).reshape(bz*num_traj, -1, h, w)  # [batch_size, num_traj, C, H*W]
        ego_feat = ego_feat.squeeze(2).reshape(bz*num_traj, -1)  # [batch_size*num_traj, C]
         # [batch_size*num_traj, 2]
        coors = torch.zeros(bz*num_traj, 2).to(ego_feat.device)
        scene_bev_feature = self.inject_ego_feat_to_bev_map(scene_bev_feature, ego_feat, coors)
        scene_bev_feature = scene_bev_feature.view(bz, num_traj, -1, h * w)  # [batch_size, num_traj, C, H*W]
        scene_bev_feature = scene_bev_feature.permute(0, 1, 3, 2)  # [batch_size, num_traj, H*W, C]
        return scene_bev_feature
    
    def _inject_fut_ego_into_bev(self, scene_bev_feature: torch.Tensor, ego_feat: torch.Tensor, num_traj: int, fut_idx = 8, h = 8, w = 8) -> torch.Tensor:
        """
        Inject the ego feature into the BEV map.
        """
        bz = int(scene_bev_feature.shape[0] // num_traj)
        scene_bev_feature = scene_bev_feature.permute(0, 2, 1).reshape(bz*num_traj, -1, h, w)  # [batch_size, num_traj, C, H*W]
        ego_feat = ego_feat.squeeze(2).reshape(bz*num_traj, -1)  # [batch_size*num_traj, C]
         # [batch_size*num_traj, 2]
        # coors = torch.zeros(bz*num_traj, 2).to(ego_feat.device)
        coors = self.trajectory_anchors[:, fut_idx-1, :2].to(ego_feat.device).unsqueeze(0).repeat(bz, 1, 1).reshape(bz*num_traj, -1)

        scene_bev_feature = self.inject_ego_feat_to_bev_map(scene_bev_feature, ego_feat, coors)
        scene_bev_feature = scene_bev_feature.view(bz*num_traj, -1, h * w)  # [batch_size, num_traj, C, H*W]
        scene_bev_feature = scene_bev_feature.permute(0, 2, 1)  # [batch_size*num_traj, H*W, C]
        return scene_bev_feature

    def _build_kibev_future_states(
        self,
        cur_bev_p: torch.Tensor,
        ego_feat_p: torch.Tensor,
        results: Dict[str, torch.Tensor],
        batch_size: int,
        num_traj: int,
        trajectory_outputs: Dict[str, Any],
    ):
        """
        KiBEV future-state roll-out: the residual world model that REPLACES the
        neural latent world model when ``use_residual_bev`` is set.

        For each future step ``k = 1..K`` (``K = num_fut_timestep``) and each
        candidate trajectory ``i`` it builds

            B_hat_{t+k}^i = B_{t+k}^{kin,i} + Delta B_{t+k}^i
            Delta B_{t+k}^i = R_theta(B_prev^i, B_{t+k}^{kin,i}, a^i)

        where the kinematic anchor ``B_{t+k}^{kin,i}`` propagates the surrounding
        agents with their predicted CTRV motion (computed once at the batch level,
        shared across all candidates) and relocates the ego token to the
        *currently-evaluated* candidate trajectory's future pose.  The residual is
        conditioned on the trajectory embedding ``a^i = TE(tau^i)`` (``ego_feat_p``).

        The future steps are aligned with the legacy neural world-model spacing:
        with an 8-step trajectory anchor (``interval_length = 0.5``) and
        ``K = num_fut_timestep`` steps, ``interval = 8 // K`` and step ``k`` uses
        pose index ``p = k*interval - 1``.  With the default ``K = 2`` that lands
        on poses 3 (2.0 s) and 7 (4.0 s); the last step always lands on pose 7
        (4.0 s), matching the ``fut_bev_semantic_map`` target regardless of how
        many future states are requested (``K`` must evenly divide 8).

        The function returns ``(K+1)``-length BEV/ego feature lists with shapes
        identical to the legacy neural world-model branch:

            * ego_feat_list : ``[(B*num_traj, 1, C)] * (K+1)``
            * bev_feat_list : ``[(B*num_traj, 64, C)] * (K+1)``
                (entry 0 = current BEV, entry k = B_hat_{t+k}, k = 1..K)

        and ``combined_future_bev`` (== ``bev_feat_list[-1]``), the last future
        state, which is what the future semantic decoder consumes.  Because the
        reward model and the future decoder both read these same KiBEV states, the
        world-model output is shared, not duplicated.

        ``B_prev^k`` is the current-frame static BEV for every step (``clear_origin``
        is handled inside the anchor relocation), keeping the residual a per-step
        correction over the static world rather than an autoregressive loop.
        The ego token in ``bev_feat_list[0]`` sits at the grid centre (current
        frame); each relocated anchor clears it before splatting at the future pose,
        so the residual learns the dynamic correction on top.
        """
        K = self.num_fut_timestep
        bsz = cur_bev_p.shape[0]  # B * num_traj

        cur_bev_img = cur_bev_p.reshape(bsz, 8, 8, -1).permute(0, 3, 1, 2).contiguous()  # [B*num_traj, C, 8, 8]

        # ego/action sequence for the reward model: the trajectory embedding a^i,
        # repeated for every future step (it encodes the whole candidate path, so it
        # is the same token at each time step).
        latent = ego_feat_p.reshape(bsz, -1)                              # [B*num_traj, C]
        ego_feat = ego_feat_p.reshape(bsz, 1, -1)                         # [B*num_traj, 1, C]
        ego_feat_list = [ego_feat] * (K + 1)

        # current-ego-frame BEV feature, entry 0 of the reward model's BEV list
        bev_feat_list = [cur_bev_p]

        # per-step candidate ego poses in the current ego frame
        # trajectories_used: (B, num_traj, num_poses, 3)
        trajectories_used = trajectory_outputs.get("trajectories_used", None)
        if trajectories_used is None:
            # fallback (tests / direct calls): use the fixed sampled-traj anchors,
            # broadcast to the batch size.
            if self.trajectory_anchors.dim() == 3:
                trajectories_used = self.trajectory_anchors.unsqueeze(0).repeat(
                    batch_size, 1, 1, 1
                )  # (B, num_traj, num_poses, 3)
            else:
                trajectories_used = self.trajectory_anchors.unsqueeze(0).repeat(
                    batch_size, 1, 1
                ).unsqueeze(-2)

        # surrounding agents (shared across the trajectory set)
        agent_states = results.get("agent_states", None)            # [B, num_agents, 5]
        agent_motion = results.get("agent_motion_states", None)     # [B, num_agents, 2]
        agent_conf = None
        if "agent_labels" in results:
            agent_conf = results["agent_labels"].float().sigmoid()  # [B, num_agents] soft weight

        # canonical batch-level BEV for the trajectory-independent world transition
        if agent_states is not None and agent_motion is not None:
            shared_bev_img = cur_bev_img.reshape(batch_size, num_traj, -1, 8, 8)[:, 0].contiguous()  # [B, C, 8, 8]

        interval_length = self.trajectory_sampling.interval_length
        # Legacy world-model step spacing: ``interval = 8 // num_fut_timestep``,
        # ``fut_idx = k * interval``, pose index ``p = fut_idx - 1 = k*interval - 1``.
        # With K = 2 (default) that is poses 3 and 7 -> CTRV horizons 2.0s and 4.0s.
        # The final step always lands at pose ``frame_interval`` (7 -> 4.0 s), so
        # the CTRV horizon stays aligned with the ``fut_bev_semantic_map`` target
        # regardless of how many future states are requested.
        traj_interval = 8 // K
        for k in range(1, K + 1):
            p = k * traj_interval - 1  # pose index into the 8-pose trajectory anchor
            # CTRV horizon for surrounding agents this step.  Pose ``p`` lives at
            # ``(p + 1) * interval_length``, so the final step (p = frame_interval)
            # gives ``(frame_interval + 1) * interval_length`` = 4.0 s, exactly the
            # horizon the physics anchor must hit to stay aligned with the semantic
            # target.
            traj_time = (p + 1) * interval_length

            # kinematic anchor for this step
            step_ego_poses = self._step_ego_poses(trajectories_used, p, batch_size, num_traj)
            if agent_states is not None and agent_motion is not None:
                world_transition = build_surrounding_agent_bev(
                    shared_bev_img,
                    agent_states,
                    agent_motion,
                    time_offset=traj_time,
                    agent_conf=agent_conf,
                )  # [B, C, 8, 8]
                # per-trajectory ego relocation to the candidate's future pose
                kin_bev = relocate_ego_per_traj(
                    world_transition.unsqueeze(1).expand(-1, num_traj, -1, -1, -1),
                    latent,
                    step_ego_poses,
                )  # [B, num_traj, C, 8, 8]
                kin_bev = kin_bev.reshape(bsz, -1, 8, 8)  # [B*num_traj, C, 8, 8]
            else:
                kin_bev = relocate_ego_in_bev(
                    cur_bev_img,
                    latent,
                    step_ego_poses,
                    clear_origin=True,
                )  # [B*num_traj, C, 8, 8]

            # residual dynamics conditioned on the trajectory embedding a^i
            bev_residual = self.residual_predictor(cur_bev_img, kin_bev, latent)
            combined = kin_bev + bev_residual                          # [B*num_traj, C, 8, 8]
            combined = combined.permute(0, 2, 3, 1).reshape(bsz, self.num_plan_queries, -1)  # [B*num_traj, 64, C]
            bev_feat_list.append(combined)
            last_combined = combined

            # KiBEV diagnostics: per-horizon, over-trajectory dispersion.
            # kin/comb are [B*num_traj, ...] with the traj dim folded into the
            # first axis; reshape to [B, num_traj, ...] and std over dim=1.
            if not self.is_eval:
                try:
                    kb = kin_bev.detach().reshape(batch_size, num_traj, -1)   # [B, T, prod(rest)]
                    rb = bev_residual.detach().reshape(batch_size, num_traj, -1)
                    cb = combined.detach().reshape(batch_size, num_traj, -1)
                    if not (torch.isfinite(cb).all() and torch.isfinite(rb).all()):
                        self._kibev_diag["main_nonfinite"] = True
                    self._kibev_diag.setdefault("kin_std", []).append(kb.std(dim=1).mean().item())
                    self._kibev_diag.setdefault("res_std", []).append(rb.std(dim=1).mean().item())
                    self._kibev_diag.setdefault("fut_std", []).append(cb.std(dim=1).mean().item())
                except Exception:
                    pass

        return ego_feat_list, bev_feat_list, last_combined

    @staticmethod
    def _step_ego_poses(trajectories_used, index: int, batch_size: int, num_traj: int) -> torch.Tensor:
        """
        Extract the pose at anchor ``index`` (a pose index into the 8-step
        trajectory anchor, not a future-step number) for every candidate
        trajectory, as a flat ``(B*num_traj, 3)`` ``(x, y, heading)`` tensor in
        the current ego frame.
        """
        poses_used = trajectories_used  # (B, num_traj, num_poses, 3)
        step = poses_used[:, :, index, :]  # (B, num_traj, 3)
        return step.reshape(batch_size * num_traj, 3)

    def _latent_world_model_processing(self, flatten_bev_feature_multi_trajs: torch.Tensor, ego_feat: torch.Tensor, batch_size: int, num_traj: int) -> torch.Tensor:
        """
        Process features through the latent world model.
        """
        # Concatenate ego_feat and flatten_bev_feature_multi_trajs
        # Assume concatenation along the feature dimension
        scene_feature = torch.cat([ego_feat, flatten_bev_feature_multi_trajs], dim=1)  # [batch_size, num_traj, 1 + 32, C]
        
        # Add positional embedding
        scene_position_embedding = self.scene_position_embedding.weight[None,  :, :].repeat(batch_size * num_traj, 1, 1)  # [batch_size * num_traj, 1 + 32, embedding_dim]

        scene_feature = scene_feature + scene_position_embedding
        
        # Reshape to fit the latent world model
        fut_scene_feature = self.latent_world_model(scene_feature)  # [batch_size*num_traj, C_new, H'*W']
        fut_ego_feat = fut_scene_feature[:, 0:1]
        fut_flatten_bev_feature_multi_trajs = fut_scene_feature[:, 1:]
        return fut_ego_feat, fut_flatten_bev_feature_multi_trajs

    def _compute_reward_feature(self, fut_ego_feat_list, fut_flatten_bev_feature_multi_trajs_list, batch_size, num_traj, h=8, w=8) -> torch.Tensor:
        """
        Compute the scoring features.
        """
        bev_feat_list = []
        for bev_feat in  fut_flatten_bev_feature_multi_trajs_list:
            bev_feat = bev_feat.view(batch_size * num_traj, h, w, -1) 
            bev_feat_list.append(bev_feat)
        all_bev_feature = torch.cat(bev_feat_list, dim=-1)  # [batch_size*num_traj, H, W, C1 + C2]
        all_bev_feature = all_bev_feature.permute(0, 3, 1, 2)  # [batch_size*num_traj, C1 + C2, H, W]
        
        # Apply convolution network
        reward_conv_output = self.reward_conv_net(all_bev_feature).squeeze(-1).permute(0, 2, 1)  # [batch_size*num_traj, 1, C_conv]
        
        # Prepare scoring features
        cat_reward_feature = torch.cat(fut_ego_feat_list + [reward_conv_output], dim=1)  # [batch_size*num_traj, 3, C_total]
        cat_reward_feature = cat_reward_feature.reshape(batch_size * num_traj, -1)  # [batch_size*num_traj, 3*C_total]
        
        # Apply scoring head
        reward_feature = self.reward_cat_head(cat_reward_feature)  # [batch_size*num_traj, 256]
        reward_feature = reward_feature.view(batch_size, num_traj, -1)  # [batch_size, num_traj, 256]
        return reward_feature

    def _process_agent(self, batch_size: int, scene_bev_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Process agent.
        """
        agent_query = self.agent_query_embedding.weight[None, :, :].repeat(batch_size, 1, 1)  # [batch_size, num_agents, hidden_dim]
        agent_query_out = self.agent_tf_decoder(agent_query, scene_bev_feature)  # [batch_size, num_agents, hidden_dim]
        agents = self.agent_head(agent_query_out)  # dict containing 'agent_states' and 'agent_labels'

        # KiBEV: per-agent motion prediction (forward speed, yaw rate)
        if getattr(self, "use_agent_motion", False):
            agents["agent_motion_states"] = self.agent_motion_head(agent_query_out)  # [batch_size, num_agents, 2]

        return agents, agent_query_out

    def _process_map(self, flatten_bev_feature: torch.Tensor, batch_size, h=8, w=8) -> torch.Tensor:
        """
        Process map.
        """
        # Adjust dimensions
        # flatten_bev_feature = flatten_bev_feature.mean(dim=1)  # [batch_size, H*W, C]
        flatten_bev_feature = flatten_bev_feature.permute(0, 2, 1)  # [batch_size, C, H*W]
        bz, C, num_plan_queries = flatten_bev_feature.shape
        flatten_bev_feature = flatten_bev_feature.reshape(bz, C, h, w)  # [batch_size, C, H, W]
        flatten_bev_feature = self._bev_upscale(flatten_bev_feature)  # [batch_size, 2* C, H, W]

        upsampled_bev_feature = self.bev_upsample_head(flatten_bev_feature)  # [batch_size, C, H', W']
        bev_semantic_map = self.bev_semantic_head(upsampled_bev_feature)  # [batch_size, num_classes, H', W']
        return bev_semantic_map, upsampled_bev_feature

    def _sample_future_bev_feature(self, fut_scene_feature: torch.Tensor, batch_size: int, num_traj: int, targets) -> torch.Tensor:
        """
        Prepare future BEV features.
        """
        new_scene_bev_feature_pos_embed = self.new_scene_bev_feature_pos_embed.weight[None, :, :].repeat(batch_size * self.num_sampled_trajs, 1, 1)  # [batch_size*num_sampled_trajs, num_plan_queries, embedding_dim]
        new_scene_bev_feature = fut_scene_feature.view(batch_size, num_traj, self.num_plan_queries, -1)  # [batch_size, num_traj, num_plan_queries, C_new]
        B, T, H, W = new_scene_bev_feature.shape  # B=2, T=256, H=64, W=256
        sampled_trajs_index = targets['sampled_trajs_index']
        K = sampled_trajs_index.shape[1]  # K=3
        batch_indices = torch.arange(B, device=sampled_trajs_index.device).unsqueeze(1).repeat(1, K)  # shape: [B, K]
        selected_features = new_scene_bev_feature[batch_indices, sampled_trajs_index]  # shape: [B, K, H, W]
        new_scene_bev_feature = selected_features.view(batch_size * self.num_sampled_trajs, self.num_plan_queries, -1)  # [batch_size*num_sampled_trajs, num_plan_queries, C_new]
        new_scene_bev_feature_with_pos = new_scene_bev_feature + new_scene_bev_feature_pos_embed  # [batch_size*num_sampled_trajs, num_plan_queries, C_new]
        return new_scene_bev_feature_with_pos

    def _process_future_agents(self, new_scene_bev_feature_with_pos: torch.Tensor, batch_size: int) -> Dict[str, torch.Tensor]:
        """
        Process future agent features.
        """
        fut_agent_query = self.fut_agent_query_embedding.weight[None, :, :].repeat(batch_size * self.num_sampled_trajs, 1, 1)  # [batch_size*num_sampled_trajs, num_agents, hidden_dim]
        fut_agent_query_out = self.fut_agent_tf_decoder(fut_agent_query, new_scene_bev_feature_with_pos)  # [batch_size*num_sampled_trajs, num_agents, hidden_dim]
        fut_agents_dict = self.fut_agent_head(fut_agent_query_out)  # dict containing 'agent_states' and 'agent_labels'
        fut_agents_dict = {
            'fut_agent_states': fut_agents_dict.pop('agent_states'),
            'fut_agent_labels': fut_agents_dict.pop('agent_labels')
        }
        return fut_agents_dict

    def _process_future_map(self, new_scene_bev_feature_with_pos: torch.Tensor, batch_size: int, h=8, w=8) -> torch.Tensor:
        """
        Process future BEV semantic map.
        """
        # Adjust dimensions
        fut_bev_feature = new_scene_bev_feature_with_pos.permute(0, 2, 1)  # [batch_size*num_sampled_trajs, C_new, num_plan_queries]
        fut_bev_feature = fut_bev_feature.reshape(batch_size * self.num_sampled_trajs, -1, h, w)  # [batch_size*num_sampled_trajs, C_new, 4, 8]
        fut_bev_feature = self._bev_upscale(fut_bev_feature)  # [batch_size*num_sampled_trajs, C_upscaled, H', W']
        upsampled_fut_bev_feature = self.bev_upsample_head(fut_bev_feature)  # [batch_size*num_sampled_trajs, C_upscaled, H'', W'']
        fut_bev_semantic_map = self.bev_semantic_head(upsampled_fut_bev_feature)  # [batch_size*num_sampled_trajs, num_classes, H'', W'']
        return fut_bev_semantic_map
    
    def inject_ego_feat_to_bev_map(self, bev_map, new_features, delta_x_y, H=8, W=8):
        """`
        Add a new feature vector in batch to the corresponding location in the BEV feature map, affecting the four pixels around each position.

        Parameters:
        - bev_map (torch.Tensor): BEV feature map with shape (B, C, H, W)
        - delta_x_y (torch.Tensor): x and y coordinates in the ego coordinate system, shape (B, 2)
        - new_features (torch.Tensor): Feature vectors to be added, shape (B, C)
        - H (int): Height (in pixels) of the BEV feature map
        - W (int): Width (in pixels) of the BEV feature map

        Returns:
        - updated_bev_map (torch.Tensor): Updated BEV feature map, shape (B, C, H, W)
        """
        B, C, H_map, W_map = bev_map.shape
        assert H_map == H and W_map == W, f"BEV map dimensions must be ({H}, {W}), but got ({H_map}, {W_map})"
        assert new_features.shape == (B, C), "new_features must have shape (B, C)"

        device = bev_map.device
        dtype = bev_map.dtype

        delta_x, delta_y = delta_x_y[:, 0], delta_x_y[:, 1]
        # Calculate the pixel-to-meter ratio
        pixel_per_meter_x = H / 32.0  # 32 meters covered by H pixels
        pixel_per_meter_y = W / 64.0  # 64 meters covered by W pixels

        # Convert ego coordinates to floating point pixel indices
        h_idx = delta_x * pixel_per_meter_x  # (B,)
        w_idx = delta_y * pixel_per_meter_y + (W / 2.0)  # Origin at (0, W/2)

        # Get four nearby integer pixel indices
        h0 = torch.floor(h_idx).long()  # (B,)
        w0 = torch.floor(w_idx).long()  # (B,)
        h1 = h0 + 1
        w1 = w0 + 1

        # Compute distance weights
        dh = h_idx - h0.float()  # (B,)
        dw = w_idx - w0.float()  # (B,)

        w00 = (1 - dh) * (1 - dw)  # (B,)
        w01 = (1 - dh) * dw
        w10 = dh * (1 - dw)
        w11 = dh * dw

        # Stack indices and weights for all four nearby pixels
        # Each point contributes to four positions
        h_indices = torch.stack([h0, h0, h1, h1], dim=1)  # (B, 4)
        w_indices = torch.stack([w0, w1, w0, w1], dim=1)  # (B, 4)
        weights = torch.stack([w00, w01, w10, w11], dim=1)  # (B, 4)

        # Create batch indices
        batch_indices = torch.arange(B, device=device).view(B, 1).repeat(1, 4)  # (B, 4)

        # Flatten contributions
        h_indices_flat = h_indices.reshape(-1)  # (B*4,)
        w_indices_flat = w_indices.reshape(-1)  # (B*4,)
        weights_flat = weights.reshape(-1)  # (B*4,)
        batch_indices_flat = batch_indices.reshape(-1)  # (B*4,)

        # Create validity mask to ensure indices are within range
        valid = (h_indices_flat >= 0) & (h_indices_flat < H) & (w_indices_flat >= 0) & (w_indices_flat < W)  # (B*4,)

        if not valid.any():
            print("No valid indices")
            return bev_map

        # Filter out invalid indices and weights
        h_indices_valid = h_indices_flat[valid]  # (M,)
        w_indices_valid = w_indices_flat[valid]  # (M,)
        weights_valid = weights_flat[valid].unsqueeze(1)  # (M, 1)
        batch_indices_valid = batch_indices_flat[valid]  # (M,)

        # Get corresponding feature vectors and weights
        # Repeat each new_feature four times corresponding to the four weights
        new_features_expanded = new_features[batch_indices_valid]  # (M, C)
        weighted_features = new_features_expanded * weights_valid  # (M, C)

        # Compute linear indices
        # linear_index = b * C * H * W + c * H * W + h * W + w
        # Compute indices for each channel using broadcasting
        c_indices = torch.arange(C, device=device).view(1, C).repeat(weighted_features.shape[0], 1)  # (M, C)
        linear_indices = (batch_indices_valid.unsqueeze(1) * C * H * W) + (c_indices * H * W) + (h_indices_valid.unsqueeze(1) * W) + w_indices_valid.unsqueeze(1)  # (M, C)
        linear_indices = linear_indices.reshape(-1)  # (M*C,)

        # Flatten weighted features to (M*C,)
        weighted_features_flat = weighted_features.reshape(-1)  # (M*C,)

        # Flatten bev_map to (B*C*H*W,)
        bev_map_flat = bev_map.reshape(-1)  # (B*C*H*W,)

        # Use index_add_ to accumulate weighted features at corresponding positions
        bev_map_flat.index_add_(0, linear_indices, weighted_features_flat.to(bev_map_flat.dtype))

        # Reshape the BEV feature map back to (B, C, H, W)
        updated_bev_map = bev_map_flat.view(B, C, H, W)

        return updated_bev_map
    

    def _process_feedback_future_map(self, future_bev_flat):
        """
        Decode one feedback BEV per batch item.
        future_bev_flat: [B, 64, C].
        """
        batch_size = future_bev_flat.shape[0]
        pos = self.new_scene_bev_feature_pos_embed.weight[None].expand(
            batch_size, -1, -1
        )
        x = future_bev_flat + pos
        x = x.permute(0, 2, 1).reshape(batch_size, -1, 8, 8)
        x = self._bev_upscale(x)
        x = self.bev_upsample_head(x)
        return self.bev_semantic_head(x)


    def _build_planning_feedback(self, trajectory_outputs, final_rewards):
        """
        Build a training-only Planning -> Perception feedback branch.

        Important gradient policy:
        * selected trajectory: detached
        * trajectory embedding: detached
        * predicted agent geometry/motion/confidence: detached
        * current BEV: NOT detached

        Thus the auxiliary future-BEV loss refines the perception representation
        and residual/semantic heads, but cannot optimize the planner by moving its
        selected trajectory.
        """
        batch_size = trajectory_outputs["batch_size"]
        results = trajectory_outputs["results"]

        refined = trajectory_outputs["refined_trajectories"]
        best_idx = final_rewards.detach().argmax(dim=-1)
        batch_idx = torch.arange(
            batch_size, device=refined.device
        )

        # Planner's own selected refined output.
        selected_traj = refined[batch_idx, best_idx].detach()  # [B,8,3]

        # Re-encode only the selected planner output. Detach the resulting
        # conditioning token to prevent feedback gradients entering planning.
        selected_feat, _ = self.encode_traj_into_ego_feat(
            trajectory_outputs["ego_status_feat"],
            selected_traj.unsqueeze(1),
            batch_size,
        )
        selected_latent = selected_feat[:, 0, 0].detach()  # [B,C]

        # Raw current BEV remains differentiable: this is where feedback should go.
        current_flat = trajectory_outputs["flatten_bev_feature"]
        current_bev = current_flat.reshape(
            batch_size, 8, 8, -1
        ).permute(0, 3, 1, 2).contiguous()

        agent_states = results.get("agent_states", None)
        agent_motion = results.get("agent_motion_states", None)
        agent_conf = None
        if "agent_labels" in results:
            agent_conf = results["agent_labels"].float().sigmoid()

        if getattr(self, "feedback_detach_agent_geometry", True):
            if agent_states is not None:
                agent_states = agent_states.detach()
            if agent_motion is not None:
                agent_motion = agent_motion.detach()
            if agent_conf is not None:
                agent_conf = agent_conf.detach()

        horizon = (
            selected_traj.shape[1]
            * self.trajectory_sampling.interval_length
        )

        if agent_states is not None and agent_motion is not None:
            world_transition = build_surrounding_agent_bev(
                current_bev,
                agent_states,
                agent_motion,
                time_offset=horizon,
                agent_conf=agent_conf,
            )
        else:
            world_transition = current_bev

        # current_flat is the raw encoder BEV and has no explicitly injected
        # current ego token, therefore clear_origin=False.
        kin_bev = relocate_ego_in_bev(
            world_transition,
            selected_latent,
            selected_traj[:, -1, :3],
            clear_origin=False,
        )

        residual = self.residual_predictor(
            current_bev,
            kin_bev,
            selected_latent,
        )
        future_bev = kin_bev + residual

        # KiBEV diagnostics for the feedback path (train only).  Shapes are
        # [B, C, 8, 8], no trajectory dimension to average over.
        if not self.is_eval:
            try:
                fb_kin = kin_bev.detach()
                fb_res = residual.detach()
                fb_fut = future_bev.detach()
                if not (
                    torch.isfinite(fb_fut).all()
                    and torch.isfinite(fb_res).all()
                    and torch.isfinite(fb_kin).all()
                ):
                    self._kibev_diag["feedback_nonfinite"] = True
                self._kibev_diag.setdefault("feedback_kin_std", []).append(fb_kin.std().item())
                self._kibev_diag.setdefault("feedback_res_std", []).append(fb_res.std().item())
                self._kibev_diag.setdefault("feedback_fut_std", []).append(fb_fut.std().item())
            except Exception:
                pass

        future_flat = future_bev.permute(
            0, 2, 3, 1
        ).reshape(
            batch_size, self.num_plan_queries, -1
        )

        feedback_semantic = self._process_feedback_future_map(
            future_flat
        )

        return {
            "feedback_fut_bev_semantic_map": feedback_semantic,
            "feedback_trajectory": selected_traj,
        }

    
    
    def select_best_trajectory(self, final_rewards, trajectory_anchors, batch_size):
        best_trajectory_idx = torch.argmax(final_rewards, dim=-1)  # Shape: [batch_size]
        poses = trajectory_anchors[best_trajectory_idx]  # Shape: [batch_size, 24]
        poses = poses.view(batch_size, 8, 3)  # Reshape to [batch_size, 8, 3]
        return poses

    def forward_test(self, features, targets=None) -> Dict[str, torch.Tensor]:
        # Extract scene feature encoding
        self.is_eval = True
        encoder_results = self.process_trajectory_and_reward(features)
        cluster_feaure = encoder_results["reward_feature"]
        batch_size = cluster_feaure.shape[0]

        # Reward each trajectory using MLP head
        im_rewards = self.reward_head(cluster_feaure).squeeze(-1)  # Shape: [batch_size, 256]
        im_rewards_softmax = torch.softmax(im_rewards, dim=-1)  # Shape: [batch_size, *, 256]

        # Reward each trajectory using the additional metric reward heads if use_sim_reward is enabled
        sim_rewards = [reward_head(cluster_feaure) for reward_head in self.sim_reward_heads]
        sim_rewards = [reward.sigmoid() for reward in sim_rewards]  # Apply sigmoid to each metric reward
        final_rewards = self.weighted_reward_calculation(im_rewards_softmax, sim_rewards)

        # Select the trajectory
        offset = encoder_results['trajectory_offset'].squeeze(0)
        trajectory_anchors = self.trajectory_anchors + offset
        poses = self.select_best_trajectory(final_rewards, trajectory_anchors, batch_size)

        results = {
            "trajectory": poses,
            "all_trajectory": trajectory_anchors,
            "final_rewards": final_rewards,
            "im_rewards": im_rewards_softmax,
            }
        return results

    # def forward_train(self, features, targets=None) -> Dict[str, torch.Tensor]:
    #     self.is_eval = False
    #     # Reset per-forward diagnostic accumulation
    #     self._kibev_diag = {"kin_std": [], "res_std": [], "fut_std": []}
    #     result = {}
    #     encoder_results = self.process_trajectory_and_reward(features, targets)
    #     cluster_feaure = encoder_results.pop("reward_feature")

    #     # Reward each trajectory using MLP head
    #     im_rewards = self.reward_head(cluster_feaure).squeeze(-1)  # Shape: [batch_size, 256]
    #     im_rewards_softmax = torch.softmax(im_rewards, dim=-1)  # Shape: [batch_size, *, 256]
    #     result["im_rewards"] = im_rewards_softmax

    #     result["trajectory_anchors"] = self.trajectory_anchors
    #     # Reward each trajectory using the additional metric reward heads if use_sim_reward is enabled
    #     sim_rewards = [sim_reward_head(cluster_feaure) for sim_reward_head in self.sim_reward_heads]
    #     sim_rewards = torch.cat(sim_rewards, dim=-1).permute(0, 2, 1).sigmoid()  # Concatenate metric rewards
    #     result["sim_rewards"] = sim_rewards

    #     if self.use_agent_loss:
    #         result.update(encoder_results)

    #     # ---- KiBEV discrimination diagnostics (train only) ----
    #     try:
    #         num_traj = im_rewards_softmax.shape[1]
    #         # im_rewards entropy ratio: 1.0 == uniform/random ranking
    #         p = im_rewards_softmax.detach()
    #         ent = -(p * torch.clamp(p, min=1e-12).log()).sum(dim=-1).mean().item()
    #         lg = math.log(num_traj)
    #         result["diag_im_entropy_ratio"] = ent / lg
    #         # final_rewards trajectory std (same merge as select_best_trajectory path)
    #         # sim_rewards: [B, 5, num_traj]. weighted_reward_calculation wants a list
    #         # of 5 tensors, each [B, num_traj, 1] (it squeezes -1 inside).
    #         sim_5 = [sim_rewards[:, k, :].unsqueeze(-1) for k in range(sim_rewards.shape[1])]
    #         combined_rewards = self.weighted_reward_calculation(im_rewards_softmax, sim_5)
    #         result["diag_final_rewards_std"] = combined_rewards.detach().std(dim=-1).mean().item()
    #         # per-horizon kin/residual/future BEV trajectory stds (from KiBEV steps)
    #         for horizon, vals in self._kibev_diag.items():
    #             if vals:
    #                 result[f"diag_kibev_{horizon}"] = sum(vals) / len(vals)
    #     except Exception:
    #         pass

    #     return result
    
    def forward_train(self, features, targets=None):
        self.is_eval = False

        # Reset per-forward KiBEV diagnostics.
        self._kibev_diag = {"kin_std": [], "res_std": [], "fut_std": []}

        # Keep the original WoTE reward path.
        trajectory_outputs = self.extract_trajectory_feature(
            features, targets
        )
        encoder_results = self.extract_reward_feature(
            trajectory_outputs, targets
        )
        cluster_feature = encoder_results.pop("reward_feature")

        im_rewards = self.reward_head(cluster_feature).squeeze(-1)
        im_rewards_softmax = torch.softmax(im_rewards, dim=-1)

        sim_rewards = [
            head(cluster_feature) for head in self.sim_reward_heads
        ]
        sim_rewards = torch.cat(
            sim_rewards, dim=-1
        ).permute(0, 2, 1).sigmoid()

        result = {
            "im_rewards": im_rewards_softmax,
            "sim_rewards": sim_rewards,
            "trajectory_anchors": self.trajectory_anchors,
        }
        result.update(encoder_results)

        if getattr(self, "use_planning_feedback", False):
            # Selection is only used to choose the conditioning plan.
            # All ranking scores are detached for the feedback branch.
            sim_5 = [
                sim_rewards[:, k, :].unsqueeze(-1).detach()
                for k in range(sim_rewards.shape[1])
            ]
            final_rewards = self.weighted_reward_calculation(
                im_rewards_softmax.detach(),
                sim_5,
            )

            result.update(
                self._build_planning_feedback(
                    trajectory_outputs,
                    final_rewards,
                )
            )

        # KiBEV diagnostics: average each per-forward accumulated std list.
        # This surfaces both the main residual path and the feedback path.
        for diag_key, vals in self._kibev_diag.items():
            if diag_key.endswith("_nonfinite"):
                result[f"diag_kibev_{diag_key}"] = float(bool(vals))
            elif isinstance(vals, list) and vals:
                result[f"diag_kibev_{diag_key}"] = sum(vals) / len(vals)

        return result

    
    def weighted_reward_calculation(
        self,
        im_rewards,
        sim_rewards,
    ):
        eps = 1e-6

        w = self.reward_weights

        S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = sim_rewards

        S_NC = S_NC.squeeze(-1)
        S_DAC = S_DAC.squeeze(-1)
        S_EP = S_EP.squeeze(-1)
        S_TTC = S_TTC.squeeze(-1)
        S_COMFORT = S_COMFORT.squeeze(-1)

        im_rewards = im_rewards.clamp_min(eps)
        S_NC = S_NC.clamp_min(eps)
        S_DAC = S_DAC.clamp_min(eps)

        mixed_reward = (
            5.0 * S_TTC
            + 2.0 * S_COMFORT
            + 5.0 * S_EP
        ).clamp_min(eps)

        return (
            w[0] * torch.log(im_rewards)
            + w[1] * torch.log(S_NC)
            + w[2] * torch.log(S_DAC)
            + w[3] * torch.log(mixed_reward)
        )
    # def weighted_reward_calculation(self, im_rewards, sim_rewards) -> torch.Tensor:
    #     """
    #     Calculate the final reward for each trajectory based on the given weights.

    #     Args:
    #         im_rewards (torch.Tensor): Imitation rewards for each trajectory. Shape: [batch_size, num_traj]
    #         sim_rewards (List[torch.Tensor]): List of metric rewards for each trajectory. Each tensor shape: [batch_size, num_traj]
    #         w (List[float]): List of weights for combining the rewards.

    #     Returns:
    #         torch.Tensor: Final weighted reward for each trajectory. Shape: [batch_size, num_traj]
    #     """
    #     assert len(sim_rewards) == 5, "Expected 4 metric rewards: S_NC, S_DAC, S_TTC, S_EP, S_COMFORT"
    #     # Extract metric rewards
    #     w = self.reward_weights
    #     S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = sim_rewards
    #     S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = S_NC.squeeze(-1), S_DAC.squeeze(-1), S_EP.squeeze(-1), S_TTC.squeeze(-1), S_COMFORT.squeeze(-1)
    #     #self.metric_keys = ['no_at_fault_collisions', 'drivable_area_compliance', 'ego_progress', 'time_to_collision_within_bound', 'comfort']
    #     # Calculate assembled cost based on the provided formula
    #     assembled_cost = (
    #         w[0] * torch.log(im_rewards) +
    #         w[1] * torch.log(S_NC) +
    #         w[2] * torch.log(S_DAC) +
    #         w[3] * torch.log(5 * S_TTC + 2 * S_COMFORT + 5 * S_EP)
    #     )
    #     return assembled_cost

class AgentHead(nn.Module):
    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:

        agent_states = self._mlp_states(agent_queries) # agent_states: torch.Size([32, 30, 5])
        agent_states[..., BoundingBox2DIndex.POINT] = (
            agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        )
        agent_states[..., BoundingBox2DIndex.HEADING] = (
            agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi
        )

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}

class AgentMotionHead(nn.Module):
    """
    Predicts the per-agent CTRV motion state ``[v, omega]`` (forward speed in m/s
    and yaw rate in rad/s) from the agent decoder query features.

    This head is kept separate from ``AgentHead`` so that the existing 5D box
    regression is untouched. Outputs are mapped from ``[-1, 1]`` back to the
    physical ranges given by the config.
    """

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
        speed_max: float = 30.0,
        speed_min: float = -30.0,
        omega_max: float = 2.0,
        omega_min: float = -2.0,
    ):
        super(AgentMotionHead, self).__init__()

        self._d_model = d_model
        self._d_ffn = d_ffn

        self._speed_max = speed_max
        self._speed_min = speed_min
        self._omega_max = omega_max
        self._omega_min = omega_min

        self._mlp_motion = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, 2),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        motion = self._mlp_motion(agent_queries)  # [batch_size, num_agents, 2]
        motion = motion.tanh()  # map to [-1, 1]

        # denormalize: speed -> [speed_min, speed_max], omega -> [omega_min, omega_max]
        # Work on a fresh buffer so the in-place normalize does not corrupt the
        # backward graph of the tanh output (which downstream KiBEV code reads).
        motion = motion.clone()
        motion[..., 0] = motion[..., 0] * (self._speed_max - self._speed_min) / 2.0 + (self._speed_max + self._speed_min) / 2.0
        motion[..., 1] = motion[..., 1] * (self._omega_max - self._omega_min) / 2.0 + (self._omega_max + self._omega_min) / 2.0

        return motion
    
class BEVUpsampleHead(nn.Module):
    def __init__(self, config, channel=64, c5_chs=512):
        super(BEVUpsampleHead, self).__init__()
        self.config = config
        self.relu = nn.ReLU(inplace=True)

        # Initialize upsampling and convolution layers
        self.upsample = nn.Upsample(
            scale_factor=self.config.bev_upsample_factor, mode="bilinear", align_corners=False
        )
        if config.lidar_min_x == 0.:
            self.upsample2 = nn.Upsample(
                    size=(
                        self.config.lidar_resolution_height // (2 * self.config.bev_down_sample_factor),
                        self.config.lidar_resolution_width // self.config.bev_down_sample_factor,
                    ),
                    mode="bilinear",
                    align_corners=False,
            )
        else:
            self.upsample2 = nn.Upsample(
                size=(
                    self.config.lidar_resolution_height // self.config.bev_down_sample_factor,
                    self.config.lidar_resolution_width // self.config.bev_down_sample_factor,
                ),
                mode="bilinear",
                align_corners=False,
            )

        self.up_conv5 = nn.Conv2d(channel, channel, (3, 3), padding=1)
        self.up_conv4 = nn.Conv2d(channel, channel, (3, 3), padding=1)

        # Lateral connection
        self.c5_conv = nn.Conv2d(
            c5_chs, channel, (1, 1)
        )

    def forward(self, x):
        p5 = self.relu(self.c5_conv(x))
        p4 = self.relu(self.up_conv5(self.upsample(p5)))
        p3 = self.relu(self.up_conv4(self.upsample2(p4)))

        return p3

class RewardConvNet(nn.Module):
    def __init__(self, input_channels: int = 512, conv1_out_channels: int = 256, conv2_out_channels: int = 256):
        """
        Initialize RewardConvNet.

        Args:
            input_channels (int): Number of channels in the input feature map. Default is 512.
            conv1_out_channels (int): Number of output channels for the first convolution. Default is 256.
            conv2_out_channels (int): Number of output channels for the second convolution. Default is 256.
        """
        super(RewardConvNet, self).__init__()
        
        # First convolution
        self.conv1 = nn.Conv2d(
            in_channels=input_channels, 
            out_channels=conv1_out_channels, 
            kernel_size=3, 
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(conv1_out_channels)  # Batch normalization for the first layer
        self.relu1 = nn.ReLU()
        
        # Second convolution
        self.conv2 = nn.Conv2d(
            in_channels=conv1_out_channels, 
            out_channels=conv2_out_channels, 
            kernel_size=3, 
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(conv2_out_channels)  # Batch normalization for the second layer
        self.relu2 = nn.ReLU()
        
        # Adaptive average pooling to reduce spatial dimensions to 1x1
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward propagation.

        Args:
            x (torch.Tensor): Input feature map, shape [batch_size*num_traj, 512, 4, 8]

        Returns:
            torch.Tensor: Scoring features, shape [batch_size*num_traj, 128, 1, 1]
        """
        x = self.conv1(x)         # [batch_size*num_traj, 256, 4, 8]
        x = self.bn1(x)           # Batch normalization
        x = self.relu1(x)         # ReLU activation
        x = self.conv2(x)         # [batch_size*num_traj, 128, 4, 8]
        x = self.bn2(x)           # Batch normalization
        x = self.relu2(x)         # ReLU activation
        x = self.pool(x)          # [batch_size*num_traj, 128, 1, 1]
        return x

class TrajectoryOffsetHead(nn.Module):
    def __init__(self, num_poses: int = 8, d_ffn: int=1024, d_model: int=256):
        super(TrajectoryOffsetHead, self).__init__()

        self._num_poses = num_poses
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, num_poses * StateSE2Index.size()),
        )

    def forward(self, object_queries) -> Dict[str, torch.Tensor]:
        bz, num_trajs, _ = object_queries.shape
        poses = self._mlp(object_queries).reshape(bz, -1, self._num_poses, StateSE2Index.size())
        poses[..., StateSE2Index.HEADING] = poses[..., StateSE2Index.HEADING].tanh() * np.pi
        return poses
