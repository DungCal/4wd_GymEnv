#!/usr/bin/env python3
import gymnasium as gym
import numpy as np
import rclpy
import threading
import time
import math
import random
import torch
import torch.nn as nn
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import Image, LaserScan, JointState
from cv_bridge import CvBridge
import cv2
from gymnasium import spaces
from torchvision import transforms

# ===== KIẾN TRÚC MÔ HÌNH =====

class VAE(nn.Module):
    """Mô hình VAE cho ảnh màu"""
    def __init__(self, latent_dim=128):
        super(VAE, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        # Phân phối latent
        self.fc_mu = nn.Linear(128 * 60 * 80, latent_dim)  # 480/8=60, 640/8=80
        self.fc_logvar = nn.Linear(128 * 60 * 80, latent_dim)
        
        # Decoder (không cần cho inference)
        self.decoder = None

    def encode(self, x):
        x = self.encoder(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar


class PosePredictor(nn.Module):
    """Mạng neural dự đoán vị trí robot"""
    def __init__(self, vae_dim=128, joint_dim=4, pose_dim=2):
        super(PosePredictor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(vae_dim + joint_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, pose_dim)
        )
    
    def forward(self, x):
        return self.model(x)


# ===== WRAPPER CHO MÔI TRƯỜNG =====

class NeuralNetWrapper(gym.Wrapper):
    def __init__(self, env, vae_model_path, pose_predictor_model_path, device='auto'):
        """
        Wrapper kết hợp VAE và pose predictor
        
        Args:
            env: Môi trường gốc
            vae_model_path: Đường dẫn đến file VAE model
            pose_predictor_model_path: Đường dẫn đến file Pose Predictor model
            device: Thiết bị tính toán ('cuda', 'cpu' hoặc 'auto')
        """
        super().__init__(env)
        
        # Xác định thiết bị
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        # Tải mô hình VAE
        self.vae = VAE(latent_dim=128)
        self.vae.load_state_dict(torch.load(vae_model_path, map_location=self.device))
        self.vae = self.vae.to(self.device).eval()
        
        # Tải mô hình Pose Predictor
        self.pose_predictor = PosePredictor()
        self.pose_predictor.load_state_dict(torch.load(pose_predictor_model_path, map_location=self.device))
        self.pose_predictor = self.pose_predictor.to(self.device).eval()
        
        # Biến đổi ảnh
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((480, 640)),  # Giữ nguyên kích thước ảnh gốc
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
        
        # Lưu trữ pose dự đoán
        self.predicted_pose = None

    def _encode_image(self, img):
        """Mã hóa ảnh RGB thành vector 128D"""
        # Chuyển đổi ảnh
        img = cv2.resize(img, (640, 480))  # Đảm bảo kích thước chính xác
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Mã hóa với VAE
        with torch.no_grad():
            mu, logvar = self.vae.encode(img_tensor)
            encoding = self.vae.reparameterize(mu, logvar)
        
        return encoding.cpu().numpy().flatten()

    def _predict_pose(self, vae_encoding, joint_states):
        """Dự đoán vị trí robot từ VAE encoding và joint states"""
        # Chuyển đổi sang tensor
        vae_tensor = torch.tensor(vae_encoding, dtype=torch.float32).unsqueeze(0).to(self.device)
        joint_tensor = torch.tensor(joint_states, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Kết hợp các đặc trưng
        combined_input = torch.cat((vae_tensor, joint_tensor), dim=1)
        
        # Dự đoán vị trí
        with torch.no_grad():
            predicted_pose = self.pose_predictor(combined_input)
        
        return predicted_pose.cpu().numpy().flatten()

    def reset(self, **kwargs):
        # Reset môi trường gốc
        obs, info = self.env.reset(**kwargs)
        
        # Dự đoán vị trí ban đầu
        vae_encoding = self._encode_image(obs["img_color"])
        self.predicted_pose = self._predict_pose(vae_encoding, obs["wheel_vel"])
        
        # Tạo observation mới
        return self._process_obs(obs), info

    def step(self, action):
        # Thực hiện hành động
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Dự đoán vị trí mới
        vae_encoding = self._encode_image(obs["img_color"])
        self.predicted_pose = self._predict_pose(vae_encoding, obs["wheel_vel"])
        
        # Tạo observation mới
        processed_obs = self._process_obs(obs)
        
        return processed_obs, reward, terminated, truncated, info

    def _process_obs(self, obs):
        """Xử lý quan sát gốc thành quan sát mới"""
        # Tạo bản sao của observation để không sửa đổi bản gốc
        new_obs = obs.copy()
        
        # Thay thế pose thực bằng pose dự đoán
        new_obs["pose"] = self.predicted_pose
        
        # Tạo target mới từ pose dự đoán
        if "target" in new_obs:
            # Tạo target mới dựa trên pose dự đoán
            # (Bạn có thể thay đổi logic tạo target tại đây)
            angle = random.uniform(0, 2 * math.pi)
            distance = random.uniform(1.0, 2.0)
            new_obs["target"] = np.array([
                self.predicted_pose[0] + distance * math.cos(angle),
                self.predicted_pose[1] + distance * math.sin(angle)
            ], dtype=np.float32)
        
        return new_obs


# ===== HÀM TẠO MÔI TRƯỜNG =====

def make_env(vae_model_path, pose_predictor_model_path, use_model_pose=False):
    """Tạo môi trường với wrapper tùy chọn"""
    # Tạo môi trường gốc
    env = RealRobotEnv()
    
    if use_model_pose:
        # Áp dụng wrapper nếu sử dụng pose từ model
        env = NeuralNetWrapper(
            env, 
            vae_model_path=vae_model_path,
            pose_predictor_model_path=pose_predictor_model_path
        )
    
    return env


# ===== VÍ DỤ SỬ DỤNG =====

if __name__ == '__main__':
    # Tạo môi trường với wrapper khi train
    train_env = make_env(
        vae_model_path='path/to/vae_model.pth',
        pose_predictor_model_path='path/to/pose_predictor.pth',
        use_model_pose=True
    )
    
    # Tạo môi trường không wrapper khi test
    test_env = RealRobotEnv()
    
    # Kiểm tra không gian quan sát
    print("Observation space (train):", train_env.observation_space)
    print("Observation space (test):", test_env.observation_space)
    
    # Demo train env
    print("\n=== Train Environment ===")
    obs, info = train_env.reset()
    print("Predicted pose:", obs["pose"])
    print("Generated target:", obs["target"])
    
    # Demo test env
    print("\n=== Test Environment ===")
    obs, info = test_env.reset()
    print("Real pose:", obs["pose"])
    print("Real target:", obs["target"])
    
    train_env.close()
    test_env.close()