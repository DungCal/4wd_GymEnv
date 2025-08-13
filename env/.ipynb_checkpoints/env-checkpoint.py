#!/usr/bin/env python3
import gymnasium as gym
import numpy as np
import rclpy
import threading
import time
import math
import random
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import Image, LaserScan, JointState
from cv_bridge import CvBridge
import cv2
from gymnasium import spaces

class RealRobotEnv(gym.Env, Node):
    metadata = {'render_modes': ['human']}

    def __init__(self,
                 reward_type='shaped',
                 max_episode_steps=1000,
                 goal_reached_threshold=0.1,
                 reward_progress_k=1.1,
                 reward_obstacle_k=0.9,
                 obstacle_safety_margin=0.8,
                 min_goal_dist=1.0,
                 max_goal_dist=2.0,
                 max_robot_speed=0.5,
                 wheel_base=0.309716,
                 wheel_radius=0.034,  # Bán kính bánh xe (m)
                 wheel_joint_names=['rear_left_wheel_joint', 'front_left_wheel_joint', 
                                   'front_right_wheel_joint', 'rear_right_wheel_joint']):                
        
        if not rclpy.ok():
            rclpy.init()
        
        super(RealRobotEnv, self).__init__(node_name='real_robot_env')
        
        self.ros_spin_thread = threading.Thread(target=lambda: rclpy.spin(self), daemon=True)
        self.ros_spin_thread.start()

        # === Tham số Môi trường ===
        self.REWARD_TYPE = reward_type
        self.MAX_EPISODE_STEPS = max_episode_steps
        self.GOAL_REACHED_THRESHOLD = goal_reached_threshold
        self.C1_PROGRESS = reward_progress_k
        self.C2_OBSTACLE = reward_obstacle_k
        self.D_SAFE = obstacle_safety_margin
        self.MIN_GOAL_DIST = min_goal_dist
        self.MAX_GOAL_DIST = max_goal_dist
        self.MAX_ROBOT_SPEED = max_robot_speed
        self.WHEEL_BASE = wheel_base
        self.WHEEL_RADIUS = wheel_radius
        self.WHEEL_JOINT_NAMES = wheel_joint_names

        # === Định nghĩa Không gian Quan sát và Hành động ===
        self.IMG_SIZE_HEIGHT = 480
        self.IMG_SIZE_WIDTH = 640
        self.IMG_DEPTH_SIZE_HEIGHT = 480
        self.IMG_DEPTH_SIZE_WIDTH = 848     
        
        self.LIDAR_SCAN_SIZE = 720
        self.WHEEL_VEL_SIZE = 4
        self.POSE_SIZE = 2
        self.TARGET_SIZE = 2

        self.observation_space = spaces.Dict({
            "img_color": spaces.Box(
                low=0, 
                high=255, 
                shape=(self.IMG_SIZE_HEIGHT, self.IMG_SIZE_WIDTH, 3), 
                dtype=np.uint8
            ),
            "img_depth": spaces.Box(
                low=0, 
                high=255, 
                shape=(self.IMG_DEPTH_SIZE_HEIGHT, self.IMG_DEPTH_SIZE_WIDTH, 1), 
                dtype=np.uint8
            ),
            "lidar_scan": spaces.Box(
                low=0.05,
                high=12.0,
                shape=(self.LIDAR_SCAN_SIZE,), 
                dtype=np.float32
            ),
            "wheel_vel": spaces.Box(
                low=-8.0,
                high=8.0, 
                shape=(self.WHEEL_VEL_SIZE,), 
                dtype=np.float32
            ),
            "pose": spaces.Box(
                low=-200, 
                high=200, 
                shape=(self.POSE_SIZE,), 
                dtype=np.float32
            ),
            "target": spaces.Box(
                low=-200, 
                high=200, 
                shape=(self.TARGET_SIZE,), 
                dtype=np.float32
            )
        })

        self.action_space = gym.spaces.Box(
            low=-6.0, high=6.0, shape=(4,), dtype=np.float32
        )

        # === ROS 2 Publishers & Subscribers ===
        self.cmd_vel_publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Image, '/camera/camera/color/image_raw', self._rgb_callback, 10)
        self.create_subscription(Image, '/camera/camera/depth/image_rect_raw', self._depth_callback, 10)
        self.create_subscription(LaserScan, '/merged_scan', self._scan_callback, 10)
        self.create_subscription(JointState, '/joint_states', self._joint_states_callback, 10)
        self.create_subscription(PoseStamped, '/fast_pose', self._pose_callback, 10)

        # === Khởi tạo Trạng thái và Dữ liệu ===
        self.bridge = CvBridge()
        self._lock = threading.Lock()
        self._current_rgb = None
        self._current_depth = None
        self._current_scan = None
        self._current_wheel_vel = None
        self._current_pose = None
        self.current_step = 0
        self.target_position = None
        self.previous_distance_to_goal = 0.0
        self.min_obstacle_dist = 12.0

        # Cờ xác nhận đã nhận dữ liệu
        self._initial_data_received = {
            "rgb": False,
            "depth": False,
            "scan": False,
            "joint_states": False,
            "pose": False
        }

        self.get_logger().info("Đang chờ dữ liệu cảm biến ban đầu...")
        self._wait_for_initial_data()
        self.get_logger().info("Môi trường RealRobotEnv đã sẵn sàng.")

    # --- Các hàm Callback ---
    def _rgb_callback(self, msg):
        with self._lock:
            try:
                img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self._current_rgb = img
                self._initial_data_received["rgb"] = True
            except Exception as e:
                self.get_logger().error(f"Lỗi xử lý ảnh màu: {e}")

    def _depth_callback(self, msg):
        with self._lock:
            try:
                depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
                if depth_img.dtype == np.uint16:
                    depth_img = depth_img.astype(np.float32) / 1000.0
                self._current_depth = depth_img
                self._initial_data_received["depth"] = True
            except Exception as e:
                self.get_logger().error(f"Lỗi xử lý ảnh độ sâu: {e}")

    def _scan_callback(self, msg):
        with self._lock:
            ranges = np.array(msg.ranges, dtype=np.float32)
            ranges[np.isnan(ranges)] = 12.0
            ranges[np.isinf(ranges)] = 12.0
            self._current_scan = ranges
            
            if len(ranges) > 0:
                self.min_obstacle_dist = np.min(ranges)
            else:
                self.min_obstacle_dist = 12.0
            self._initial_data_received["scan"] = True

    def _joint_states_callback(self, msg):
        with self._lock:
            vel_dict = {name: vel for name, vel in zip(msg.name, msg.velocity)}
            wheel_vel = np.array(
                [vel_dict.get(name, 0.0) for name in self.WHEEL_JOINT_NAMES],
                dtype=np.float32
            )
            self._current_wheel_vel = wheel_vel
            self._initial_data_received["joint_states"] = True

    def _pose_callback(self, msg):
        with self._lock:
            pose = np.array([
                msg.pose.position.x,
                msg.pose.position.y
            ], dtype=np.float32)
            self._current_pose = pose
            self._initial_data_received["pose"] = True

    # --- Các hàm của Gymnasium ---
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._stop_robot()
        self.current_step = 0
        
        # Chờ dữ liệu cần thiết cho reset
        self._wait_for_required_data()
        
        # Tạo mục tiêu mới
        self._generate_new_goal()
        
        # Tính toán khoảng cách ban đầu
        self.previous_distance_to_goal = np.linalg.norm(self._current_pose - self.target_position)
        
        self.get_logger().info(f"Tập mới. Mục tiêu mới được đặt tại: {self.target_position}")
        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def step(self, action):
        self._apply_action(action)
        self.current_step += 1
        time.sleep(0.1)  # Giữ nguyên độ trễ để đảm bảo cập nhật dữ liệu

        # Kiểm tra điều kiện kết thúc
        distance_to_goal = np.linalg.norm(self._current_pose - self.target_position)
        goal_reached = distance_to_goal < self.GOAL_REACHED_THRESHOLD
        collision = self.min_obstacle_dist < 0.10
        terminated = goal_reached or collision
        truncated = self.current_step >= self.MAX_EPISODE_STEPS

        # Tính phần thưởng
        reward = self._calculate_reward(goal_reached, self.min_obstacle_dist, distance_to_goal)
        self.previous_distance_to_goal = distance_to_goal
        
        # Ghi nhật ký
        if goal_reached: 
            self.get_logger().info("Đã đến đích!")
        if collision: 
            self.get_logger().warn("Va chạm được phát hiện!")
        self.get_logger().info(f'Khoảng cách đến vật cản gần nhất: {self.min_obstacle_dist:.2f}m')
        
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def close(self):
        self._stop_robot()
        self.destroy_node()
        rclpy.shutdown()
    
    # --- Các hàm trợ giúp tối ưu ---
    def _wait_for_initial_data(self):
        """Chờ dữ liệu ban đầu từ các topic với timeout chung"""
        required_data = {
            "rgb": ("RGB Image", 30.0, lambda: None),
            "depth": ("Depth Image", 30.0, lambda: None),
            "scan": ("Lidar Scan", 30.0, lambda: None),
            "joint_states": ("Joint States", 30.0, self._set_default_joint_states),
            "pose": ("Pose", 30.0, self._set_default_pose),
        }
        
        start_time = time.time()
        while not all(self._initial_data_received.values()) and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.5)
            
            # Kiểm tra timeout cho từng loại dữ liệu
            for key, (name, timeout, default_handler) in required_data.items():
                if not self._initial_data_received[key] and time.time() - start_time > timeout:
                    self.get_logger().warn(f"Timeout khi chờ {name}!")
                    default_handler()
            
            # Thoát nếu tất cả dữ liệu đã được nhận
            if all(self._initial_data_received.values()):
                break
        
        # Đặt mục tiêu ban đầu
        if self._current_pose is not None:
            self.target_position = np.array([1.0, 0.0], dtype=np.float32)
        else:
            self.target_position = np.zeros(2, dtype=np.float32)
        
        self.get_logger().info("Tất cả các nguồn dữ liệu ban đầu đã được nhận.")

    def _wait_for_required_data(self):
        """Chờ dữ liệu cần thiết cho reset (pose và lidar)"""
        # Chỉ chờ nếu dữ liệu chưa sẵn sàng
        if self._current_pose is None:
            self.get_logger().warn("Chưa có dữ liệu vị trí, đang chờ...")
            start_time = time.time()
            while self._current_pose is None and rclpy.ok() and time.time() - start_time < 5:
                rclpy.spin_once(self, timeout_sec=0.1)
            if self._current_pose is None:
                self.get_logger().warn("Sử dụng pose mặc định [0,0]")
                self._current_pose = np.zeros(2, dtype=np.float32)
        
        if self._current_scan is None:
            self.get_logger().warn("Chưa có dữ liệu LIDAR, đang chờ...")
            start_time = time.time()
            while self._current_scan is None and rclpy.ok() and time.time() - start_time < 3:
                rclpy.spin_once(self, timeout_sec=0.1)
            if self._current_scan is None:
                self.get_logger().warn("Sử dụng giá trị mặc định 12.0m")
                self.min_obstacle_dist = 12.0

    def _set_default_joint_states(self):
        """Đặt giá trị mặc định cho joint states"""
        self._current_wheel_vel = np.zeros(self.WHEEL_VEL_SIZE, dtype=np.float32)
        self._initial_data_received["joint_states"] = True

    def _set_default_pose(self):
        """Đặt giá trị mặc định cho pose"""
        self._current_pose = np.zeros(2, dtype=np.float32)
        self._initial_data_received["pose"] = True

    def _get_obs(self):
        """Thu thập quan sát với xử lý dữ liệu thiếu hiệu quả"""
        with self._lock:
            # Xử lý ảnh màu
            img_color = self._process_image(
                self._current_rgb, 
                (self.IMG_SIZE_HEIGHT, self.IMG_SIZE_WIDTH, 3),
                default=np.zeros((self.IMG_SIZE_HEIGHT, self.IMG_SIZE_WIDTH, 3), dtype=np.uint8)
            )
            
            # Xử lý ảnh độ sâu
            img_depth = self._process_depth_image(
                self._current_depth,
                (self.IMG_DEPTH_SIZE_HEIGHT, self.IMG_DEPTH_SIZE_WIDTH, 1),
                default=np.zeros((self.IMG_DEPTH_SIZE_HEIGHT, self.IMG_DEPTH_SIZE_WIDTH, 1), dtype=np.uint8)
            )
            
            # Xử lý lidar scan
            lidar_scan = self._process_lidar(
                self._current_scan,
                default=np.full(self.LIDAR_SCAN_SIZE, 12.0, dtype=np.float32)
            )
            
            # Xử lý vận tốc bánh xe
            wheel_vel = self._current_wheel_vel if self._current_wheel_vel is not None \
                else np.zeros(self.WHEEL_VEL_SIZE, dtype=np.float32)
            
            # Xử lý vị trí
            pose = self._current_pose if self._current_pose is not None \
                else np.zeros(self.POSE_SIZE, dtype=np.float32)
            
            # Xử lý mục tiêu
            target = self.target_position if self.target_position is not None \
                else np.zeros(self.TARGET_SIZE, dtype=np.float32)
            
            return {
                "img_color": img_color,
                "img_depth": img_depth,
                "lidar_scan": lidar_scan,
                "wheel_vel": wheel_vel,
                "pose": pose,
                "target": target
            }

    def _process_image(self, img, target_shape, default=None):
        """Xử lý ảnh màu chung"""
        if img is None:
            return default
        
        img = np.copy(img)
        if img.shape[:2] != target_shape[:2]:
            img = cv2.resize(img, (target_shape[1], target_shape[0]))
        return img

    def _process_depth_image(self, depth_img, target_shape, default=None):
        """Xử lý ảnh độ sâu chung"""
        if depth_img is None:
            return default
        
        depth_img = np.copy(depth_img)
        depth_img = np.clip(depth_img, 0, 10)
        depth_img = (depth_img / 10.0 * 255).astype(np.uint8)
        
        if depth_img.shape != target_shape[:2]:
            depth_img = cv2.resize(depth_img, (target_shape[1], target_shape[0]))
        
        return np.expand_dims(depth_img, axis=-1)

    def _process_lidar(self, lidar_data, default=None):
        """Xử lý dữ liệu lidar chung"""
        if lidar_data is None:
            return default
        
        return np.copy(lidar_data)

    def _get_info(self):
        """Thu thập thông tin bổ sung"""
        distance = np.linalg.norm(self._current_pose - self.target_position) if (
            self._current_pose is not None and self.target_position is not None) else float('inf')
        
        return {
            "distance_to_goal": distance,
            "min_obstacle_dist": self.min_obstacle_dist,
            "target_position": self.target_position if self.target_position is not None else [0, 0],
            "current_pose": self._current_pose if self._current_pose is not None else [0, 0]
        }

    def _apply_action(self, action):
        """Áp dụng action bằng cách gửi message Twist"""
        # Tính toán vận tốc trung bình cho mỗi bên
        left_side_avg = (action[0] + action[1]) / 2.0
        right_side_avg = (action[2] + action[3]) / 2.0
        
        # Tính vận tốc tuyến tính và góc
        linear_vel = (right_side_avg + left_side_avg) / 2.0 * self.MAX_ROBOT_SPEED
        angular_vel = (right_side_avg - left_side_avg) / self.WHEEL_BASE * self.MAX_ROBOT_SPEED
        
        # Tạo và gửi message Twist
        twist_msg = Twist()
        twist_msg.linear.x = float(linear_vel)
        twist_msg.angular.z = float(angular_vel)
        self.cmd_vel_publisher.publish(twist_msg)
        
        # Log action định kỳ
        if self.current_step % 10 == 0:
            self.get_logger().info(f"Action: {action}")
            self.get_logger().info(f"Vận tốc: linear={linear_vel:.2f}, angular={angular_vel:.2f}")

    def _stop_robot(self):
        """Dừng robot bằng cách gửi vận tốc bằng 0"""
        twist_msg = Twist()
        self.cmd_vel_publisher.publish(twist_msg)

    def _generate_new_goal(self):
        """Tạo mục tiêu mới ngẫu nhiên"""
        if self._current_pose is None:
            self.get_logger().error("Không có dữ liệu vị trí để tạo mục tiêu mới!")
            self.target_position = np.array([1.0, 0.0], dtype=np.float32)
            return
        
        angle = random.uniform(0, 2 * math.pi)
        distance = random.uniform(self.MIN_GOAL_DIST, self.MAX_GOAL_DIST)
        
        self.target_position = np.array([
            self._current_pose[0] + distance * math.cos(angle),
            self._current_pose[1] + distance * math.sin(angle)
        ], dtype=np.float32)

    def _calculate_reward(self, goal_reached, min_obstacle_dist, current_dist_to_goal):
        """Tính toán phần thưởng dựa trên loại reward được chọn"""
        if self.REWARD_TYPE == 'sparse':
            return 100.0 if goal_reached else -0.1
        elif self.REWARD_TYPE == 'shaped':
            progress = self.previous_distance_to_goal - current_dist_to_goal
            r_progress = self.C1_PROGRESS * progress
            r_obstacle = 0.0
            if min_obstacle_dist < self.D_SAFE:
                r_obstacle = -self.C2_OBSTACLE * (self.D_SAFE - min_obstacle_dist)**2
            r_time = -0.1
            reward = r_progress + r_obstacle + r_time
            if goal_reached: reward += 100.0
            return reward
        else:
            raise ValueError(f"Loại phần thưởng không xác định: {self.REWARD_TYPE}")