import airsim
import numpy as np
import math
import cv2
import csv
import time
import random
from airsim.types import *
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter1d


CAMERA_YAW_DEG = 0.0

# Lists to store trajectory coordinates
x_trajectory = []
y_trajectory = []
trajectory_timestamp = []

# obstacles position
obstacle_positions = [(-2.04,22.95),(2.46,24.75),(6.26,26.55),(-9.84,27.75),(-4.44,27.75),(2.96,28.95),(-12.04,33.45),(-7.84,31.95),(-3.64,34.95),(-1.04,31.15),(5.66,34.15),(-7.44,38.55),(2.96,36.35),(-2.04,41.45),(2.96,41.85),(8.36,41.85),(-6.24,46.25),(-1.04,48.65),(-11.84,49.65)]
tunnel_obstacles = [(-1.04,2.25),(1.26,7.06),(-0.94,12.65)] # [(-0.64, 4.25), (1.26, 7.06), (-0.54, 9.85)]

# Store the last 10 optic flow frames
flow_buffer = []
loom_buffer = []
compensate_buffer = []
flow_mags = []
Vx_buffer = []
Vy_buffer = []

frame_count = 0
time_steps = []
V_cmd_x_list = []
V_cmd_y_list = []
V_tgt_x_list = []
V_tgt_y_list = []
V_x_list = []
V_y_list = []
loom_data_list=[]
flow_data_list=[]
camera_yaw_list=[]

### Taguchi optimization
obs_avo_sensitivity = [0.8, 1.0, 1.2] # max(flow_data) for the lower limits to activate obstacle avoidance mode
looming_sensitivity = [0.5, 1, 1.5] # loom_data in the frontal segment
clutter_rejection = [4.0, 5.0, 6.0] # OA upper limit mean_flow_mag
blindness_guard = [0.15, 0.25, 0.35] # max(flow_data) for Active Sensing lower limit
aggressino_ratio = [5.0, 7.5, 10.0] # alpha/belta (fowards speed/turning gain)


def capture_image(client, camera_name):
    """Capture a single image from the specified camera and downsample it."""
    
    depth_image = client.simGetImages([airsim.ImageRequest(camera_name, airsim.ImageType.DepthPerspective, True)])[0]
        

    if depth_image:

        # Convert depth data to a numpy array and reshape it to the image dimensions
        depth_map = np.array(depth_image.image_data_float, dtype=np.float32).reshape(depth_image.height, depth_image.width)
    
        return depth_map
    else:
        print(f"Warning: No response from {camera_name}")
        
    return None

## Uses six depth_map segments from three cameras (right, front, left) each split into two segments.
def capture_image_with_segmenting(client):
    
    camera_name = "front"
   
    depth_map = capture_image(client, camera_name)
    if depth_map is not None:
        print(f"Successfully Capture front depth image!")
    else:
        print(f"Warning: Could not capture image from {camera_name}.")

    h, w = depth_map.shape
    segment_width = w // 32  # 320/32 = 10 pixels per segment

    front_segments = []
    for i in range(32): # 32 segments: each 10 pixels as 1 seg
        # For exact divisibility, this works fine.
        segment = depth_map[:, i * segment_width: (i + 1) * segment_width]
        front_segments.append(segment)

    return depth_map, front_segments



def process_segments_orientation_check(client, curr_segments, CROPPED_HEIGHT = 10):
    
    global frame_count
    loom_data = []
    flow_data = []
    pure_flow = []
   
    weights = compute_azimuth_weights()
    global_index = 0

    # replace farneback with geometric optic flow
    kinematics = client.simGetGroundTruthKinematics()      
    if frame_count > 3:
        moving_orientation = bottom_optic_flow_moving_direction_judging(client, kinematics)
    else:
        moving_orientation = 90 # right in the front

    # coordinates transformation (drone --> front image plane)
    # camera_name == "front":
    # Translational velocity (linear velocity) !!! Transforming drone's coordinates to image plane coordinates
    T = np.array([
        -kinematics.linear_velocity.y_val,
        -kinematics.linear_velocity.z_val,  
        kinematics.linear_velocity.x_val
        
    ])

    # Rotational velocity (angular velocity)
    omega = np.array([
        
        0, #-kinematics.angular_velocity.y_val,
        0, #-kinematics.angular_velocity.z_val,
        0 #kinematics.angular_velocity.x_val
        
    ])
    FOV = 120 # degrees
    Fx = Fy = 320 / (2 * math.tan(math.radians(FOV) / 2)) # focal length in pixels (Horizontal = Vertical) # Image_width/...

        # coordinates transformation (drone --> right image plane)    
    segments = curr_segments

    for i in range(len(segments)): # iterate for each segment with one camera image
        curr_segment = segments[i]
        h, w = curr_segment.shape
        mid_h = h // 2  # Middle row index
        top_h = max(0, mid_h - CROPPED_HEIGHT // 2)
        bottom_h = min(h, mid_h + CROPPED_HEIGHT // 2)

        mid_rows = curr_segment[top_h:bottom_h, :]  # Extract only the middle 10 pixels
    
        depth_map = mid_rows[:, :]
      
        Qu, Qv, flow = geometric_optic_flow(depth_map, T, omega, FOV, Fx, Fy)

    
        global_index += 1
        pure_flow.append(flow) # should be in an array with 32(seg_num) elements 
        
       
        # Calculate average flow magnitude
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1]) #shape (10, 10)
        if mag is not None:
            avg_flow = np.mean(mag, axis=0) # along the height 
            max_flow = np.max(avg_flow)  # Find the maxmimum magnitude as scalar in this region
            flow_data.append(max_flow)  # Store as scalar
            full_flow = np.concatenate(pure_flow[::-1], axis=1) 
        else:
            flow_data.append(0)
            full_flow = 0
       
    # Calculate looming using flow magnitudes
    loom, direction_index = calculate_true_loom(client, curr_segments, moving_orientation) 
    loom_data = np.zeros_like(flow_data)
    if np.isnan(loom):
        loom = 0
    loom_data[direction_index] += loom
    
    flow_data_list.append(flow_data)
    loom_data_list.append(loom_data)

    # Process flow data and loom data into array instead of list and add them together for comprehensive information get
    flow_data = np.array(flow_data, dtype=np.float32)
    loom_data = np.array(loom_data, dtype=np.float32)
    compensate_flow = flow_data + loom_data * 15 # 32 elements
    compensate_flow = np.array(compensate_flow)

    return loom_data, flow_data, compensate_flow, full_flow, moving_orientation

def bottom_optic_flow_moving_direction_judging(client, kinematics):

    bottom_depth_image = capture_image(client, "bottom")

    # camera_name == "bottom":
    T = np.array([
            -kinematics.linear_velocity.y_val,
            kinematics.linear_velocity.x_val,  
            -kinematics.linear_velocity.z_val
            
        ])
        # Rotational velocity (angular velocity)
    omega = np.array([
            
            0, #-kinematics.angular_velocity.y_val,
            0,
            0 
            
        ])
    
    FOV = 30 # degrees
    Fx = Fy = 320 / (2 * math.tan(math.radians(FOV) / 2)) 

    bottom_Qu_avg, bottom_Qv_avg, bottom_geometric_flow = geometric_optic_flow(bottom_depth_image, T, omega, FOV, Fx, Fy)

    moving_direc = np.abs(np.rad2deg(math.atan2(bottom_Qv_avg, bottom_Qu_avg))) #np.abs() returns only frontal view (no backwards)

    print("moving direction angle (degree):", moving_direc) # from leftmost(pure lateral motion to left) to rightmost corresponding 0 ~ 180 degree
    
    return moving_direc


def compute_azimuth_weights(start_angle=0, end_angle=180, num_segments=48):

    # start_angle = 0  # Leftmost azimuth angle
    # end_angle = 180  # Rightmost azimuth angle
    angles = np.linspace(start_angle, end_angle, num_segments)  # Uniformly distributed angles
    
    weights = [(theta, np.cos(np.radians(theta)), np.sin(np.radians(theta))) for theta in angles] # [azimuth angle, weight_x, weight_y]
    
    return weights

def geometric_optic_flow(depth_map, T, omega, FOV, Fx, Fy):
    # Assuming these are already defined in your code
    
    Z = depth_map  # Depth map

    X_dot, Y_dot, Z_dot = T  # Linear velocities
    p, q, r = omega  # Angular velocities

    # Combine velocities and rotations into a single state vector
    state_vector = np.array([X_dot, Y_dot, Z_dot, p, q, r])

    # Get image dimensions
    Z_height, Z_width = Z.shape

    # Define the center of the image
    u_center = Z_width // 2
    v_center = Z_height // 2

    # Create a meshgrid of pixel coordinates
    u, v = np.meshgrid(np.arange(Z_width), np.arange(Z_height))

    # Shift u and v to center the origin
    u_shifted = -(u - u_center)  # Shift horizontally
    v_shifted = v_center - v     # Shift vertically

        
    a_row1 = np.array([
        Fx / Z,
        np.zeros_like(Z),
        -u_shifted / Z,
        -u_shifted * v_shifted / Fx,
        -Fx - (u_shifted**2) / Fx,
        -v_shifted
    ])

    a_row2 = np.array([
        np.zeros_like(Z),
        Fy / Z,
        -v_shifted / Z,
        -Fy - (v_shifted**2) / Fy,
        -u_shifted * v_shifted / Fy,
        u_shifted
    ])


    # Perform matrix multiplications for all pixels
    Qu = np.tensordot(a_row1.T, state_vector, axes=1).T  # Dot product for each pixel
    Qv = np.tensordot(a_row2.T, state_vector, axes=1).T  # Dot product for each pixel

    # unit conversion pixels/s --> rad/s
    Qu = Qu*(FOV*np.pi/180)/Z_width
    Qv = Qv*(FOV*np.pi/180)/Z_width

    # print(f"Qu shape:{Qu.shape};Qv shape:{Qv.shape}")

    geometric_flow = np.stack((Qu,Qv), axis= -1) 

    # Downsample the geometric flow if needed
    geometric_flow_ds = geometric_flow[::1, ::1]

    if Qu.size == 0:
        Qu_avg = 0       
    else:
        Qu_avg = np.max(np.mean(Qu, axis=0)) # np.mean(Qu)

    if Qv.size == 0:
        Qv_avg = 0
    else:
        Qv_avg = np.max(np.mean(Qv, axis=0)) # np.mean(Qv)

    return Qu_avg, Qv_avg, geometric_flow_ds


def direction_to_segment_index(client, moving_direction_deg, num_segments=32, fov_deg=120):

    global CAMERA_YAW_DEG
    # Adjust for camera yaw
    adjusted_direction = moving_direction_deg - CAMERA_YAW_DEG
    
    # Camera horizontal coverage in moving_direction_deg space
    cam_min = 90 - fov_deg/2
    cam_max = 90 + fov_deg/2
    
    if adjusted_direction < cam_min or adjusted_direction > cam_max:
        print(f"Error: moving direction {moving_direction_deg}° exceeds camera boundary [{cam_min+CAMERA_YAW_DEG:.1f}°, {cam_max+CAMERA_YAW_DEG:.1f}°]")
        CAMERA_YAW_DEG = moving_direction_deg - 90
        q = airsim.to_quaternion(0.0, 0.0, np.deg2rad(CAMERA_YAW_DEG))  # pitch, roll, yaw (radians)
        cam_pose = airsim.Pose(airsim.Vector3r(0.5, 0, -0.5), q)
        client.simSetCameraPose("front", cam_pose)
        print("camera yawing (degree): ", CAMERA_YAW_DEG)
        return 15 # returns frontal segment to avoid None Type
    
    # Map adjusted_direction to segment index
    segment_index = int((adjusted_direction - cam_min) / fov_deg * num_segments)
    
    # Clamp to valid indices
    segment_index = max(0, min(num_segments-1, segment_index))
    
    return segment_index


def calculate_true_loom(client, front_segments, moving_direction_deg):
    state = client.getMultirotorState() 
    V_x = state.kinematics_estimated.linear_velocity.x_val
    V_y = state.kinematics_estimated.linear_velocity.y_val
    v_normal = np.sqrt(V_x ** 2 + V_y ** 2)
    segment_index_towards_orientation = direction_to_segment_index(client, moving_direction_deg)
    segment_depth = front_segments[segment_index_towards_orientation]
    depth_mean = np.mean(segment_depth)

    if depth_mean == 0:
        return 0.0, segment_index_towards_orientation

    loom =  v_normal / (depth_mean **2)

    return loom, segment_index_towards_orientation


def visualize_optic_flow(image, flow):
    
    print(f"Inside visualizing optic flow section")

    h, w = flow.shape[:2]
    step = 8  # Arrow step size to reduce clutter

    for y in range(0, h, step):
        for x in range(0, w, step):
            fx, fy = flow[y, x]
            start_x, start_y = x, y + 115
            end_x, end_y = int(start_x + fx), int(start_y + fy)
            #end_x, end_y = int(x + fx), int(y + fy)
            cv2.arrowedLine(image, (start_x, start_y), (end_x, end_y), (0, 0, 255), 1, tipLength=1)

    return image



landing_mark = False
class BioInspiredGasTracker:
    """
    Bio-inspired gas source tracking controller
    -------------------------------------------------
    Includes:
        - Gaussian gas field
        - Bilateral gas sensors
        - Levy walk exploration
        - Gradient tracking
        - Peak detection
        - Velocity damping

    Outputs:
        vx : forward velocity
        vy : lateral velocity
        mode : SEARCH / TRACK / PEAK
    """

    # =====================================================
    # INITIALIZATION
    # =====================================================
    def __init__(self,
                 source_rel=np.array([62.0, 13.0]),
                 K=200.0,
                 sigma=6.0,
                 dt=0.05,
                 max_speed=2.0,
                 k_w=20.0):

        # -------------------------------
        # Gas field parameters
        # -------------------------------
        self.source_rel = source_rel
        self.K = K
        self.sigma = sigma

        # -------------------------------
        # Controller parameters
        # -------------------------------
        self.dt = dt
        self.max_speed = max_speed
        self.k_w = k_w

        # -------------------------------
        # Sensor geometry
        # -------------------------------
        self.sensor_forward = 0.3
        self.sensor_side = 0.4

        # -------------------------------
        # Mode thresholds
        # -------------------------------
        self.C_low = 0.2

        # Deadbands
        self.temporal_deadband = 0.05
        self.spatial_deadband = 0.2

        # -------------------------------
        # Internal states
        # -------------------------------
        self.C_prev = None
        self.vy = 0.0

        # Climb detection
        self.has_climbed = False
        self.climb_counter = 0

        # Peak detection
        self.stable_counter = 0

        # Levy walk persistence
        self.steps_remaining = 0
        self.search_vx = 0.0
        self.search_vy = 0.0

    # =====================================================
    # GAUSSIAN GAS FIELD
    # =====================================================
    def gas_gaussian(self, pos_rel):

        r2 = np.sum((pos_rel - self.source_rel) ** 2)

        return self.K * math.exp(
            -0.5 * r2 / (self.sigma ** 2)
        )

    # =====================================================
    # SENSOR POSITION TRANSFORM
    # =====================================================
    def sensor_in_world_rel(self,
                            forward,
                            side,
                            pose_rel,
                            heading):
        """
        Transform body-frame sensor location
        into world-relative coordinates.
        """

        sx = forward
        sy = side

        cx = math.cos(heading)
        sx_sin = math.sin(heading)

        wx = pose_rel[0] + (cx * sx - sx_sin * sy)
        wy = pose_rel[1] + (sx_sin * sx + cx * sy)

        return np.array([wx, wy])

    # =====================================================
    # LEVY WALK
    # =====================================================
    def levy_walk(self,
                  L_min=0.8,
                  u=2):

        r = np.random.uniform(0.2, 0.9)

        return L_min * r ** (1 / (1 - u))

    # =====================================================
    # SENSOR SAMPLING
    # =====================================================
    def sample_gas_sensors(self,
                           pose_rel,
                           heading):
        """
        Sample left/right gas sensors.
        """

        # Left sensor
        L_pos = self.sensor_in_world_rel(
            self.sensor_forward,
            -self.sensor_side,
            pose_rel,
            heading
        )

        # Right sensor
        R_pos = self.sensor_in_world_rel(
            self.sensor_forward,
            self.sensor_side,
            pose_rel,
            heading
        )

        # Gas concentrations
        L = self.gas_gaussian(L_pos)
        R = self.gas_gaussian(R_pos)

        return L, R

    # =====================================================
    # MAIN CONTROLLER
    # =====================================================
    def update(self, client,
               pose_rel,
               heading=0):
        """
        Main bio-inspired controller.

        Inputs:
            pose_rel : relative UAV position [x,y]
            heading  : relative heading

        Returns:
            vx
            vy
            mode
        """

        # ---------------------------------------------
        # Sensor readings
        # ---------------------------------------------
        L, R = self.sample_gas_sensors(
            pose_rel,
            heading
        )

        gas_sum = L + R

        # ---------------------------------------------
        # Temporal gradient
        # ---------------------------------------------
        if self.C_prev is None:
            dCdt = 0.0
        else:
            dCdt = (
                gas_sum - self.C_prev
            ) / self.dt

        self.C_prev = gas_sum

        # ---------------------------------------------
        # Climb detection
        # ---------------------------------------------
        if dCdt > 0.2:
            self.climb_counter += 1
        else:
            self.climb_counter = 0

        if self.climb_counter > 10:
            self.has_climbed = True

        # ---------------------------------------------
        # MODE SELECTION
        # ---------------------------------------------
        if gas_sum < self.C_low:
            mode = "SEARCH"
        else:
            mode = "TRACK"

        # =================================================
        # SEARCH MODE
        # =================================================
        if mode == "SEARCH":
            client.simSetObjectMaterial(object_name="BP_GasIndicator_2", material_name="/Game/M_Gas_Green")
            if self.steps_remaining <= 0:

                levy_length = self.levy_walk()

                self.steps_remaining = (
                    levy_length /
                    (self.dt * self.max_speed)
                )

                angle = np.random.uniform(
                    0,
                    2 * math.pi
                )

                self.search_vx = (
                    self.max_speed * math.cos(angle)
                )

                self.search_vy = (
                    self.max_speed * math.sin(angle)
                )

            self.steps_remaining -= 1

            vx = self.search_vx
            vy = self.search_vy

        # =================================================
        # TRACK MODE
        # =================================================
        else:
            client.simSetObjectMaterial(object_name="BP_GasIndicator_2", material_name="/Game/M_Gas_Yellow")
            # -----------------------------------------
            # Peak detection
            # -----------------------------------------
            near_peak = (
                self.has_climbed
                and abs(dCdt) < 0.2
                and abs(R - L) < 0.7
            )

            # -----------------------------------------
            # Stop at peak
            # -----------------------------------------
            if near_peak:

                vx = 0.0
                vy = 0.0
                client.simSetObjectMaterial(object_name="BP_GasIndicator_2", material_name="/Game/M_Gas_Red")
                self.stable_counter += 1

                global landing_mark
                # landing_mark = True
                if self.stable_counter > 10:
                    landing_mark = True

            else:

                self.stable_counter = 0

                # -------------------------------------
                # Forward control
                # shifted sigmoid
                # -------------------------------------
                k_t = 5.0

                # vx = self.max_speed * ( 1 / ( 1 + np.exp(-k_t * dCdt)))
                # Temporal deadband + zero-centred sigmoid
                if abs(dCdt) < self.temporal_deadband:
                    vx = 0.0
                else:
                    vx = self.max_speed * (
                        2.0 / (1.0 + np.exp(-k_t * dCdt)) - 1.0
                    )

                vx = np.clip(vx, -self.max_speed, self.max_speed)

                # -------------------------------------
                # Lateral steering
                # -------------------------------------
                dC_lr = R - L

                # Deadband
                if abs(dC_lr) < self.spatial_deadband:
                    dC_lr = 0.0

                vy_cmd = self.k_w * dC_lr

                # Damping / low-pass filter
                beta = 0.7

                self.vy = (beta * self.vy + (1 - beta) * vy_cmd)

                vy = np.clip(
                    self.vy,
                    -self.max_speed,
                    self.max_speed
                )

            # vx = np.clip(
            #     vx,
            #     0.0,
            #     self.max_speed
            # )

        # target_direction = (np.arctan(vy/vx))
        # target_direction = np.float64(np.degrees(target_direction))
        if abs(vx) < 1e-6 and abs(vy) < 1e-6:
            target_direction = 0.0
        else:
            target_direction = np.degrees(np.arctan2(vy, vx))

        return vx, vy, L+R, target_direction
    


def velocity_controller(loom_data, flow_data, compensate_flow, V_tgt_x, V_tgt_y, SPEED_CAP = 2.0):
    
    seg_no = len(flow_data)
    V_x_adjust, V_y_adjust = 0, 0
    weights = compute_azimuth_weights() # theta, cos(theta), sin(theta) # total 48 elements
    
    cos_weights = np.array([w[1] for w in weights])
    sin_weights = np.array([w[2] for w in weights])

   
        
    sigma=61.24
    x = np.arange(32)
    gaussian_distr =  np.exp(-((x - seg_no)**2) / (2 * sigma**2))  # trying to fit in the set desired optic flow curve but fail

    weighted_flow = [compensate_flow[i] * np.abs(sin_weights) for i in range(0,seg_no)] # take center object weights higher
    command_moving_direction = np.max(weighted_flow[:15]) - np.max(weighted_flow[16:]) #left_max - right_max (positive=obstacle_on_left --> moving right)


    alpha = 1.2 # Forwards speed vx compensate
    belta = alpha/aggressino_ratio[2]
    Kp = 0.01
   
    # find yaw angle in the lowest optic flow region (2 segments)
    window_size= 2
    # Get indices of the segments sorted by optic flow value (ascending)
    lowest_indices = np.argsort(compensate_flow)[:window_size]
    # Sort those indices for spatial averaging (azimuthal center)
    lowest_indices_sorted = np.sort(lowest_indices)

    # Choose the center index
    best_index = lowest_indices_sorted[window_size // 2]
     
    escape_dir = -90 + (best_index / (seg_no - 1)) * 180
    print("Best GAP seg_index detected: ", best_index)

    flow_error = [Kp * weighted_flow[i] - Kp * weighted_flow[31-i] for i in range(16)]

  
    Vy_error = belta * np.sum(flow_error) #/ np.sum(gaussian_distr) # * np.array(dir_cos_weights)
    print("vy error:", Vy_error)

    V_y_adjust = np.abs(Vy_error) * np.sign(command_moving_direction) # np.abs(Vy_error) * np.sign(moving_direction)
    V_x_adjust = alpha * np.sqrt(max(0.0, SPEED_CAP**2 - V_y_adjust**2)) # V_x_ratio
    
    norm = np.sqrt(V_x_adjust**2 + V_y_adjust**2)
    if norm > SPEED_CAP:
        V_x_adjust *= SPEED_CAP / norm
        V_y_adjust *= SPEED_CAP / norm
        
    # height maintain (future development with the ventral optic flow)
    V_z_adjust = 0.0

 
    # Combine adjustments with existing velocity
    print("camera yaw angle: ", CAMERA_YAW_DEG)
    V_cmd_x = V_x_adjust #* np.cos(CAMERA_YAW_DEG) + V_y_adjust * np.sin(CAMERA_YAW_DEG) # should be 1m/s after regulation   V_tgt_x + 
    V_cmd_y = V_y_adjust #* np.cos(CAMERA_YAW_DEG) - V_x_adjust * np.sin(CAMERA_YAW_DEG)
    V_x_prev = V_cmd_x
    V_y_prev = V_cmd_y
    
    return V_cmd_x, V_cmd_y, V_z_adjust, escape_dir

def saccades(client, target_direction=None, visibility_lost=False, clutter_detected=False, threshold=15):
   
    print("Entering Saccades Mode!")
    client.simPause(False)
    client.moveByVelocityAsync(0, 0, 0, duration=0.5).join()
    time.sleep(0.5)

    # Get current yaw in degrees
    orientation = client.getMultirotorState().kinematics_estimated.orientation
    _, _, current_yaw_rad = airsim.to_eularian_angles(orientation)
    current_yaw_deg = np.degrees(current_yaw_rad) % 360

    if visibility_lost or clutter_detected:
        print("Target lost or clutter too high — saccading to center (0° relative)")
        saccade_yaw = current_yaw_deg  # no change, face forward
    elif target_direction is not None:
        if abs(target_direction) < threshold:
            print(f"Target direction {target_direction:.1f}° is within threshold ({threshold}°); no saccade.")
            return
        saccade_yaw = (current_yaw_deg + target_direction) % 360
        print(f"Saccading toward target direction: {target_direction:.1f}° → new yaw: {saccade_yaw:.1f}°")
    else:
        yaw_offset = random.uniform(-60, 60)
        saccade_yaw = (current_yaw_deg + yaw_offset) % 360
        print(f"Random saccade: rotating to {saccade_yaw:.1f}°")

    # Rotate and move forward slightly
    client.rotateToYawAsync(saccade_yaw, 10).join()
    CAMERA_YAW_DEG += saccade_yaw
    time.sleep(0.2)
    client.moveByVelocityBodyFrameAsync(0.2, 0, 0, 1).join()
    client.simPause(True)

class FunctionTimer:
    def __init__(self):
        self.client = airsim.MultirotorClient()
        self.total_time = 0.0

    def start(self):
        self._start_time = self.client.getMultirotorState().timestamp / 1e9

    def stop(self):
        end_time = self.client.getMultirotorState().timestamp / 1e9
        self.total_time += end_time - self._start_time

    def get_total(self):
        return self.total_time

timer = FunctionTimer()
active_sensing_flag = 0 # for evaluation; how many times it drops into active sensing
def active_sensing_circular_motion(client, radius=0.3, altitude=-3.0, duration=5.0, velocity=0.5):
    timer.start()
    global frame_count
    global active_sensing_flag
    print("Starting Active Sensing Mode: Circular Motion")
    active_sensing_flag += 1 
    client.simPause(False)

    omega = velocity / radius  # angular speed (rad/s)
    angle = 0.0                # initialize current angle
    angle_target = 4 * np.pi  # 2 full circles (2 * 2π radians)
    dt = 0.05  # simulation time step
    yaw = 0

    yaw_locked = False
    yaw_candidate = 0 
    stable_count = 0
    STABLE_FRAMES = 10
    FLOW_THRESHOLD = 0.4

    MAX_ACTIVE_TIME = 3.0  # seconds
    elapsed = 0

    while angle < angle_target and frame_count <= 1500:

        # Position on circle relative to center
        vx = -velocity * np.sin(angle)
        vy = velocity * np.cos(angle)

        client.moveByVelocityAsync(vx, vy, 0, duration=dt, drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                   yaw_mode=airsim.YawMode(False, 0))
        
    
        curr_depth_image, curr_segments = capture_image_with_segmenting(client)
      
        
        loom_data, flow_data, compensate_flow, flow, moving_orientation = process_segments_orientation_check(client, curr_segments)
        
        client.simPause(True)
        client.simContinueForTime(dt)

        angle += omega * dt

        window_size= 2
        # Get indices of the segments sorted by optic flow value (ascending)
        lowest_indices = np.argsort(compensate_flow)[:window_size]
        # Sort those indices for spatial averaging (azimuthal center)
        lowest_indices_sorted = np.sort(lowest_indices)

        # Choose the center index
        best_index = lowest_indices_sorted[window_size // 2]
     
        if compensate_flow[best_index] < FLOW_THRESHOLD: 
            new_yaw = -90 + (best_index / (32 - 1)) * 180
            if abs(new_yaw - yaw_candidate) < 5:
                stable_count += 1
            else:
                stable_count = 0
            
            yaw_candidate = new_yaw

            if stable_count >= STABLE_FRAMES:
                yaw_locked = True
                yaw = yaw_candidate
                print(f"[ACTIVE SENSING] Yaw lock at {yaw:.2f} deg")
                break
        else:
            stable_count = 0

        elapsed += dt
        if elapsed > MAX_ACTIVE_TIME:
            print("[ACTIVE SENSING] Timeout, exiting with best guess")
            yaw = yaw_candidate
            break

        # visualization of front view
        responses = client.simGetImages([
            airsim.ImageRequest("front", airsim.ImageType.Scene, False, False)
        ])
        img1d = np.frombuffer(responses[0].image_data_uint8, dtype=np.uint8)
        img_rgb = img1d.reshape(responses[0].height, responses[0].width, 3)
        if img_rgb is not None: 
            cv2.imshow("Front camera View", img_rgb)
            cv2.waitKey(1)
        frame_count += 1
        print("FRAME:", frame_count)

        current_position = (
            client.getMultirotorState().kinematics_estimated.position.x_val,
            client.getMultirotorState().kinematics_estimated.position.y_val,
            client.getMultirotorState().kinematics_estimated.position.z_val
        )
        # Record the x and y coordinates for trajectory
        x_trajectory.append(current_position[0])
        y_trajectory.append(current_position[1])
        trajectory_timestamp.append(client.getMultirotorState().timestamp / 1e9)

  
    yaw_rad = np.deg2rad(yaw)

    vx = 2 * np.cos(yaw_rad) # keep regulated speed 2m/s
    vy = 2 * np.sin(yaw_rad)

    client.moveByVelocityAsync(
        vx, vy, 0,
        duration=2.0,
        drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
        yaw_mode=airsim.YawMode(False, 0)
    )
    print("Finished Active Sensing Motion")
    timer.stop()


#if current postiion doesn't change and Airsim collision count api keep increases !COLLISION!
def collision_recover(client, V_cmd_x, V_cmd_y, RECOVERY_DISTANCE = 8):
    print("Enter Collision RECOVER Progress!")

    retreat_angle = np.arctan2(V_cmd_y, V_cmd_x) + np.pi  # Reverse direction
    retreat_angle += random.uniform(-np.pi/6, np.pi/6)  # Add slight randomness
    V_x_recover = np.cos(retreat_angle) * RECOVERY_DISTANCE
    V_y_recover = np.sin(retreat_angle) * RECOVERY_DISTANCE
  
    
    client.moveByVelocityZAsync(V_x_recover,V_y_recover,-3,duration=0.1, drivetrain= DrivetrainType.ForwardOnly)
    time.sleep(0.1)
    return None

def adjust_drone_path(client, tracker, loom_data, flow_data, compensate_flow, moving_direction, V_tgt_x=0, V_tgt_y=0, N=10):
    
    # Current velocities 
    state = client.getMultirotorState()
    V_x = state.kinematics_estimated.linear_velocity.x_val
    V_y = state.kinematics_estimated.linear_velocity.y_val
    
    global CAMERA_YAW_DEG
    camera_yaw_list.append(CAMERA_YAW_DEG)
    V_x_list.append(V_x)
    V_y_list.append(V_y)


    # Ensure we have data for all four cameras
    if len(loom_data) == 32 and len(flow_data) == 32:
              
        # Get current state
        state = client.getMultirotorState()

        current_position = (
            state.kinematics_estimated.position.x_val,
            state.kinematics_estimated.position.y_val,
            state.kinematics_estimated.position.z_val
        )
        # Get the current altitude of the drone (Z-axis is positive for ascending)
        current_altitude = current_position[2]  #state.kinematics_estimated.position.z_val
        print("drone's height:", current_altitude)
        # Record the x and y coordinates for trajectory
        x_trajectory.append(current_position[0])
        y_trajectory.append(current_position[1])
        trajectory_timestamp.append(client.getMultirotorState().timestamp / 1e9)
       
        V_tgt_x, V_tgt_y, C, target_heading = tracker.update(client, pose_rel = np.array(current_position))#gas_tracking_velocity(np.array(current_position))
        V_tgt_x_list.append(V_tgt_x)
        V_tgt_y_list.append(V_tgt_y)
       
        mean_flow_mag = np.mean(np.array(flow_data)) # average flow magnitude
        flow_mags.append(mean_flow_mag)
          

        if np.abs(moving_direction - 90) - CAMERA_YAW_DEG > 10: # if moving direction offset 10 degrees from the last yaw_deg
            CAMERA_YAW_DEG = moving_direction - 90
            q = airsim.to_quaternion(0.0, 0.0, np.deg2rad(CAMERA_YAW_DEG))  # pitch, roll, yaw (radians)
            cam_pose = airsim.Pose(airsim.Vector3r(0.5, 0, -0.5), q)
            client.simSetCameraPose("front", cam_pose)
            print("camera yawing (degree): ", CAMERA_YAW_DEG)
       
        if max(flow_data) >= obs_avo_sensitivity[1] and loom_data[15] < looming_sensitivity[2] and mean_flow_mag < clutter_rejection[2]: 
            # Reach the thershold for obstacle avoidance
            V_cmd_x, V_cmd_y, V_cmd_z, yaw = velocity_controller(loom_data,flow_data,compensate_flow,V_tgt_x,V_tgt_y) 

            print("yaw angle:", yaw)
        
            V_cmd_x_list.append(V_cmd_x)
            V_cmd_y_list.append(V_cmd_y)

         
            yaw_angle = (np.arctan2(V_y,V_x))
            yaw_angle = np.float64(np.degrees(yaw_angle))
            print("!Falls in obstacle avoidance mode!")
            print(f"Commanded speed Vx: {V_cmd_x}; Vy: {V_cmd_y}; Vz: {V_cmd_z}")
            client.moveByVelocityZAsync(V_cmd_x,V_cmd_y,-3,duration=0.05, drivetrain= DrivetrainType.ForwardOnly)
            return V_cmd_x, V_cmd_y, C
        
      
        elif max(flow_data) < blindness_guard[1] or mean_flow_mag >= clutter_rejection[2] or loom_data[15] >= looming_sensitivity[2]: 
            active_sensing_circular_motion(client)

        else:
            print("Goal Reaching!")
            print("max flow detected:", max(flow_data))
            print("max looming detected:", max(loom_data))
            print("Source attraction velocities: V_tgt_x:",V_tgt_x,"V_tgt_y:",V_tgt_y)
            client.moveByVelocityZAsync(V_tgt_x,V_tgt_y,-3,duration=0.05, drivetrain= DrivetrainType.ForwardOnly ) #, yaw_mode = YawMode(is_rate=False, yaw_or_rate=target_heading))
            
          

        return V_tgt_x, V_tgt_y, C



def plot_trajectory(x_trajectory, y_trajectory, tunnel_obstacles, obstacle_positions, obstacle_size=0.5): #
    """Plot the recorded trajectory in 2D (x-y coordinates)."""
    plt.figure(figsize=(8, 6))
    plt.plot( y_trajectory, x_trajectory, marker='o', color='b', linestyle='-', label='Trajectory')
  
    for (ox, oy) in obstacle_positions:
    # Create a square centered at (ox, oy)
        obstacle = patches.Rectangle((ox - obstacle_size/2, oy - obstacle_size/2), 
                                    obstacle_size, obstacle_size, linewidth=1, 
                                    edgecolor='r') #, label='Obstacle'
        plt.gca().add_patch(obstacle)

    for obstacle in tunnel_obstacles:
        tunnel_obs = patches.Circle((obstacle[0], obstacle[1]), 0.5 ,edgecolor='r')
        plt.gca().add_patch(tunnel_obs)

    # Wall positions
    wall_1_x = -2.5
    wall_2_x = 2.5
    y_min, y_max = -10, 16.85  # Range of y values for walls
    wall_1 = patches.Rectangle((wall_1_x, y_min), 0.1, y_max - y_min, color='green', alpha=0.5)
    wall_2 = patches.Rectangle((wall_2_x, y_min), 0.1, y_max - y_min, color='green', alpha=0.5)

    # Add the walls to the plot
    plt.gca().add_patch(wall_1)
    plt.gca().add_patch(wall_2)

    # Gas source plot
    grid_min_x, grid_max_x = -10, 80
    grid_min_y, grid_max_y = -50, 30
    resolution = 400

    xs = np.linspace(grid_min_x, grid_max_x, resolution)
    ys = np.linspace(grid_min_y, grid_max_y, resolution)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    gas_source =np.array([62.0, 13.0])

 
    K = 200.0
        
    d_squared = (X - gas_source[0])**2 + (Y - gas_source[1])**2
    Z =  K / (d_squared + 1e-6)
    # Apply log scale to fix visualization
    Z_log = np.log10(Z + 1e-12)

   
    plt.contourf(Y, X, Z_log, levels=20, cmap='plasma')

    plt.colorbar(label="log10(Gas Concentration)")
    plt.scatter(gas_source[0], gas_source[1], c='white', s=80, marker='X')
    plt.tight_layout()
   


    plt.ylim(-5,51)
    plt.xlim(-10,10)
    plt.xlabel('Y Coordinate')
    plt.ylabel('X Coordinate')
    plt.title('Quadrotor 2D Trajectory (X-Y)')
    # plt.legend()
    plt.grid(True)
    plt.show()

def data_logging(time_steps, ax1, ax2):

    # Ensure all lists have the same length
    print(f"Length checking: time steps: {len(time_steps)}; V_cmd_x_list: {len(V_cmd_x_list)}; V_tgt_x_list: {len(V_tgt_x_list)}")
    if len(time_steps) != len(V_cmd_x_list) or len(time_steps) != len(V_tgt_x_list):
        print("Data lengths are inconsistent. Skipping plot update.")
        return

    # Clear previous data on the plot for real-time update
    ax1.clear()
    ax2.clear()

    # Plot V_cmd and V_tgt velocities in x and y directions
    ax1.plot(time_steps, V_cmd_x_list, label="V_cmd_x", linestyle='-') #, marker='o'
    ax1.plot(time_steps, V_tgt_x_list, label="V_tgt_x", linestyle='--') #, marker='x'
    ax1.set_ylabel("Velocity X")
    ax1.legend(loc="upper right")
    ax1.grid(True)

    ax2.plot(time_steps, V_cmd_y_list, label="V_cmd_y", linestyle='-') #, marker='o'
    ax2.plot(time_steps, V_tgt_y_list, label="V_tgt_y", linestyle='--') #, marker='x'
    ax2.set_ylabel("Velocity Y")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right")
    ax2.grid(True)

    # Refresh the plot
    plt.pause(0.01)


def main():
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)

    client.takeoffAsync().join()
    client.moveToZAsync(-3,1.5).join()

    start_time = client.getMultirotorState().timestamp / 1e9 # simulation times (second)#time.time()  # Record real start time
    global frame_count
    global landing_mark
    C = 0 # gas_concentration
    V_cmd_x = None
    V_cmd_y = None
    previous_position = None
    total_distance = 0.0
 
    plt.ion()  # Enable interactive mode
  
    client.simPause(True)
    tracker = BioInspiredGasTracker()
    while frame_count <= 1500:  # Limit the loop to 1000 frames to avoid performance issues
        frame_start = client.getMultirotorState().timestamp / 1e9 # simulation times (second) # time.time()
        curr_depth_image, curr_segments = capture_image_with_segmenting(client)
        
        if frame_count > 1:
            loom_data, flow_data, compensate_flow, flow, moving_orientation = process_segments_orientation_check(client, curr_segments)
            
            if len(loom_data) == 32 and len(flow_data) == 32:
                flow_buffer.append(flow_data)
                loom_buffer.append(loom_data)
                compensate_buffer.append(compensate_flow)
                # time to move
                client.simContinueForTime(0.05)

                V_x, V_y, C = adjust_drone_path(client, tracker, loom_data, flow_data, compensate_flow, moving_orientation) # V_x, V_y = velocity_controller(loom_data, flow_data, V_x, V_y)
               
                collision_info = client.simGetCollisionInfo()
                if collision_info.has_collided and collision_info.normal.x_val!=0 and frame_count > 2: #and client.getMultirotorState().kinematics_estimated.linear_acceleration==0 
                    collision_recover(client, V_x, V_y)
                  
            
            else:
                    print("Incomplete data; skipping frames.")

                
    
            responses = client.simGetImages([
                airsim.ImageRequest("front", airsim.ImageType.Scene, False, False)
            ])
            img1d = np.frombuffer(responses[0].image_data_uint8, dtype=np.uint8)
            img_rgb = img1d.reshape(responses[0].height, responses[0].width, 3)
            if img_rgb is not None: 
                cv2.imshow("Front camera View", img_rgb)
                cv2.waitKey(1)
       
        curr_position = client.simGetVehiclePose().position
        # distance_to_target = math.sqrt((curr_position.x_val - target_x)**2 + 
        #                                (curr_position.y_val - target_y)**2)
        
        curr_position = np.array([curr_position.x_val, curr_position.y_val, curr_position.z_val])

        if previous_position is not None:
            distance = np.linalg.norm(curr_position - previous_position)
            total_distance += distance

        #  # Check if the target is reached based on distance
        # if distance_to_target < TARGET_REACH_THRESHOLD:
        #     client.simPause(False) 
        #     print("Target reached. Exiting loop.")
        #     break  # Exit the loop once the target is reached
        previous_position = curr_position

        print("Gas Concentration:", C)
        global landing_mark
        if landing_mark == True: # for memory safety
            print(">>> Near flat high-intensity region (likely source). Landing.")
            client.simPause(False)
            break
        frame_count += 1
        
        print(f"FRAME: {frame_count}")
        frame_end = client.getMultirotorState().timestamp / 1e9 # simulation times (second)# time.time()
        
    end_time = client.getMultirotorState().timestamp / 1e9 # simulation times (second) #time.time()
    print("Whole process time:", (end_time - start_time))
    print("Whole trajectory travelling distance:", total_distance)
    global active_sensing_flag
    print("Times that ActiveSensing mode activated:", active_sensing_flag)
    print("Time spend in acitve sensing mode: ", timer.get_total())
    client.simPause(False)
    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)

    plot_trajectory(x_trajectory, y_trajectory, tunnel_obstacles, obstacle_positions, obstacle_size=1)

    
    # Outside the main loop, at the end of the program:
    plt.ioff()  # Turn off interactive mode
    plt.show()  # Display the final plo

    filename="loom_data.csv"
    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame Number"] + [f"Segment {i}" for i in range(32)])  # Header row
        for frame_number, loom_data in enumerate(loom_data_list):
            writer.writerow([frame_number] + loom_data)
    print(f"Loom data saved to {filename}")
    filename2="optic_flow_data.csv"
    with open(filename2, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame Number"] + [f"Segment {i}" for i in range(32)])  # Header row
        for frame_number, flow_data in enumerate(flow_data_list):
            writer.writerow([frame_number] + flow_data)
    print(f"Optic flow data saved to {filename2}")
   
    file3="Velocity_each_frame.csv"
    with open(file3, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["V_cmd_x"] + ["V_cmd_y"] + ["V_tgt_x"] + ["V_tgt_y"] + ["TRUE_V_x"] + ["TRUE_V_y"])  # Header row
        for V_cmd_x, V_cmd_y, V_tgt_x, V_tgt_y, V_x, V_y in zip(V_cmd_x_list, V_cmd_y_list, V_tgt_x_list, V_tgt_y_list, V_x_list, V_y_list):
            writer.writerow([V_cmd_x, V_cmd_y, V_tgt_x, V_tgt_y, V_x, V_y])

    file4="trajctory_position_with_time_stamp.csv"
    with open(file4, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Simulation_time"] + ["drone's position x"] + ["drone's position y"])  # Header row
        for timestamp, drone_x_trajectory, drone_y_trajectory in zip(trajectory_timestamp, x_trajectory, y_trajectory):
            writer.writerow([timestamp, drone_x_trajectory, drone_y_trajectory ])

    file4="camera_yaw_degree_along_frames.csv"
    with open(file4, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["frame_number"] + ["Camera_yaw_degree"])  # Header row
        for frame_number, Camera_yaw_degree in enumerate(camera_yaw_list):
            writer.writerow([frame_number, Camera_yaw_degree ])


if __name__ == "__main__":
    main()
    
